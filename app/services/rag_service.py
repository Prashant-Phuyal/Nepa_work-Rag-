"""Core retrieval-augmented generation orchestration for JSON and SSE modes.

This module owns the complete online decision flow: validate, retrieve, measure
similarity, choose fallback or generation, build citations, stream, and log metrics.
"""

import asyncio
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

import structlog
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from app.core.config import Settings
from app.core.prompts import SYSTEM_PROMPT, USER_PROMPT
from app.core.security import validate_question
from app.models.schemas import Citation, QueryResponse, TimingMetrics, TokenUsage
from app.services.llm_factory import create_chat_model
from app.services.vector_store import VectorStore
from app.tools.fallback import MissingContextTool

logger = structlog.get_logger(__name__)


@dataclass
class RetrievalResult:
    """Internal bundle passed from retrieval into generation/fallback logic."""

    question: str
    chunks: list[dict]
    citations: list[Citation]
    context: str
    top_score: float
    retrieval_ms: float


def _estimate_tokens(text: str) -> int:
    """Approximate tokens as four characters when provider metadata is absent."""
    # Stable provider-independent estimate; API-reported usage replaces it when available.
    return max(1, round(len(text) / 4)) if text else 0


def _trim_to_boundary(text: str, limit: int) -> str:
    """Trim text to at most `limit` characters without cutting a word or sentence in half."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    truncated = text[:limit]
    # Prefer ending on a full sentence; fall back to the last full word.
    best_cut = -1
    for terminator in (". ", "! ", "? "):
        idx = truncated.rfind(terminator)
        if idx > best_cut:
            best_cut = idx + 1
    if best_cut > limit * 0.4:
        return truncated[:best_cut].rstrip()
    idx = truncated.rfind(" ")
    return (truncated[:idx] if idx > 0 else truncated).rstrip() + "…"


class RAGService:
    """Coordinate vector retrieval, evidence gating, LLM calls, and telemetry."""

    def __init__(self, settings: Settings, vector_store: VectorStore):
        self.settings = settings
        self.vector_store = vector_store
        self.fallback_tool = MissingContextTool()

    async def retrieve(self, question: str) -> RetrievalResult:
        """Validate and retrieve top-K chunks without blocking the async event loop."""
        question = validate_question(question, self.settings.max_question_length)
        # FastEmbed/Qdrant calls are synchronous, so move them to a worker thread.
        start = time.perf_counter()
        chunks = await asyncio.to_thread(self.vector_store.retrieve, question, self.settings.top_k)
        retrieval_ms = (time.perf_counter() - start) * 1000
        # Convert raw payloads into stable public citation objects. Excerpts are
        # intentionally truncated to keep API responses compact.
        citations = [
            Citation(
                source=str(c.get("source", "unknown")),
                title=str(c.get("title", "Untitled")),
                section=str(c.get("section", "Unknown")),
                chunk_id=str(c.get("chunk_id", "")),
                score=round(float(c.get("score", 0)), 4),
                excerpt=str(c.get("content", ""))[:240],
            )
            for c in chunks
        ]
        # Numbered blocks let the prompt ask the model for auditable [1], [2]
        # references while still retaining path and section information.
        context = "\n\n".join(
            f'[{i}] SOURCE: {c.get("source")} | SECTION: {c.get("section")}\n{c.get("content")}'
            for i, c in enumerate(chunks, start=1)
        )
        return RetrievalResult(
            question=question,
            chunks=chunks,
            citations=citations,
            context=context,
            top_score=float(chunks[0].get("score", 0)) if chunks else 0.0,
            retrieval_ms=retrieval_ms,
        )

    def _mock_answer(self, result: RetrievalResult) -> str:
        """Build a readable, doc-grounded answer straight from retrieved passages.

        No external LLM is called here: this composes the answer entirely from the
        user's own indexed documents, trimmed to clean sentence/word boundaries.
        """
        passages = []
        for index, chunk in enumerate(result.chunks[:3], start=1):
            text = _trim_to_boundary(str(chunk.get("content", "")), 400)
            passages.append(f"- {text} [{index}]")
        answer = "Based on your indexed documents:\n\n" + "\n\n".join(passages)
        if result.citations:
            sources = "; ".join(
                f'[{i}] {c.title} — {c.section}' for i, c in enumerate(result.citations[:3], 1)
            )
            answer += f"\n\nSources: {sources}"
        return answer

    def _is_fallback(self, result: RetrievalResult) -> bool:
        """Gate generation when no evidence or a weak best match is returned."""
        # The best cosine score is a configurable ranking signal, not probability.
        return not result.chunks or result.top_score < self.settings.score_threshold

    async def answer(self, question: str, request_id: str) -> QueryResponse:
        """Execute the non-streaming RAG path and return a typed response."""
        total_start = time.perf_counter()
        result = await self.retrieve(question)
        generation_start = time.perf_counter()
        fallback_used = self._is_fallback(result)
        usage = TokenUsage()

        # Weak evidence never reaches an LLM. This is the primary hallucination
        # control and also avoids paying for unsupported questions.
        if fallback_used:
            answer = self.fallback_tool.run(result.question, result.top_score)
        elif self.settings.llm_provider == "mock":
            # Mock mode validates orchestration but must not be used to judge LLM quality.
            answer = self._mock_answer(result)
            usage = TokenUsage(
                input_tokens=_estimate_tokens(result.context + result.question),
                output_tokens=_estimate_tokens(answer),
                total_tokens=_estimate_tokens(result.context + result.question + answer),
                estimated=True,
            )
        else:
            # LangChain composes protected system instructions and the question/context
            # template, then invokes the selected provider asynchronously.
            prompt = ChatPromptTemplate.from_messages(
                [("system", SYSTEM_PROMPT), ("human", USER_PROMPT)]
            )
            model = create_chat_model(self.settings)
            message = await (prompt | model).ainvoke(
                {"question": result.question, "context": result.context}
            )
            answer = StrOutputParser().invoke(message)
            # Prefer billing-grade provider metadata. Some providers omit it, in
            # which case the API clearly marks the fallback estimate.
            metadata = getattr(message, "usage_metadata", None) or {}
            usage = TokenUsage(
                input_tokens=int(metadata.get("input_tokens", 0)),
                output_tokens=int(metadata.get("output_tokens", 0)),
                total_tokens=int(metadata.get("total_tokens", 0)),
                estimated=not bool(metadata),
            )
            if not metadata:
                usage = TokenUsage(
                    input_tokens=_estimate_tokens(result.context + result.question),
                    output_tokens=_estimate_tokens(answer),
                    total_tokens=_estimate_tokens(result.context + result.question + answer),
                    estimated=True,
                )

        generation_ms = (time.perf_counter() - generation_start) * 1000
        total_ms = (time.perf_counter() - total_start) * 1000
        # Citations are suppressed on fallback so irrelevant retrieved chunks are
        # never presented as evidence for an unsupported answer.
        response = QueryResponse(
            request_id=request_id,
            answer=answer,
            citations=[] if fallback_used else result.citations,
            fallback_used=fallback_used,
            confidence=round(result.top_score, 4),
            timings=TimingMetrics(
                retrieval_ms=round(result.retrieval_ms, 2),
                generation_ms=round(generation_ms, 2),
                total_ms=round(total_ms, 2),
            ),
            token_usage=usage,
        )
        # Log operational numbers, but deliberately omit raw question/context text.
        logger.info(
            "query_completed",
            request_id=request_id,
            fallback_used=fallback_used,
            confidence=response.confidence,
            retrieval_ms=response.timings.retrieval_ms,
            generation_ms=response.timings.generation_ms,
            total_ms=response.timings.total_ms,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            llm_provider=self.settings.llm_provider,
        )
        return response

    async def stream(self, question: str, request_id: str) -> AsyncIterator[tuple[str, dict]]:
        """Yield metadata, text fragments, and one final SSE-compatible event."""
        total_start = time.perf_counter()
        result = await self.retrieve(question)
        # Metadata arrives before generated text so the UI can display retrieval
        # confidence and latency immediately.
        yield "metadata", {
            "request_id": request_id,
            "confidence": round(result.top_score, 4),
            "retrieval_ms": round(result.retrieval_ms, 2),
        }
        generation_start = time.perf_counter()
        fallback_used = self._is_fallback(result)
        output_parts: list[str] = []
        input_tokens = 0 if fallback_used else _estimate_tokens(result.context + result.question)
        output_tokens = 0

        # Each branch yields the same token-event contract, allowing the UI to
        # remain provider-independent.
        if fallback_used:
            text = self.fallback_tool.run(result.question, result.top_score)
            output_parts.append(text)
            yield "token", {"text": text}
        elif self.settings.llm_provider == "mock":
            text = self._mock_answer(result)
            for word in text.split(" "):
                token = word + " "
                output_parts.append(token)
                yield "token", {"text": token}
                # A tiny delay makes mock mode visibly demonstrate incremental SSE.
                await asyncio.sleep(0.008)
        else:
            prompt = ChatPromptTemplate.from_messages(
                [("system", SYSTEM_PROMPT), ("human", USER_PROMPT)]
            )
            model = create_chat_model(self.settings, streaming=True)
            chain = prompt | model
            # Real provider chunks are forwarded as soon as LangChain receives them.
            async for chunk in chain.astream(
                {"question": result.question, "context": result.context}
            ):
                text = chunk.content if isinstance(chunk.content, str) else str(chunk.content)
                if text:
                    output_parts.append(text)
                    yield "token", {"text": text}
                metadata = getattr(chunk, "usage_metadata", None) or {}
                if metadata:
                    input_tokens = int(metadata.get("input_tokens", input_tokens))
                    output_tokens = int(metadata.get("output_tokens", output_tokens))

        # Reconstruct output only for final token accounting; text itself has
        # already been delivered incrementally to the client.
        answer = "".join(output_parts)
        output_tokens = output_tokens or _estimate_tokens(answer)
        generation_ms = (time.perf_counter() - generation_start) * 1000
        total_ms = (time.perf_counter() - total_start) * 1000
        # The terminal event carries everything clients need to render citations
        # and performance cards after streaming completes.
        final = {
            "request_id": request_id,
            "citations": [] if fallback_used else [c.model_dump() for c in result.citations],
            "fallback_used": fallback_used,
            "confidence": round(result.top_score, 4),
            "timings": {
                "retrieval_ms": round(result.retrieval_ms, 2),
                "generation_ms": round(generation_ms, 2),
                "total_ms": round(total_ms, 2),
            },
            "token_usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
                "estimated": True,
            },
        }
        logger.info(
            "stream_completed",
            request_id=request_id,
            fallback_used=fallback_used,
            confidence=final["confidence"],
            retrieval_ms=final["timings"]["retrieval_ms"],
            generation_ms=final["timings"]["generation_ms"],
            total_ms=final["timings"]["total_ms"],
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            llm_provider=self.settings.llm_provider,
        )
        yield "done", final
