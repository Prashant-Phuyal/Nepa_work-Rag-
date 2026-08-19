"""Service tests covering both sides of the semantic-confidence gate."""

import pytest

from app.core.config import Settings
from app.services.rag_service import RAGService


class FakeVectorStore:
    """Return predefined retrieval results without loading a real embedding model."""
    def __init__(self, results):
        self.results = results

    def retrieve(self, query, limit):
        return self.results


@pytest.mark.asyncio
async def test_high_score_uses_context_and_citations():
    # A score above threshold must use context and expose its citation.
    store = FakeVectorStore(
        [{
            "source": "data/knowledge_base/doc.md",
            "title": "Doc",
            "section": "Answer",
            "chunk_id": "123",
            "score": 0.88,
            "content": "The supported protocol is Server-Sent Events.",
        }]
    )
    service = RAGService(Settings(llm_provider="mock", score_threshold=0.55), store)
    result = await service.answer("Which protocol is supported?", "test-id")

    assert result.fallback_used is False
    assert result.citations[0].title == "Doc"
    assert "Server-Sent Events" in result.answer


@pytest.mark.asyncio
async def test_low_score_triggers_fallback_without_citations():
    # Weak evidence must never be shown as support for an unsupported answer.
    store = FakeVectorStore([{
        "source": "doc.md", "title": "Doc", "section": "A", "chunk_id": "1",
        "score": 0.2, "content": "Unrelated context",
    }])
    service = RAGService(Settings(llm_provider="mock", score_threshold=0.55), store)
    result = await service.answer("What is the leave policy?", "test-id")

    assert result.fallback_used is True
    assert result.citations == []
    assert "not have enough reliable information" in result.answer
