"""Typed request, response, citation, health, and ingestion API contracts."""

from pydantic import BaseModel, Field, field_validator


class QueryRequest(BaseModel):
    """Request body accepted by POST /api/v1/query."""

    question: str = Field(
        ...,
        min_length=2,
        max_length=1000,
    )

    stream: bool = False

    @field_validator("question")
    @classmethod
    def normalize_question(cls, value: str) -> str:
        """Remove unnecessary whitespace before retrieval."""

        value = " ".join(value.split())

        if not value:
            raise ValueError("Question cannot be blank")

        return value


class Citation(BaseModel):
    """Metadata connecting an answer to a retrieved Qdrant chunk."""

    source: str
    title: str
    section: str
    chunk_id: str
    score: float
    excerpt: str


class TimingMetrics(BaseModel):
    """Latency measurements for retrieval and generation."""

    retrieval_ms: float
    generation_ms: float
    total_ms: float


class TokenUsage(BaseModel):
    """LLM token usage or estimated token counts."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated: bool = False


class QueryResponse(BaseModel):
    """Complete response returned by a non-streaming query."""

    request_id: str
    answer: str

    # default_factory avoids sharing a mutable list
    # between response instances.
    citations: list[Citation] = Field(
        default_factory=list
    )

    fallback_used: bool
    confidence: float
    timings: TimingMetrics
    token_usage: TokenUsage


class IngestionResponse(BaseModel):
    """Response returned after uploaded documents are indexed."""

    request_id: str
    status: str = "completed"
    files: list[str]
    documents_processed: int
    chunks_indexed: int
    collection: str
    processing_ms: float


class HealthResponse(BaseModel):
    """Operational state returned by the health endpoint."""

    status: str
    version: str
    collection: str
    indexed_chunks: int
    llm_provider: str