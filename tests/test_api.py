"""FastAPI contract tests with the expensive RAG dependency replaced by a fake."""

from fastapi.testclient import TestClient

from app.api.dependencies import get_rag_service
from app.main import app
from app.models.schemas import QueryResponse, TimingMetrics, TokenUsage


class FakeRAGService:
    """Produce a stable response so this test isolates HTTP serialization."""
    async def answer(self, question, request_id):
        return QueryResponse(
            request_id=request_id,
            answer="Grounded test answer.",
            citations=[],
            fallback_used=False,
            confidence=0.9,
            timings=TimingMetrics(retrieval_ms=1, generation_ms=2, total_ms=3),
            token_usage=TokenUsage(input_tokens=5, output_tokens=4, total_tokens=9),
        )


# FastAPI dependency overrides prevent model downloads and Qdrant access in CI.
app.dependency_overrides[get_rag_service] = lambda: FakeRAGService()
client = TestClient(app)


def test_query_contract():
    # Verify status and important top-level fields promised to API clients.
    response = client.post("/api/v1/query", json={"question": "What is RAG?", "stream": False})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Grounded test answer."
    assert body["confidence"] == 0.9
    assert "timings" in body


def test_query_validation():
    # Pydantic should reject blank questions before the service is called.
    response = client.post("/api/v1/query", json={"question": "", "stream": False})
    assert response.status_code == 422
