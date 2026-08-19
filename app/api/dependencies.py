"""FastAPI dependency factories for shared application services.

One Qdrant client is shared by the query and ingestion services.
This is especially important for embedded local Qdrant because it
uses an exclusive lock on its storage directory.
"""

from threading import Lock

from app.core.config import get_settings
from app.services.ingestion_service import (
    IngestionService,
)
from app.services.rag_service import (
    RAGService,
)
from app.services.vector_store import (
    VectorStore,
)


# Process-wide singleton references.
_vector_store: VectorStore | None = None
_rag_service: RAGService | None = None
_ingestion_service: IngestionService | None = None


# Locks prevent simultaneous initialization.
_vector_lock = Lock()
_rag_service_lock = Lock()
_ingestion_service_lock = Lock()


def get_vector_store() -> VectorStore:
    """Return one process-wide Qdrant and embedding client."""

    global _vector_store

    if _vector_store is None:
        with _vector_lock:
            if _vector_store is None:
                _vector_store = VectorStore(
                    get_settings()
                )

    return _vector_store


def get_rag_service() -> RAGService:
    """Return one process-wide RAG query service."""

    global _rag_service

    if _rag_service is None:
        with _rag_service_lock:
            if _rag_service is None:
                _rag_service = RAGService(
                    settings=get_settings(),
                    vector_store=get_vector_store(),
                )

    return _rag_service


def get_ingestion_service() -> IngestionService:
    """Return one process-wide document-ingestion service."""

    global _ingestion_service

    if _ingestion_service is None:
        with _ingestion_service_lock:
            if _ingestion_service is None:
                _ingestion_service = IngestionService(
                    settings=get_settings(),
                    vector_store=get_vector_store(),
                )

    return _ingestion_service