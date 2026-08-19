"""Versioned FastAPI routes for health, ingestion, and RAG queries."""

import asyncio
import json
import uuid

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    UploadFile,
)
from fastapi.responses import StreamingResponse

from app.api.dependencies import (
    get_ingestion_service,
    get_rag_service,
    get_vector_store,
)
from app.core.config import (
    Settings,
    get_settings,
)
from app.core.security import (
    PromptInjectionError,
    validate_question,
)
from app.models.schemas import (
    HealthResponse,
    IngestionResponse,
    QueryRequest,
    QueryResponse,
)
from app.services.ingestion_service import (
    IngestionService,
    UploadAsset,
)
from app.services.rag_service import (
    RAGService,
)
from app.services.vector_store import (
    VectorStore,
)


# All routes are versioned under /api/v1.
router = APIRouter(
    prefix="/api/v1"
)


def _sse(
    event: str,
    data: dict,
) -> str:
    """Convert event data into Server-Sent Events format."""

    encoded_data = json.dumps(
        data,
        ensure_ascii=False,
    )

    return (
        f"event: {event}\n"
        f"data: {encoded_data}\n\n"
    )


@router.get(
    "/health",
    response_model=HealthResponse,
)
def health(
    settings: Settings = Depends(
        get_settings
    ),
    vector_store: VectorStore = Depends(
        get_vector_store
    ),
) -> HealthResponse:
    """Return application and Qdrant collection health."""

    indexed_chunks = vector_store.count()

    return HealthResponse(
        status=(
            "ok"
            if indexed_chunks > 0
            else "degraded"
        ),
        version=settings.app_version,
        collection=settings.qdrant_collection,
        indexed_chunks=indexed_chunks,
        llm_provider=settings.llm_provider,
    )


@router.post(
    "/documents/ingest",
    response_model=IngestionResponse,
    status_code=201,
)
async def ingest_documents(
    files: list[UploadFile] = File(...),
    service: IngestionService = Depends(
        get_ingestion_service
    ),
) -> IngestionResponse:
    """Upload PDF, Markdown, or TXT files and index them."""

    request_id = str(
        uuid.uuid4()
    )

    if not files:
        raise HTTPException(
            status_code=400,
            detail="At least one file is required",
        )

    assets: list[UploadAsset] = []

    try:
        for uploaded_file in files:
            maximum_bytes = (
                service.settings.max_upload_mb
                * 1024
                * 1024
            )

            # Reject a known oversized upload before
            # reading it into application memory.
            if (
                uploaded_file.size
                and uploaded_file.size
                > maximum_bytes
            ):
                raise HTTPException(
                    status_code=413,
                    detail=(
                        f"'{uploaded_file.filename}' "
                        f"exceeds the "
                        f"{service.settings.max_upload_mb} "
                        "MB limit"
                    ),
                )

            content = await uploaded_file.read()

            assets.append(
                UploadAsset(
                    filename=(
                        uploaded_file.filename
                        or "unnamed"
                    ),
                    content=content,
                    content_type=(
                        uploaded_file.content_type
                    ),
                )
            )

        # PDF parsing, embedding generation, and Qdrant
        # writes are synchronous operations.
        # Run them in a worker thread so FastAPI's event
        # loop can continue serving other requests.
        result = await asyncio.to_thread(
            service.ingest,
            assets,
        )

        return IngestionResponse(
            request_id=request_id,
            files=result.files,
            documents_processed=(
                result.documents_processed
            ),
            chunks_indexed=(
                result.chunks_indexed
            ),
            collection=result.collection,
            processing_ms=(
                result.processing_ms
            ),
        )

    except HTTPException:
        raise

    except ValueError as exc:
        # File-size errors use HTTP 413.
        # Other validation errors use HTTP 400.
        status_code = (
            413
            if "exceeds" in str(exc)
            else 400
        )

        raise HTTPException(
            status_code=status_code,
            detail=str(exc),
        ) from exc

    finally:
        # Close temporary upload streams in both
        # successful and unsuccessful requests.
        for uploaded_file in files:
            await uploaded_file.close()


@router.post(
    "/query",
    response_model=QueryResponse,
)
async def query(
    payload: QueryRequest,
    service: RAGService = Depends(
        get_rag_service
    ),
):
    """Return either a JSON answer or an SSE stream."""

    request_id = str(
        uuid.uuid4()
    )

    try:
        # Validate before starting an SSE response.
        # Once streaming starts, the HTTP status code
        # cannot be changed.
        validate_question(
            payload.question,
            get_settings().max_question_length,
        )

        if not payload.stream:
            return await service.answer(
                payload.question,
                request_id,
            )

        async def event_generator():
            """Convert service events into SSE records."""

            try:
                async for event, data in service.stream(
                    payload.question,
                    request_id,
                ):
                    yield _sse(
                        event,
                        data,
                    )

            except Exception:
                # Do not expose internal stack traces,
                # credentials, or provider errors.
                yield _sse(
                    "error",
                    {
                        "request_id": request_id,
                        "detail": (
                            "Streaming generation failed"
                        ),
                    },
                )

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",

                # This disables Nginx buffering so tokens
                # reach the client immediately.
                "X-Accel-Buffering": "no",
            },
        )

    except PromptInjectionError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc