"""FastAPI application entry point used by Uvicorn."""

from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.core.config import get_settings
from app.core.logging import configure_logging

# Configuration and logging are initialized once when the process imports the app.
settings = get_settings()
configure_logging(settings.log_level)
logger = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Emit clear process lifecycle events for operations and debugging."""
    logger.info("application_started", version=settings.app_version, env=settings.app_env)
    yield
    logger.info("application_stopped")


# Metadata below is also displayed in the generated Swagger/OpenAPI interface.
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Grounded RAG query API with Qdrant, LangChain, citations and SSE streaming.",
    lifespan=lifespan,
)

# Streamlit runs on a separate local origin. Production deployments should replace
# this fixed list with the exact trusted frontend origins for each environment.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
app.include_router(router)


@app.get("/")
def root() -> dict:
    """Provide a discoverable landing response pointing users to API docs."""
    return {"name": settings.app_name, "version": settings.app_version, "docs": "/docs"}


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """Log full server details but return a secret-safe generic client message."""
    logger.exception("unhandled_exception", path=request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})
