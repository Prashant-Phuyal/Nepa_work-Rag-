"""Central configuration for the API, retriever, vector store, and LLM providers.

All values can be overridden with environment variables or a local `.env` file.
Keeping configuration in one typed class prevents hard-coded secrets and makes
the same settings available to ingestion, API, and evaluation services.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Validate and expose environment-backed application configuration."""

    # Automatically read values from the local `.env` file.
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # General application settings.
    app_name: str = "KnowledgePilot RAG API"
    app_version: str = "1.0.0"
    app_env: str = "development"
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # LLM provider configuration.
    # Mock mode works without an API key.
    llm_provider: Literal[
        "openai",
        "ollama",
        "mock",
    ] = "mock"

    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"

    # Qdrant can run in embedded local mode or Qdrant Cloud.
    qdrant_mode: Literal[
        "local",
        "cloud",
    ] = "local"

    # Used when QDRANT_MODE=local.
    qdrant_path: Path = Path("./storage/qdrant")

    # Used when QDRANT_MODE=cloud.
    # Qdrant Cloud requires a URL and API key.
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None

    # Collection and embedding configuration.
    qdrant_collection: str = "technical_kb"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # Uploaded originals are stored here.
    upload_directory: Path = Path("./data/uploads")

    # Maximum size allowed for each uploaded file.
    max_upload_mb: int = Field(
        default=10,
        ge=1,
        le=100,
    )

    # Retrieval settings.
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )

    # If the best similarity score is below this value,
    # the fallback tool is used instead of the LLM.
    score_threshold: float = Field(
        default=0.55,
        ge=0.0,
        le=1.0,
    )

    # Document chunking settings.
    chunk_size: int = Field(
        default=700,
        ge=200,
        le=3000,
    )

    chunk_overlap: int = Field(
        default=100,
        ge=0,
        le=1000,
    )

    # Input safety limit.
    max_question_length: int = Field(
        default=1000,
        ge=10,
        le=10000,
    )


@lru_cache
def get_settings() -> Settings:
    """Create and cache one validated Settings object per process."""

    return Settings()