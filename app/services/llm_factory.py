"""Factory that maps configuration to a LangChain chat-model implementation."""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from app.core.config import Settings


def create_chat_model(settings: Settings, streaming: bool = False) -> BaseChatModel:
    """Create the configured real LLM with deterministic temperature settings."""
    if settings.llm_provider == "openai":
        # Fail with an actionable message rather than passing an empty key to OpenAI.
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        return ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=0,
            streaming=streaming,
        )

    if settings.llm_provider == "ollama":
        # Ollama keeps documents and model inference local when its server runs on
        # the configured machine.
        return ChatOllama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=0,
        )

    # Mock generation is implemented directly in RAGService so it can remain
    # deterministic and dependency-free during tests and first-run demonstrations.
    raise RuntimeError("Mock provider does not create an external chat model")
