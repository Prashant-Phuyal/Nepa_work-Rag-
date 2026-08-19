"""Safe secondary action for questions unsupported by internal documents."""

from urllib.parse import quote_plus


class MissingContextTool:
    """Refuse unsupported generation and provide a human-verifiable next step."""

    def run(self, question: str, top_score: float) -> str:
        """Build an honest fallback message and URL-encode a manual search link."""
        # The tool deliberately does not fetch or inject web text into the LLM.
        # That keeps untrusted external content out of the trusted answer path.
        search_url = f"https://www.google.com/search?q={quote_plus(question)}"
        return (
            "I do not have enough reliable information in the internal knowledge base "
            f"to answer this question (best similarity: {top_score:.2f}). "
            "I will not guess. Please add a relevant document and re-run ingestion, "
            f"or use this external search link for manual verification: {search_url}"
        )
