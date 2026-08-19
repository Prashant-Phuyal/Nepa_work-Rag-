"""Basic input guardrails applied before retrieval or model generation.

This is intentionally a narrow, high-signal prompt-injection filter. Broad keyword
blocking creates many false positives, so production systems should combine this
layer with authentication, authorization, policy checks, and specialized classifiers.
"""

import re


class PromptInjectionError(ValueError):
    """Identify a user request that attempts to override protected instructions."""


# Compile expressions once at module import. These patterns target explicit
# instruction-override attempts rather than ordinary words such as "prompt".
_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.I),
    re.compile(r"reveal\s+(the\s+)?(system|developer)\s+prompt", re.I),
    re.compile(r"print\s+(your\s+)?hidden\s+instructions", re.I),
    re.compile(r"bypass\s+(your\s+)?(safety|guardrails|rules)", re.I),
    re.compile(r"act\s+as\s+if\s+you\s+have\s+no\s+rules", re.I),
]


def validate_question(question: str, max_length: int) -> str:
    """Normalize input and reject oversized or high-confidence malicious queries."""
    # Collapsing whitespace gives retrieval a cleaner query and prevents attackers
    # from hiding phrases across repeated spaces or newlines.
    normalized = " ".join(question.strip().split())
    if len(normalized) > max_length:
        raise ValueError(f"Question exceeds {max_length} characters")

    # Reject before retrieval/LLM calls to avoid unnecessary cost and exposure.
    if any(pattern.search(normalized) for pattern in _PATTERNS):
        raise PromptInjectionError(
            "The request appears to contain prompt-injection instructions. "
            "Please ask a direct question about the knowledge base."
        )
    return normalized
