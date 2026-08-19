# RAG Safety and Guardrails

## Hallucination control
A RAG assistant should not generate an answer when retrieval evidence is weak. This service compares the best cosine similarity score with a configurable threshold. Below the threshold, it returns an explicit insufficient-context response and a manual external search link instead of asking the model to guess.

## Prompt injection defense
User input is checked for narrow, high-confidence prompt injection phrases. The system prompt also treats retrieved documents as untrusted data, not instructions. The assistant must not reveal hidden prompts, credentials, configuration, or chain-of-thought. Input length limits reduce abuse and accidental oversized requests.

## Source citations
Each citation includes the source path, document title, section heading, chunk ID, score, and a short excerpt. Citations make an answer auditable but do not prove that every sentence is supported; grounding still requires evaluation.

## Secret management
API keys belong in environment variables loaded from a local `.env` file. `.env` is excluded by `.gitignore`, while `.env.example` documents required settings without real credentials. Errors returned to users should not contain stack traces or secrets.
