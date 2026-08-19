# Observability and Evaluation

## Structured logs
Structured JSON logs are easier to search and aggregate than free-form text. Every completed query records request ID, provider, fallback state, confidence, retrieval latency, generation latency, total latency, and token counts. The raw question is deliberately omitted from operational logs to reduce exposure of user data.

## Latency measurement
Retrieval time covers query embedding and vector search. Generation time covers fallback or model response creation. Total time also includes orchestration overhead. Timings use a monotonic high-resolution clock and are reported in milliseconds.

## Token usage
When a model provider returns token metadata, the service should use it. For providers or streaming modes without usage metadata, the system records a clearly marked estimate based on text length. Estimated counts are useful operational indicators but not billing records.

## Evaluation metrics
Retrieval evaluation includes hit rate at K and mean reciprocal rank. End-to-end evaluation should also inspect citation presence, fallback accuracy, answer faithfulness, latency percentiles, and prompt-injection rejection. The repository evaluation script runs deterministic retrieval checks against a labeled question set.
