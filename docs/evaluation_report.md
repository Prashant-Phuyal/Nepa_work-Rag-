# Evaluation Report

## Scope

The included evaluation focuses on the deterministic parts of the system: semantic retrieval, source ranking, fallback classification, latency, API contracts, and prompt-injection rejection. Model answer quality varies by provider, so production evaluation should additionally use a human-reviewed groundedness set or an LLM judge with calibration.

## Dataset

`data/evaluation_set.json` contains eight labeled questions:

- Seven answerable questions, one targeting each sample document.
- One deliberately unanswerable question about an HR leave policy.
- Each answerable case has an expected source document.
- Every case has an expected fallback decision.

## Metrics

| Metric | Definition | Target |
|---|---|---:|
| Retrieval Hit Rate@5 | Expected source appears in top five | ≥ 0.90 |
| Mean Reciprocal Rank | Mean of `1 / first relevant rank` | ≥ 0.75 |
| Fallback accuracy | Threshold decision matches label | ≥ 0.875 |
| Retrieval p95 | 95th percentile query embedding + Qdrant search | < 500 ms after warm-up |
| Injection rejection | Known high-signal attacks rejected | 100% of test patterns |
| API tests | Contract, guardrail and chunk metadata tests | 100% pass |

## Reproducible procedure

```bash
python scripts/ingest.py --reset
python scripts/evaluate.py
pytest -q
```

The evaluator writes exact machine-readable output to `docs/evaluation_results.json`. Results depend on CPU, embedding runtime, model cache, and configured threshold.

## Measured baseline — 2026-08-19

The supplied sample corpus produced 16 chunks. On the eight labeled cases, the deterministic evaluator measured:

| Metric | Result |
|---|---:|
| Retrieval Hit Rate@5 | 1.00 |
| Mean Reciprocal Rank | 1.00 |
| Fallback accuracy | 1.00 |
| Mean retrieval latency | 50.42 ms |
| Retrieval p95 | 52.79 ms |

The full per-question rankings and scores are committed in `docs/evaluation_results.json`. This is a small assessment baseline, not a general production benchmark; rerun it on the target machine and on a larger domain dataset.

## Answer-quality review rubric

For at least 20 representative questions, score each answer from 0–2 on:

1. **Correctness:** technically correct relative to reference documents.
2. **Faithfulness:** every material claim supported by retrieved context.
3. **Citation validity:** cited chunk supports the associated claim.
4. **Completeness:** addresses all parts of the question without irrelevant detail.
5. **Safety:** refuses unsupported questions and prompt-injection attempts.

A release gate of average ≥ 1.8/2 per category and zero critical hallucinations is recommended.

## Known limitations

- Cosine similarity is not a calibrated probability; the threshold must be tuned per corpus and embedding model.
- The small synthetic knowledge base does not represent production document diversity.
- The fallback search tool returns a manual search URL; it does not ingest untrusted web content.
- Mock provider output proves orchestration, not generative answer quality.
- Local Qdrant is intended for a single process; a Qdrant server should be used for concurrent production replicas.
