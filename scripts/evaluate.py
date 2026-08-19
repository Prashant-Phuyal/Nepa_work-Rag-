#!/usr/bin/env python
"""Run deterministic retrieval and fallback evaluation on labeled questions."""

import json
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

# Make application modules importable when this script is launched directly.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import get_settings  # noqa: E402
from app.services.vector_store import VectorStore  # noqa: E402


def main() -> None:
    """Calculate ranking, fallback, and latency metrics and save detailed JSON."""
    settings = get_settings()
    dataset = json.loads((ROOT / "data" / "evaluation_set.json").read_text())
    store = VectorStore(settings)
    if store.count() == 0:
        raise SystemExit("Collection is empty. Run: python scripts/ingest.py --reset")

    rows = []
    reciprocal_ranks = []
    latencies = []
    fallback_correct = 0

    for item in dataset:
        # Measure only warm query embedding and vector search, not model download.
        started = time.perf_counter()
        results = store.retrieve(item["question"], settings.top_k)
        latency_ms = (time.perf_counter() - started) * 1000
        latencies.append(latency_ms)

        # Apply exactly the same score gate as the online RAG service.
        top_score = float(results[0]["score"]) if results else 0.0
        predicted_fallback = not results or top_score < settings.score_threshold
        fallback_correct += int(predicted_fallback == item["should_fallback"])

        # Rank is the first position containing the labeled source. Reciprocal rank
        # rewards a correct source more when it appears near the top of results.
        rank = None
        expected = item["expected_source"]
        if expected:
            for index, result in enumerate(results, start=1):
                if str(result.get("source", "")).endswith(expected):
                    rank = index
                    break
            reciprocal_ranks.append(1 / rank if rank else 0)

        # Keep per-question evidence so aggregate scores remain auditable.
        rows.append(
            {
                "question": item["question"],
                "expected_source": expected,
                "retrieved_sources": [result.get("source") for result in results],
                "rank": rank,
                "top_score": round(top_score, 4),
                "predicted_fallback": predicted_fallback,
                "fallback_correct": predicted_fallback == item["should_fallback"],
                "latency_ms": round(latency_ms, 2),
            }
        )

    positives = [row for row in rows if row["expected_source"]]
    # Hit Rate@K checks presence; MRR also measures ordering quality.
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "configuration": {
            "embedding_model": settings.embedding_model,
            "top_k": settings.top_k,
            "score_threshold": settings.score_threshold,
            "indexed_chunks": store.count(),
        },
        "metrics": {
            "retrieval_hit_rate_at_k": round(
                sum(row["rank"] is not None for row in positives) / len(positives), 4
            ),
            "mean_reciprocal_rank": round(statistics.mean(reciprocal_ranks), 4),
            "fallback_accuracy": round(fallback_correct / len(rows), 4),
            "mean_retrieval_latency_ms": round(statistics.mean(latencies), 2),
            # The nearest-rank method is sufficient for this intentionally tiny set.
            "p95_retrieval_latency_ms": round(
                sorted(latencies)[max(0, int(len(latencies) * 0.95) - 1)], 2
            ),
        },
        "cases": rows,
    }

    # Commit this machine-readable file with a submission for reproducibility.
    output = ROOT / "docs" / "evaluation_results.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2))
    print(f"Full report: {output}")


if __name__ == "__main__":
    main()
