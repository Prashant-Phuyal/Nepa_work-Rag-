#!/usr/bin/env python
"""Command-line entry point for knowledge-base ingestion.

Example: `python scripts/ingest.py --reset`
"""

import argparse
import sys
from pathlib import Path

# Running a file directly places `scripts/` on sys.path. Add the repository root
# so imports such as `app.core.config` resolve without installing a Python package.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import get_settings  # noqa: E402
from app.core.logging import configure_logging  # noqa: E402
from app.services.document_loader import chunk_documents, load_documents  # noqa: E402
from app.services.vector_store import VectorStore  # noqa: E402


def main() -> None:
    """Parse CLI options, load documents, chunk them, and index Qdrant."""
    parser = argparse.ArgumentParser(
        description="Parse, chunk, embed and index the knowledge base."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=ROOT / "data" / "knowledge_base",
        help="Directory containing Markdown, text, or PDF documents.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Recreate the Qdrant collection before indexing.",
    )
    args = parser.parse_args()

    # Use the same settings as the API so chunking and embedding remain consistent.
    settings = get_settings()
    configure_logging(settings.log_level)
    documents = load_documents(args.source)
    if not documents:
        raise SystemExit(f"No supported documents found in {args.source}")

    # Chunking happens before model initialization, making document errors easier
    # to identify and avoiding an unnecessary model download for an empty corpus.
    chunks = chunk_documents(
        documents,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        base_dir=args.source,
    )
    store = VectorStore(settings)
    indexed = store.index(chunks, reset=args.reset)
    print(
        f"Indexed {indexed} chunks from {len(documents)} documents "
        f"into collection '{settings.qdrant_collection}'."
    )


if __name__ == "__main__":
    # This guard prevents ingestion from running merely because the module is imported.
    main()
