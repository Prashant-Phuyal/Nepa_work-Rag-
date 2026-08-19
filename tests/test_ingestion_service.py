"""Tests for upload validation, persistence, chunking, and Qdrant replacement."""

from pathlib import Path

import pytest

from app.core.config import Settings
from app.services.ingestion_service import IngestionService, UploadAsset


class FakeVectorStore:
    """Capture delete/index calls without loading Qdrant or an embedding model."""

    def __init__(self):
        self.deleted_sources = []
        self.indexed_chunks = []

    def delete_by_sources(self, sources):
        self.deleted_sources.extend(sources)

    def index(self, chunks, reset=False):
        self.indexed_chunks.extend(chunks)
        return len(chunks)


def test_markdown_upload_is_saved_chunked_and_indexed(tmp_path: Path):
    # A temporary upload directory makes the test isolated and repeatable.
    settings = Settings(upload_directory=tmp_path / "uploads", chunk_size=200, chunk_overlap=20)
    store = FakeVectorStore()
    service = IngestionService(settings, store)
    content = ("# Product Manual\n\n## Installation\n\n" + "Install safely. " * 30).encode()

    result = service.ingest([UploadAsset(filename="manual.md", content=content)])

    assert result.documents_processed == 1
    assert result.chunks_indexed >= 2
    assert (settings.upload_directory / "manual.md").exists()
    assert store.deleted_sources == ["uploads/manual.md"]
    assert all(chunk["source"] == "uploads/manual.md" for chunk in store.indexed_chunks)


def test_unsupported_upload_is_rejected(tmp_path: Path):
    settings = Settings(upload_directory=tmp_path / "uploads")
    service = IngestionService(settings, FakeVectorStore())

    with pytest.raises(ValueError, match="Unsupported file type"):
        service.ingest([UploadAsset(filename="malware.exe", content=b"not allowed")])


def test_scanned_or_empty_pdf_is_rejected(tmp_path: Path):
    settings = Settings(upload_directory=tmp_path / "uploads")
    service = IngestionService(settings, FakeVectorStore())

    with pytest.raises(ValueError, match="Could not parse PDF|No extractable text"):
        service.ingest([UploadAsset(filename="scan.pdf", content=b"%PDF-not-a-real-file")])
