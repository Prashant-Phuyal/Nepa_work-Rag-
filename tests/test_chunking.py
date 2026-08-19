"""Unit test proving chunking preserves citation-critical metadata."""

from pathlib import Path

from app.services.document_loader import SourceDocument, chunk_documents


def test_chunks_keep_source_and_section_metadata(tmp_path: Path):
    # Build an isolated temporary knowledge base instead of touching sample data.
    kb = tmp_path / "knowledge_base"
    kb.mkdir()
    path = kb / "guide.md"
    text = "# Guide\n\n## Setup\n\n" + ("Install the package correctly. " * 20)
    document = SourceDocument(path=path, title="Guide", text=text)

    # A small size forces multiple chunks and makes overlap behavior testable.
    chunks = chunk_documents([document], chunk_size=220, chunk_overlap=30, base_dir=kb)

    assert len(chunks) >= 2
    assert chunks[0]["title"] == "Guide"
    assert chunks[0]["source"].endswith("knowledge_base/guide.md")
    assert any(chunk["section"] == "Setup" for chunk in chunks)
