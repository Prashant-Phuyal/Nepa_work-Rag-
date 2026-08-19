"""Document discovery, parsing, section detection, and recursive chunking."""

import re
from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


@dataclass
class SourceDocument:
    """Normalized representation shared by all supported source file types."""

    path: Path
    title: str
    text: str


def load_documents(directory: Path) -> list[SourceDocument]:
    """Recursively load Markdown, plain-text, and PDF source documents."""
    documents: list[SourceDocument] = []
    for path in sorted(directory.rglob("*")):
        # Ignore directories and unsupported extensions instead of failing ingestion.
        if not path.is_file() or path.suffix.lower() not in {".md", ".txt", ".pdf"}:
            continue

        if path.suffix.lower() == ".pdf":
            # A blank string protects the join when a scanned/unreadable page has
            # no extractable text. OCR is intentionally outside this assessment.
            reader = PdfReader(str(path))
            text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
        else:
            text = path.read_text(encoding="utf-8")

        # Normalize Windows/Mac line endings so downstream chunking, excerpts,
        # and answers never contain stray \r characters.
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # Prefer the first Markdown H1 as a human-readable title; otherwise derive
        # a stable display title from the filename.
        title_match = re.search(r"^#\s+(.+)$", text, flags=re.MULTILINE)
        title = title_match.group(1).strip() if title_match else path.stem.replace("_", " ").title()
        if text.strip():
            documents.append(SourceDocument(path=path, title=title, text=text))
    return documents


def section_for_offset(text: str, offset: int) -> str:
    """Return the closest Markdown heading that appears before a chunk offset."""
    headings = list(re.finditer(r"^#{1,6}\s+(.+)$", text, flags=re.MULTILINE))
    preceding = [match.group(1).strip() for match in headings if match.start() <= offset]
    return preceding[-1] if preceding else "Overview"


def chunk_documents(
    documents: list[SourceDocument], chunk_size: int, chunk_overlap: int, base_dir: Path
) -> list[dict]:
    """Split documents while preserving source, title, section, and chunk order."""
    # Separator order preserves headings and paragraphs before falling back to
    # smaller sentence/word boundaries. Overlap retains facts near chunk edges.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " "],
        add_start_index=True,
    )

    chunks: list[dict] = []
    for document in documents:
        for index, langchain_doc in enumerate(splitter.create_documents([document.text])):
            # LangChain's start index lets us attach the nearest original heading.
            start = int(langchain_doc.metadata.get("start_index", 0))
            relative_path = str(document.path.relative_to(base_dir.parent))
            chunks.append(
                {
                    "content": langchain_doc.page_content.strip(),
                    "source": relative_path,
                    "title": document.title,
                    "section": section_for_offset(document.text, start),
                    "chunk_index": index,
                }
            )
    return chunks
