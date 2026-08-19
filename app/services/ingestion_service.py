"""Document upload validation, parsing, chunking, and Qdrant ingestion."""

import re
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from threading import Lock

from pypdf import PdfReader

from app.core.config import Settings
from app.services.document_loader import (
    SourceDocument,
    chunk_documents,
)
from app.services.vector_store import VectorStore


# These are the only formats accepted by the upload endpoint.
_ALLOWED_EXTENSIONS = {
    ".pdf",
    ".md",
    ".txt",
}


@dataclass
class UploadAsset:
    """Framework-independent representation of an uploaded file."""

    filename: str
    content: bytes
    content_type: str | None = None


@dataclass
class IngestionResult:
    """Result returned after uploaded files have been indexed."""

    files: list[str]
    documents_processed: int
    chunks_indexed: int
    collection: str
    processing_ms: float


class IngestionService:
    """Validate, parse, save, chunk, and index uploaded documents."""

    def __init__(
        self,
        settings: Settings,
        vector_store: VectorStore,
    ):
        self.settings = settings
        self.vector_store = vector_store

        # Prevent simultaneous upload requests from updating
        # the same document at the same time.
        self._lock = Lock()

    @staticmethod
    def _safe_filename(
        filename: str,
    ) -> str:
        """Remove directory traversal and unsafe filename characters."""

        # Path.name removes path components such as:
        # ../../private-file.pdf
        basename = Path(filename).name

        # Keep letters, numbers, dots, underscores, and hyphens.
        safe_name = re.sub(
            r"[^A-Za-z0-9._-]",
            "_",
            basename,
        ).strip("._")

        if not safe_name:
            raise ValueError(
                "Uploaded file has an invalid filename"
            )

        extension = Path(
            safe_name
        ).suffix.lower()

        if extension not in _ALLOWED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{extension}'. "
                "Use PDF, Markdown, or TXT."
            )

        return safe_name

    def _parse(
        self,
        asset: UploadAsset,
    ) -> tuple[SourceDocument, bytes]:
        """Validate and extract text from an uploaded file."""

        safe_name = self._safe_filename(
            asset.filename
        )

        # Convert maximum upload size from megabytes to bytes.
        max_bytes = (
            self.settings.max_upload_mb
            * 1024
            * 1024
        )

        if not asset.content:
            raise ValueError(
                f"'{safe_name}' is empty"
            )

        if len(asset.content) > max_bytes:
            raise ValueError(
                f"'{safe_name}' exceeds the "
                f"{self.settings.max_upload_mb} MB limit"
            )

        extension = Path(
            safe_name
        ).suffix.lower()

        if extension == ".pdf":
            # A valid PDF normally starts with the %PDF signature.
            if not asset.content.startswith(b"%PDF"):
                raise ValueError(
                    f"'{safe_name}' does not have "
                    "a valid PDF signature"
                )

            try:
                # Read the PDF directly from uploaded bytes.
                reader = PdfReader(
                    BytesIO(asset.content)
                )

                # Extract text from all pages.
                text = "\n\n".join(
                    page.extract_text() or ""
                    for page in reader.pages
                )

            except Exception as exc:
                raise ValueError(
                    f"Could not parse PDF "
                    f"'{safe_name}': {exc}"
                ) from exc

        else:
            # Markdown and TXT documents must use UTF-8.
            try:
                text = asset.content.decode(
                    "utf-8"
                )

            except UnicodeDecodeError as exc:
                raise ValueError(
                    f"'{safe_name}' must be "
                    "UTF-8 encoded"
                ) from exc

        # Normalize Windows/Mac line endings so downstream chunking, excerpts,
        # and answers never contain stray \r characters.
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # Scanned PDFs usually contain images but no text.
        if not text.strip():
            raise ValueError(
                f"No extractable text was found "
                f"in '{safe_name}'. "
                "Scanned PDFs require OCR before upload."
            )

        # Markdown files may contain an H1 title.
        title_match = re.search(
            r"^#\s+(.+)$",
            text,
            flags=re.MULTILINE,
        )

        if title_match:
            title = title_match.group(1).strip()
        else:
            title = Path(safe_name).stem

        # Original uploaded files are saved under data/uploads.
        target_path = (
            self.settings.upload_directory
            / safe_name
        )

        document = SourceDocument(
            path=target_path,
            title=title,
            text=text,
        )

        return document, asset.content

    def ingest(
        self,
        assets: list[UploadAsset],
    ) -> IngestionResult:
        """Validate, save, chunk, embed, and index uploaded files."""

        if not assets:
            raise ValueError(
                "At least one file is required"
            )

        started = time.perf_counter()

        # Parse every file before writing anything.
        # This prevents partial ingestion when one file is invalid.
        parsed_files = [
            self._parse(asset)
            for asset in assets
        ]

        documents = [
            document
            for document, _ in parsed_files
        ]

        # Reuse the existing LangChain recursive chunking logic.
        chunks = chunk_documents(
            documents=documents,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=(
                self.settings.chunk_overlap
            ),
            base_dir=(
                self.settings.upload_directory
            ),
        )

        if not chunks:
            raise ValueError(
                "The uploaded files did not produce "
                "any indexable chunks"
            )

        # Create data/uploads when it does not exist.
        self.settings.upload_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        with self._lock:
            # Save the original uploaded documents.
            for document, (_, content) in zip(
                documents,
                parsed_files,
                strict=True,
            ):
                document.path.write_bytes(
                    content
                )

            # These values match the source field stored
            # inside Qdrant payloads.
            sources = [
                str(
                    document.path.relative_to(
                        self.settings
                        .upload_directory
                        .parent
                    )
                )
                for document in documents
            ]

            # Remove old vectors when a file with the
            # same name is uploaded again.
            self.vector_store.delete_by_sources(
                sources
            )

            # Generate embeddings and upload chunks.
            indexed_count = (
                self.vector_store.index(
                    chunks=chunks,
                    reset=False,
                )
            )

        processing_ms = (
            time.perf_counter() - started
        ) * 1000

        return IngestionResult(
            files=[
                document.path.name
                for document in documents
            ],
            documents_processed=len(
                documents
            ),
            chunks_indexed=indexed_count,
            collection=(
                self.settings.qdrant_collection
            ),
            processing_ms=round(
                processing_ms,
                2,
            ),
        )