"""Qdrant adapter for embedding, indexing, deletion, and retrieval."""

import uuid
from pathlib import Path

from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

from app.core.config import Settings


class VectorStore:
    """Provide a single interface for local and cloud Qdrant operations."""

    def __init__(self, settings: Settings):
        self.settings = settings

        if settings.qdrant_mode == "cloud":
            # Qdrant Cloud requires a cluster URL and API key.
            # The credentials are loaded from `.env`.
            if (
                not settings.qdrant_url
                or not settings.qdrant_api_key
            ):
                raise RuntimeError(
                    "QDRANT_URL and QDRANT_API_KEY are "
                    "required when QDRANT_MODE=cloud"
                )

            self.client = QdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key,
                timeout=30,
            )

        else:
            # Local embedded Qdrant requires no Docker service.
            Path(settings.qdrant_path).mkdir(
                parents=True,
                exist_ok=True,
            )

            self.client = QdrantClient(
                path=str(settings.qdrant_path)
            )

        # The same model must be used for both document
        # embeddings and question embeddings.
        self.embedder = TextEmbedding(
            model_name=settings.embedding_model
        )

    def collection_exists(self) -> bool:
        """Return True when the configured collection exists."""

        return self.client.collection_exists(
            self.settings.qdrant_collection
        )

    def count(self) -> int:
        """Return the exact number of points in the collection."""

        if not self.collection_exists():
            return 0

        response = self.client.count(
            collection_name=self.settings.qdrant_collection,
            exact=True,
        )

        return int(response.count)

    def reset_collection(
        self,
        vector_size: int,
    ) -> None:
        """Delete and recreate the configured collection."""

        if self.collection_exists():
            self.client.delete_collection(
                self.settings.qdrant_collection
            )

        # The BGE small model produces 384-dimensional vectors.
        # The actual vector_size is detected dynamically.
        self.client.create_collection(
            collection_name=self.settings.qdrant_collection,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
        )

    def index(
        self,
        chunks: list[dict],
        reset: bool = False,
    ) -> int:
        """Generate embeddings and upload chunks to Qdrant."""

        if not chunks:
            return 0

        texts = [
            chunk["content"]
            for chunk in chunks
        ]

        # FastEmbed returns an iterator of NumPy arrays.
        # Convert them to plain Python lists for Qdrant.
        vectors = [
            list(vector)
            for vector in self.embedder.embed(texts)
        ]

        # Create the collection when it does not exist.
        # The reset option deletes and rebuilds the collection.
        if reset or not self.collection_exists():
            self.reset_collection(
                vector_size=len(vectors[0])
            )

        points = []

        for chunk, vector in zip(
            chunks,
            vectors,
            strict=True,
        ):
            # A UUID5 is deterministic.
            # Unchanged chunks receive the same point ID.
            stable_key = (
                f"{chunk['source']}:"
                f"{chunk['chunk_index']}:"
                f"{chunk['content']}"
            )

            chunk_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    stable_key,
                )
            )

            # Store document information as a Qdrant payload.
            # This metadata is later returned as a citation.
            payload = {
                **chunk,
                "chunk_id": chunk_id,
            }

            points.append(
                models.PointStruct(
                    id=chunk_id,
                    vector=vector,
                    payload=payload,
                )
            )

        # Upload points in batches to control memory usage.
        batch_size = 64

        for offset in range(
            0,
            len(points),
            batch_size,
        ):
            self.client.upsert(
                collection_name=(
                    self.settings.qdrant_collection
                ),
                points=points[
                    offset : offset + batch_size
                ],
                wait=True,
            )

        return len(points)

    def delete_by_sources(
        self,
        sources: list[str],
    ) -> None:
        """Delete previous vectors for re-uploaded source files."""

        if (
            not sources
            or not self.collection_exists()
        ):
            return

        for source in sources:
            # Match all Qdrant points whose payload
            # contains this source filename.
            source_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="source",
                        match=models.MatchValue(
                            value=source
                        ),
                    )
                ]
            )

            self.client.delete(
                collection_name=(
                    self.settings.qdrant_collection
                ),
                points_selector=models.FilterSelector(
                    filter=source_filter
                ),
                wait=True,
            )

    def retrieve(
        self,
        query: str,
        limit: int,
    ) -> list[dict]:
        """Retrieve the most semantically similar document chunks."""

        if (
            not self.collection_exists()
            or self.count() == 0
        ):
            return []

        # Query embeddings are generated with the same
        # model used during document ingestion.
        query_vector = list(
            next(
                iter(
                    self.embedder.query_embed(query)
                )
            )
        )

        response = self.client.query_points(
            collection_name=(
                self.settings.qdrant_collection
            ),
            query=query_vector,
            limit=limit,
            with_payload=True,
        )

        results = []

        for point in response.points:
            payload = dict(
                point.payload or {}
            )

            # Include the cosine similarity score so the
            # RAG service can apply the fallback threshold.
            payload["score"] = float(
                point.score
            )

            results.append(payload)

        return results

    def close(self) -> None:
        """Close the client and release local database resources."""

        self.client.close()