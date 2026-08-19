# Qdrant Vector Database

## Collections and vectors
Qdrant stores vectors in collections. A collection defines vector dimensionality and a distance metric. Cosine similarity is suitable for normalized semantic text embeddings. Every point contains an ID, a vector, and an optional payload with source metadata.

## Local mode
The Python Qdrant client supports an embedded local mode by passing a filesystem path to `QdrantClient`. Local mode is convenient for assessment projects because it needs no separate Docker service. Persistent vector data is written under `storage/qdrant` and should not be committed to Git because it can be reproduced by ingestion.

## Retrieval
A question is embedded with the same model used during ingestion. Qdrant returns the nearest points and similarity scores. The service takes the top K points, preserves document title, section, path, and chunk identifier, and passes only sufficiently relevant context to generation.

## Idempotent indexing
Stable point IDs prevent duplicate chunks when ingestion is repeated. A reset option can delete and recreate the collection when the embedding model or vector dimensions change.
