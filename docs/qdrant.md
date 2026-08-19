# Qdrant

## Overview
Qdrant is a vector search engine designed to store vectors together with payload metadata and retrieve vectors based on similarity.

## Collections
A collection is a logical group of vectors that share a vector configuration. A collection is commonly used as the storage boundary for a particular application knowledge base.

## Vectors
Vectors are numerical representations produced by embedding models. In a retrieval system, a query vector can be compared with stored document vectors to identify semantically similar content.

## Payload Metadata
Qdrant supports payload data associated with vectors. Payload can contain information such as document name, section, page number, chunk identifier, source type, or other filtering attributes.

## Similarity Search
A similarity search compares a query vector with vectors stored in a collection and returns the most relevant points. The returned similarity score can be used by an application as one signal for deciding whether enough context was retrieved.

## Top-K Retrieval
Top-K retrieval returns a limited number of the highest-ranked results. For example, a RAG system may retrieve the five highest-ranked chunks and provide them to a downstream generation step.

## Metadata Filtering
Applications can combine vector similarity with metadata filters. For example, retrieval can be restricted to a specific document, document type, or source identifier.

## RAG Usage
In a RAG pipeline, Qdrant stores embeddings for document chunks. When a user asks a question, the question is embedded and the resulting vector is searched against the collection.

## Source
Document: qdrant.md
