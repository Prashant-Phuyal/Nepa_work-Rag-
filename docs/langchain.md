# LangChain

## Overview
LangChain is a framework for building applications around language models. It provides components for prompts, document processing, retrievers, model integrations, tools, and application workflows.

## Documents
LangChain document objects commonly contain page content together with metadata. Metadata can preserve information such as the original filename, page, section, or chunk identifier.

## Text Splitting
Long documents can be split into smaller chunks before embedding. Chunk size and overlap are important retrieval parameters because chunks that are too large may contain unrelated information while chunks that are too small may lose useful context.

## Embeddings
An embedding component converts text into numerical vectors. The vectors can then be stored in a vector database and searched using semantic similarity.

## Retrievers
A retriever provides an interface for obtaining relevant documents for a user query. A vector-store retriever can use semantic similarity to return the most relevant chunks.

## Prompt Templates
Prompt templates provide a structured way to combine system instructions, retrieved context, and a user's question before calling a language model.

## Tools
Tools allow an application or agent workflow to call external functions. A tool can be used when the application needs an action that is not handled by ordinary text generation.

## RAG Pipeline
A basic LangChain RAG pipeline can be understood as:
1. Receive a question.
2. Retrieve relevant documents.
3. Insert the documents into a prompt.
4. Call the language model.
5. Return the generated response and relevant metadata.

## Source
Document: langchain.md
