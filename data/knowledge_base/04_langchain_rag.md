# LangChain RAG Pipeline

## Retrieval-augmented generation
Retrieval-augmented generation has two stages. Retrieval selects semantically similar chunks from a trusted knowledge base. Generation gives those chunks and the user question to a language model. The model is instructed to answer only from retrieved evidence and attach numbered citations.

## Chunking strategy
Recursive character splitting preserves larger semantic boundaries before falling back to paragraphs, sentences, and words. This project uses a default chunk size of 700 characters with 100 characters overlap. Overlap reduces the chance that an important statement is split across chunks, but excessive overlap increases storage and duplicate retrieval.

## Prompt construction
The LangChain prompt has a system message and a human template. The system message defines grounding and security rules. Retrieved passages are numbered so the model can cite them as `[1]` and `[2]`. Temperature is zero to improve repeatability.

## Provider abstraction
The query service supports OpenAI and Ollama chat models through LangChain integrations. A deterministic mock mode allows API, retrieval, streaming, and UI demonstrations without credentials; mock mode is not a substitute for model-quality evaluation.
