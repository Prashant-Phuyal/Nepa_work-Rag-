# KnowledgePilot — Production-Oriented RAG & Agent API

A complete mid-level AI engineering assessment project: document ingestion, semantic retrieval, grounded LLM generation, citations, confidence-based fallback, Server-Sent Events streaming, structured observability, safety guardrails, tests, evaluation, and a Streamlit UI.

> **Quick demo:** The default `mock` provider needs no API key and exercises ingestion, retrieval, fallback, citations, API, SSE, and UI. Switch to OpenAI or Ollama for genuine LLM synthesis.

## What is delivered

- **FastAPI** backend with `POST /api/v1/query` and automatic OpenAPI docs.
- **Streamlit** conversational frontend with token streaming, metrics, and expandable citations.
- **LangChain** prompt and model orchestration, with OpenAI and Ollama adapters.
- **Qdrant local mode** persistent vector database; no Docker required.
- **FastEmbed / BGE** local text embeddings.
- Markdown, text, and PDF parsing with recursive chunking and section metadata.
- Similarity-threshold fallback tool for missing context.
- Input validation, prompt-injection checks, grounded system prompt, and secret hygiene.
- JSON structured logs for retrieval/generation latency and token usage.
- Seven sample technical documents and an eight-question evaluation set.
- Explanation-oriented comments and docstrings throughout the source code.
- File-by-file interview guide in `docs/code_walkthrough.md`.
- Unit/API tests, deterministic retrieval evaluator, and presentation materials.

## Architecture

```mermaid
flowchart LR
    U[User] --> UI[Streamlit UI]
    UI -->|POST /api/v1/query| API[FastAPI]
    API --> G[Input guardrail]
    G --> R[Query embedding + Qdrant retrieval]
    R --> C{Top score >= threshold?}
    C -->|No| F[Missing-context fallback tool]
    C -->|Yes| P[Grounded LangChain prompt]
    P --> L[OpenAI / Ollama / Mock]
    L --> S[SSE tokens + citations + metrics]
    F --> S

    D[Markdown / TXT / PDF] --> CH[Parse + recursive chunk]
    CH --> E[BGE embeddings]
    E --> Q[(Qdrant local collection)]
    Q --> R
```

### Request flow

1. Pydantic validates `question` and `stream`.
2. A high-signal filter rejects basic prompt-injection attempts.
3. The question is embedded with the same BGE model used at ingestion.
4. Qdrant returns top-K chunks and cosine similarity scores.
5. If no chunk reaches `SCORE_THRESHOLD`, the fallback tool refuses to guess and provides a manual search route.
6. Otherwise, numbered context is passed through a grounded LangChain prompt to the configured provider.
7. The API returns citations, confidence, retrieval/generation timings, and token usage. Streaming mode emits SSE events.

## Repository layout

```text
rag-agent-api/
├── app/
│   ├── api/                 # Routes and dependency wiring
│   ├── core/                # Config, logging, prompts, security
│   ├── models/              # Pydantic contracts
│   ├── services/            # Loading, Qdrant, LLM, RAG orchestration
│   ├── tools/               # Missing-context fallback tool
│   └── main.py              # FastAPI application
├── data/
│   ├── knowledge_base/      # Seven sample Markdown documents
│   └── evaluation_set.json
├── docs/                    # Evaluation design/results
├── presentation/            # Presentation deck and speaker notes
├── scripts/                 # Ingestion and evaluation commands
├── tests/                   # Security, chunking, service, API tests
├── streamlit_app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── Makefile
└── README.md
```

## Run in VS Code with a virtual environment

### Prerequisites

- Python **3.11** recommended (3.10–3.12 supported by the selected libraries).
- VS Code with the Python extension.
- Internet access on first ingestion to download `BAAI/bge-small-en-v1.5`.
- Optional: OpenAI API key or a running Ollama installation.

### 1. Open the folder and create the venv

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

**macOS / Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

In VS Code, run **Python: Select Interpreter** and select the `.venv` interpreter.

### 2. Select an LLM provider

The copied `.env` defaults to:

```env
LLM_PROVIDER=mock
```

This runs without credentials. For a real model, use one of these:

**OpenAI**

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-your-key
OPENAI_MODEL=gpt-4o-mini
```

**Ollama (local/private)**

```bash
ollama pull llama3.2:3b
```

```env
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.2:3b
OLLAMA_BASE_URL=http://localhost:11434
```

### 3. Ingest the knowledge base

```bash
python scripts/ingest.py --reset
```

The first run downloads the embedding model. It then creates `storage/qdrant` and indexes the documents. To ingest your own files, place `.md`, `.txt`, or `.pdf` files under `data/knowledge_base`, then run the command again.

### 4. Start the backend

Terminal 1:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open:

- API root: <http://localhost:8000>
- Swagger UI: <http://localhost:8000/docs>
- Health: <http://localhost:8000/api/v1/health>

### 5. Start Streamlit

Terminal 2, with the same venv activated:

```bash
streamlit run streamlit_app.py
```

Open <http://localhost:8501> if Streamlit does not open it automatically.

## API contract

### Non-streaming

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question":"How does the fallback guardrail work?","stream":false}'
```

Response shape:

```json
{
  "request_id": "b32c...",
  "answer": "... [1]",
  "citations": [
    {
      "source": "knowledge_base/05_guardrails.md",
      "title": "RAG Safety and Guardrails",
      "section": "Hallucination control",
      "chunk_id": "...",
      "score": 0.81,
      "excerpt": "..."
    }
  ],
  "fallback_used": false,
  "confidence": 0.81,
  "timings": {"retrieval_ms": 20.1, "generation_ms": 610.2, "total_ms": 630.7},
  "token_usage": {"input_tokens": 402, "output_tokens": 91, "total_tokens": 493, "estimated": false}
}
```

### SSE streaming

```bash
curl -N -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question":"What events are emitted during streaming?","stream":true}'
```

Event order:

1. `metadata` — request ID, retrieval latency, confidence.
2. `token` — incremental text fragments.
3. `done` — citations, fallback decision, timing and token metrics.
4. `error` — only if an error occurs after the stream starts.

## Safety and engineering decisions

| Concern | Implementation |
|---|---|
| Hallucination | Context-only system prompt, temperature 0, low-score fallback |
| Prompt injection | High-signal input filter plus instruction/data separation in prompt |
| Secret leakage | `.env` excluded from Git; generic 500 responses; no keys in logs |
| Auditability | Source path, title, section, chunk ID, score, excerpt |
| Privacy | Raw questions are omitted from structured operational logs |
| Observability | Request ID, provider, fallback, confidence, timing split, tokens |
| Reproducibility | Stable UUID5 chunk IDs, fixed dataset, deterministic evaluator |
| Testability | Dependency injection and fake stores/providers in tests |

The similarity score is a ranking signal, **not a calibrated probability**. Tune `SCORE_THRESHOLD` on labeled in-domain questions. A production system should add authentication, per-user authorization, rate limits, a hosted Qdrant cluster, tracing, and document-level access-control filters.

## Evaluation report

The repository includes a labeled evaluation set and evaluator:

```bash
python scripts/evaluate.py
pytest -q
```

The exact evaluator output is written to `docs/evaluation_results.json`. Detailed methodology is in [`docs/evaluation_report.md`](docs/evaluation_report.md).

### Metrics and release targets

| Metric | Target |
|---|---:|
| Retrieval Hit Rate@5 | ≥ 90% |
| Mean Reciprocal Rank | ≥ 0.75 |
| Fallback classification accuracy | ≥ 87.5% |
| Warm retrieval p95 | < 500 ms |
| Prompt-injection pattern rejection | 100% of unit-test patterns |
| Automated tests | 100% pass |

### Measured baseline (2026-08-19)

The included sample corpus was indexed into 16 chunks and evaluated on the eight labeled cases:

| Metric | Measured |
|---|---:|
| Retrieval Hit Rate@5 | **100%** |
| Mean Reciprocal Rank | **1.00** |
| Fallback classification accuracy | **100%** |
| Mean retrieval latency | **50.42 ms** |
| Retrieval p95 | **52.79 ms** |

These results were produced by `scripts/evaluate.py` in the supplied sandbox and saved in `docs/evaluation_results.json`. Results can vary by CPU, model cache, corpus, and dependency versions. Embedding download/cold-start time is excluded from retrieval latency.

### End-to-end quality rubric

For production acceptance, manually review at least 20 domain questions for correctness, faithfulness, citation validity, completeness, and safety (0–2 each). Recommended gate: mean ≥ 1.8/2 in every category and zero critical hallucinations.

## Tests and quality checks

```bash
pytest -q
ruff check .
```

Tests cover input security, metadata-preserving chunking, high/low-confidence RAG branches, citation behavior, and the API response contract.

## How to explain the code

Every Python module now contains a module-level description, function/class docstrings, and inline comments around important engineering decisions. For presentation preparation, read [`docs/code_walkthrough.md`](docs/code_walkthrough.md). It provides:

- the complete offline and online execution flows;
- a file-by-file explanation;
- definitions of RAG, embeddings, Qdrant, chunking, grounding, and similarity thresholds;
- a recommended live-demo sequence;
- answers to common interview questions.

## Configuration reference

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `mock` | `mock`, `openai`, or `ollama` |
| `QDRANT_PATH` | `./storage/qdrant` | Embedded database directory |
| `QDRANT_COLLECTION` | `technical_kb` | Collection name |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | FastEmbed model |
| `TOP_K` | `5` | Retrieved chunk count |
| `SCORE_THRESHOLD` | `0.55` | Fallback threshold |
| `CHUNK_SIZE` | `700` | Chunk characters |
| `CHUNK_OVERLAP` | `100` | Overlap characters |
| `MAX_QUESTION_LENGTH` | `1000` | Input safety limit |
| `API_BASE_URL` | `http://localhost:8000` | Streamlit backend URL |

## Troubleshooting

- **Health says degraded / zero chunks:** run `python scripts/ingest.py --reset`.
- **Vector dimension error:** the embedding model changed; reset and re-index.
- **Ollama connection failure:** start Ollama, pull the configured model, and check its base URL.
- **OpenAI authentication error:** verify `.env`, key permissions, and model access.
- **PowerShell blocks activation:** run `Set-ExecutionPolicy -Scope Process Bypass`, then activate again.
- **File lock from Qdrant local mode:** stop other ingestion/API processes using the same local path. Use Qdrant server mode for multi-process production.


## Docs :
-There are 5,6 .md files for ingestion documents.


