# Local Operations Runbook

## Setup
Create a Python 3.11 virtual environment, activate it, install `requirements.txt`, and copy `.env.example` to `.env`. Run the ingestion command before starting the API. The first ingestion downloads the embedding model and can take several minutes.

## Starting services
Start the backend with `uvicorn app.main:app --reload --host 0.0.0.0 --port 8000`. In a second terminal, start the interface with `streamlit run streamlit_app.py`. The Streamlit application calls the backend URL configured by `API_BASE_URL`.

## LLM choices
Mock mode needs no credentials and is suitable for setup verification. For OpenAI, set `LLM_PROVIDER=openai`, provide `OPENAI_API_KEY`, and choose an OpenAI model. For private local generation, install Ollama, pull the configured model, and set `LLM_PROVIDER=ollama`.

## Troubleshooting
If health reports zero chunks, run ingestion again. If the embedding model changes, reset the collection because vector dimensions may differ. If Ollama cannot be reached, verify that its process is running and that `OLLAMA_BASE_URL` is correct. API logs are written to standard output and `logs/app.log`.
