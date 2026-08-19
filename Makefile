# Short aliases for the commands documented in README.md.
.PHONY: install ingest api ui test evaluate lint clean

# Install runtime, UI, test, and lint dependencies into the active environment.
install:
	python -m pip install --upgrade pip
	pip install -r requirements.txt

# Reset and rebuild the local Qdrant collection from sample documents.
ingest:
	python scripts/ingest.py --reset

# Run the versioned API with automatic reload for local development.
api:
	uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Run the separate Streamlit client (the API must also be running).
ui:
	streamlit run streamlit_app.py

# Execute deterministic unit and API tests.
test:
	pytest -q

# Measure source ranking, fallback accuracy, and retrieval latency.
evaluate:
	python scripts/evaluate.py

# Enforce import order, modern syntax, and style rules.
lint:
	ruff check .

# Delete reproducible runtime artifacts without removing source documents.
clean:
	rm -rf storage/qdrant logs/*.log .pytest_cache __pycache__
