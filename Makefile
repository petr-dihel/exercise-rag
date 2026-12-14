.DEFAULT_GOAL := help
BIN := .venv/bin
RAG := $(BIN)/o2-rag
PYTHON_FILES := src tests kubernetes/app.py
RESULTS := research/results
APP_PORT ?= 7860
MLFLOW_PORT ?= 5000
MLFLOW_TRACKING_URI ?= sqlite:///outputs/mlflow.db

.PHONY: help install model app mlflow audit search benchmark log-results lint format test check

help:
	@awk -F ':.*## ' '/^[a-z-]+:.*## / {printf "  make %-14s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

install:  ## Install locked runtime and dev dependencies with uv
	uv sync --locked --python 3.11

model:  ## Cache the pinned E5 model and chat tokenizer
	$(RAG) download-model

app:  ## Start Gradio on http://127.0.0.1:7860
	$(RAG) ui --port $(APP_PORT)

mlflow:  ## Inspect local traces and runs in MLflow
	mkdir -p outputs
	$(BIN)/mlflow ui --backend-store-uri "$(MLFLOW_TRACKING_URI)" --host 127.0.0.1 --port $(MLFLOW_PORT)

audit:  ## Check the store snapshot and print its metadata
	$(RAG) audit

search:  ## Try BM25 without downloading a model or setting an API key
	$(RAG) search 'O2 Palladium telefon' --variant bm25_norm_store

# Only create missing measurements. The CLI refuses to overwrite an existing run.
benchmark: $(RESULTS)/dev-v1.json $(RESULTS)/test-v1.json $(RESULTS)/lexical-v2-diagnostic.json  ## Prepare charts and a Markdown summary locally
	$(RAG) report

$(RESULTS)/%-v1.json:
	$(RAG) evaluate --split $* --output $@

$(RESULTS)/lexical-v2-diagnostic.json:
	$(RAG) lexical-diagnostic --output $@

log-results: benchmark  ## Log development and test metrics to MLflow
	$(RAG) log-results $(RESULTS)/dev-v1.json
	$(RAG) log-results $(RESULTS)/test-v1.json

lint:  ## Check Python code with Ruff
	$(BIN)/ruff check $(PYTHON_FILES)

format:  ## Format Python files in place with Ruff
	$(BIN)/ruff format $(PYTHON_FILES)

test:  ## Run the offline pytest suite
	$(BIN)/pytest -q

check: lint  ## Check lint, formatting and tests without editing files
	$(BIN)/ruff format --check $(PYTHON_FILES)
	$(MAKE) test
