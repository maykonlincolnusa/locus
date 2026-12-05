# Locus - make targets
PYTHON ?= python3.12
VENV ?= .venv
UV ?= uv

.DEFAULT_GOAL := help

COMPOSE ?= docker compose

.PHONY: help install local-up local-down simulate train test lint bench-locks format clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Create the virtualenv and install deps (uv-managed)
	$(UV) python install 3.12 2>/dev/null || true
	$(UV) venv --python 3.12 $(VENV)
	$(UV) pip install --python $(VENV)/bin/python -e ".[dev]"

local-up: ## Start LocalStack, wait for health, and provision AWS resources
	$(COMPOSE) up -d localstack
	@echo "Waiting for LocalStack to become healthy..."
	@attempts=0; \
	while ! curl -fsS http://localhost:4566/_localstack/health >/dev/null 2>&1; do \
		attempts=$$((attempts+1)); \
		if [ $$attempts -ge 60 ]; then \
			echo "LocalStack not healthy after 60 attempts"; exit 1; \
		fi; \
		sleep 2; \
	done; \
	echo "LocalStack healthy"
	$(VENV)/bin/python scripts/provision_localstack.py

local-down: ## Stop the LocalStack environment
	$(COMPOSE) down

simulate: ## Run the urban event simulator against the local environment
	$(VENV)/bin/python tools/simulator/simulate.py

train: ## Run the ML training script with spatial validation
	$(VENV)/bin/python scripts/train_locus_ml.py

test: ## Run the pytest suite (unit + property; excludes slow/integration)
	$(VENV)/bin/pytest -m "not slow and not integration and not localstack"

lint: ## Run ruff (lint + format check)
	$(VENV)/bin/ruff check src tests tools scripts infra
	$(VENV)/bin/ruff format --check src tests tools scripts infra

format: ## Apply ruff formatting
	$(VENV)/bin/ruff format src tests tools scripts infra
	$(VENV)/bin/ruff check --fix src tests tools scripts infra

bench-locks: ## Run the aggregator lock benchmark (striped vs global)
	$(VENV)/bin/python tools/benchmarks/aggregator_locks.py

clean: ## Remove caches and build artifacts
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info src/*.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
