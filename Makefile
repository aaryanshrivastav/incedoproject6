.PHONY: up down test lint typecheck check setup-nlp

up:
	docker compose up -d

down:
	docker compose down

test:
	uv run pytest -q

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy --strict src

check: lint typecheck test

# The spaCy model Presidio needs for PII redaction (not a locked dependency; run after uv sync).
setup-nlp:
	uv run python -m spacy download en_core_web_sm

# Optional local Prometheus + Grafana (docker-compose.monitoring.yml); see docs/RUNBOOK-observability.md.
.PHONY: monitoring-up monitoring-down
monitoring-up:
	docker compose -f docker-compose.monitoring.yml up -d

monitoring-down:
	docker compose -f docker-compose.monitoring.yml down
