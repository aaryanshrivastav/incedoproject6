.PHONY: up down test lint typecheck check setup-nlp db-migrate perf eval-baseline

up:
	docker compose up -d

down:
	docker compose down

test:
	uv run pytest -q --cov=src/kb --cov-report=term-missing:skip-covered --cov-fail-under=86

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy --strict src

# `make check` runs the whole suite against the local test database (docker compose up -d).
# On a fresh clone run `make up` and `make db-migrate` first; the suite stops with that hint if not.
check: lint typecheck test

# Migrate the local TEST database (never DATABASE_URL, which holds the real one; D-049).
db-migrate:
	uv run python scripts/db_migrate.py

# Absolute wall-clock checks (not part of `make test`; machine-dependent) and the guard benchmark.
perf:
	uv run pytest -q -m perf tests/perf
	uv run kb guard bench

# Re-run the golden eval and gate it against the CURRENT baseline. Takes close to an hour on CPU
# and needs the real local models. Prints the command to set a new baseline; never sets one.
eval-baseline:
	uv run python scripts/eval_baseline.py

# The spaCy model Presidio needs for PII redaction (not a locked dependency; run after uv sync).
setup-nlp:
	uv run python -m spacy download en_core_web_sm

# Optional local Prometheus + Grafana (docker-compose.monitoring.yml); see docs/RUNBOOK-observability.md.
.PHONY: monitoring-up monitoring-down
monitoring-up:
	docker compose -f docker-compose.monitoring.yml up -d

monitoring-down:
	docker compose -f docker-compose.monitoring.yml down
