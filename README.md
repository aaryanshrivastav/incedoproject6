# KnowledgeHubris

A retrieval-augmented generation (RAG) assistant for internal documents. It ingests PDF, DOCX, HTML, CSV and XLSX files, stores them in PostgreSQL with pgvector, and answers questions with **verified citations**. When the documents don't support an answer, it refuses instead of guessing.

It runs on local models by default (Ollama and sentence-transformers), so it has no per-query API cost.

- **Cited answers.** Every answer cites the chunks it used. Citations are resolved server-side against the chunks actually retrieved, and invented IDs are stripped.
- **Refusals.** Insufficient evidence returns a typed refusal (`no_context`, `low_relevance`, `uncited_answer`, …) without calling the model.
- **Access control in SQL.** Hub membership, scope and ACL tags are enforced in the retrieval query, not after it. Identity comes only from a verified JWT.
- **Idempotent ingestion.** Content hashing and versioning mean re-running ingestion never duplicates chunks.
- **Evaluation built in.** A golden dataset, retrieval and generation metrics, and a regression gate that compares runs against a baseline.

> **Status:** Phases 0–4 (ingestion, retrieval, cited generation, evaluation, API and web UI) are complete. Guardrails, observability and hardening are not yet built. See [Status and known limitations](#status-and-known-limitations).

---

## Contents

- [Architecture](#architecture)
- [Quickstart](#quickstart)
- [Using the CLI](#using-the-cli)
- [Using the API](#using-the-api)
- [Evaluation](#evaluation)
- [Development](#development)
- [Security](#security)
- [Status and known limitations](#status-and-known-limitations)
- [Documentation](#documentation)
- [License](#license)

---

## Architecture

Two paths meet only at the knowledge repository:

```
ONLINE  (query path)
  Web UI / client -> API gateway (JWT, rate limits, SSE)
    -> input checks -> query rewrite (follow-up questions)
    -> hybrid retrieval (vector + full-text, RRF fusion, access filter in SQL)
    -> rerank -> context assembly (token budget)
    -> cited generation (versioned prompt, JSON output, refusal path)
    -> citation validation -> answer

OFFLINE (ingestion path)
  Files -> parse (+ OCR fallback) -> chunk (table-aware) -> embed -> upsert (idempotent, versioned)

                 PostgreSQL 16+ with pgvector (Supabase or any Postgres)
```

The full design, data model and invariants are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

**Stack:** Python 3.12, FastAPI, SQLAlchemy 2 and Alembic, pgvector, Redis (rate limits and stream slots), Ollama, sentence-transformers, Tesseract OCR, React 18 with TypeScript and Vite.

---

## Quickstart

### Prerequisites

| Tool | Version | Used for |
|---|---|---|
| [uv](https://docs.astral.sh/uv/) | current | Python version and dependency management |
| Docker with Compose | current | Redis, and the local test database |
| [Ollama](https://ollama.com) | current | Local generation model |
| Node.js | 20 (see `.nvmrc`) | Web UI |
| PostgreSQL 16+ with pgvector | 16+ | Application database. Supabase works. |
| Tesseract OCR | 5.x | OCR for scanned PDFs (optional, but needed for scanned pages) |

The Python version is pinned to 3.12 in `pyproject.toml`; `uv` installs it for you.

### 1. Configure

```bash
cp .env.example .env
```

Edit `.env` and set at least:

- `DATABASE_URL`: your PostgreSQL URL (`postgresql+psycopg://…`).
- `JWT_SECRET`: a long random value. For example: `python -c "import secrets; print(secrets.token_urlsafe(48))"`.

Every variable is documented in [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

### 2. Start the supporting services

```bash
docker compose up -d        # Redis, and a local Postgres used only by the test suite
```

### 3. Install and migrate

```bash
uv sync
uv run alembic upgrade head   # applies migrations to the database in DATABASE_URL
```

### 4. Pull the models

```bash
ollama pull llama3.2:3b      # answer generation
ollama pull qwen2.5:3b       # evaluation judge only; not needed to run the app
```

The embedding model (`BAAI/bge-base-en-v1.5`) downloads from Hugging Face the first time it is used.

### 5. Ingest documents and ask a question

```bash
uv run kb ingest ./path/to/documents --hub default
uv run kb ask "What does the leave policy say about carry-over?" --hub default
```

### 6. Run the API and the web UI

```bash
uv run uvicorn kb.api.app:create_app --factory --host 127.0.0.1 --port 8000
```

API docs are served at <http://127.0.0.1:8000/docs>.

In a second terminal:

```bash
npm --prefix web ci
npm --prefix web run dev     # http://localhost:5173
```

Sign-in options in the UI depend on configuration: a dev token (local and test environments only), a guest session, or Google sign-in when `GOOGLE_CLIENT_ID` is set. See [docs/CONFIGURATION.md](docs/CONFIGURATION.md#authentication-and-sessions).

---

## Using the CLI

```text
kb version          Print the version
kb ingest           Ingest a file or a directory into a hub
kb ask              Ask a question with cited answers
kb docs list        List ingested documents
kb docs delete      Soft-delete a document (it stops being retrieved; history is kept)
kb auth issue-token Issue a signed development token (local use)
kb auth purge-guests Remove expired guest workspaces
kb eval …           Evaluation: setup, check-corpus, run, gate, calibrate, golden, baseline
```

Useful options:

```bash
uv run kb ask "…" --hub default --user-tag finance   # simulate an ACL tag
uv run kb ask "…" --hub default --show-context       # show the retrieved context
uv run kb ask "…" --hub default --json               # full answer as JSON
uv run kb ingest ./docs --hub default --scope hub --acl-tag eng
```

Run `uv run kb <command> --help` for the full list.

---

## Using the API

The API is versioned under `/v1`. Every route except the health checks, sign-in, guest sessions and the local dev token requires a Bearer JWT. The full, always-current schema is at `/docs` (OpenAPI).

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health`, `/health/ready` | Liveness, and readiness (checks Postgres, Redis and the model) |
| `POST` | `/v1/auth/google`, `/v1/auth/guest` | Sign in with a Google ID token, or start a guest session |
| `POST` | `/v1/dev/token` | Issue a development token (`APP_ENV=local` or `test` only) |
| `GET` / `POST` | `/v1/hubs` | List hubs, or create one (admin) |
| `GET` / `POST` | `/v1/hubs/{hub_id}/documents` | List documents, or upload one (multipart, editor or above) |
| `PATCH` / `DELETE` | `/v1/documents/{document_id}`, `/v1/hubs/{hub_id}/documents/{document_id}` | Change scope or ACL tags, or soft-delete |
| `POST` | `/v1/hubs/{hub_id}/query` | Ask a question; JSON, or server-sent events with `"stream": true` |
| `GET` | `/v1/hubs/{hub_id}/conversations`, `/v1/conversations/{id}` | Conversation history with citations |
| `POST` | `/v1/feedback` | Rate an assistant message |
| `GET` | `/v1/me` | The caller's identity, org, roles and hubs |

Example, using a development token:

```bash
TOKEN=$(curl -s -X POST http://127.0.0.1:8000/v1/dev/token \
  -H "Content-Type: application/json" \
  -d '{"user_id":"demo-user","roles":["admin"],"tags":["eng"],"hubs":["default"]}' \
  | jq -r .access_token)

HUB_ID=$(curl -s http://127.0.0.1:8000/v1/hubs -H "Authorization: Bearer $TOKEN" \
  | jq -r '.[] | select(.name=="default") | .id')

curl -s -X POST "http://127.0.0.1:8000/v1/hubs/$HUB_ID/query" \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"question":"What is the retrieval access rule?","stream":false}' | jq .
```

Errors use one envelope: `{"error": {"code", "message", "request_id", "details"?}}`. Stack traces, SQL and file paths are never returned.

---

## Evaluation

The evaluation harness measures retrieval (recall, precision, MRR, nDCG), behaviour (refusal accuracy, citation validity, access and answer leaks) and generation quality (faithfulness, answer relevance, context precision and recall, judged by a model).

```bash
uv run kb eval setup --plan eval/golden/corpus_plan.json --root <corpus-dir>   # idempotent ingest
uv run kb eval check-corpus --plan eval/golden/corpus_plan.json --root <corpus-dir>
uv run kb eval run --golden eval/golden/golden.jsonl --out eval/reports
uv run kb eval gate --report eval/reports/<run> --baseline eval/baselines/default.json --thresholds eval/thresholds.json
uv run kb eval calibrate --report eval/reports/<run>        # suggest a REFUSAL_MIN_SCORE
```

Evaluation reports are written to `eval/reports/` and are not committed. Baselines in `eval/baselines/` are promoted deliberately, in their own commit. The current thresholds are provisional until a calibrated baseline is recorded.

---

## Development

```bash
make check    # lint, type check and the full test run (needs docker compose up -d)
```

| Task | Command |
|---|---|
| Fast unit tests (no database) | `uv run pytest -q -m "not integration and not live"` |
| Integration tests (local Postgres) | `uv run pytest -q -m integration` |
| Lint and format check | `uv run ruff check . && uv run ruff format --check .` |
| Type check (strict) | `uv run mypy src` |
| Web checks | `npm --prefix web run lint`, `… typecheck`, `… test` |
| Regenerate the web API types | `uv run python scripts/export_openapi.py && npm --prefix web run gen:api` |

Tests never touch the database in `DATABASE_URL`. They run against a local `TEST_DATABASE_URL`, which defaults to the Compose container and must be a local host. A test run cannot truncate a shared database.

For the workflow, conventions and pull-request checklist, see [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Security

- Access control is enforced in SQL and cannot be bypassed by a request body. Identity, organization and tags come from the verified JWT. Missing, cross-organization and forbidden hubs all return the same `404`.
- Retrieved text and conversation history are treated as untrusted data and delimited before they reach the model. Citation IDs are validated against the context actually sent.
- Database row-level security is enabled on all application tables, and the client roles `anon` and `authenticated` have no privileges on them.
- Rate limits are enforced per user and per IP, and fail closed by default.

Please read [SECURITY.md](SECURITY.md) for the security model, its limits and how to report a vulnerability. **Do not open a public issue for a security problem.**

---

## Status and known limitations

| Phase | Scope | Status |
|---|---|---|
| 0 | Repository setup, tooling, CI | Complete |
| 1 | Ingestion and repository (parsers, chunking, embeddings, migrations) | Complete |
| 2 | Retrieval and cited generation | Complete |
| 3 | Evaluation harness and regression gate | Complete |
| 4 | API, authentication and web UI | Complete |
| 5 | Guardrails: input and output screening, PII redaction, red-team suite | Planned |
| 6 | Observability: tracing, metrics, prompt registry | Planned |
| 7 | Hardening: resilience, caching, load testing, asynchronous ingestion | Planned |

Known limitations, which will be addressed in the phases above:

- **No PII redaction yet.** Questions, answers and feedback comments are stored unredacted until Phase 5.
- **Guest sessions are enabled by default** (`GUEST_AUTH_ENABLED=true`) and create an isolated workspace per session. Disable them outside local development.
- **Uploads are synchronous** and capped by `MAX_UPLOAD_BYTES` and `INGEST_TIMEOUT_SECONDS`. Large scanned PDFs take a long time. Asynchronous ingestion is planned for Phase 7.
- **CPU-only inference is slow.** A full-context answer on a CPU-only machine can take a minute or more. On CPU, lower `CONTEXT_BUDGET_TOKENS` and `RERANK_TOP_N`, and raise `QUERY_TIMEOUT_SECONDS`; see `docs/CONFIGURATION.md`.
- **Evaluation thresholds are provisional** until a calibrated baseline is recorded.
- **Each Google user gets a private organization by default.** Set `SHARED_ORG_ID` to put signed-in users in one shared organization. Shared-hub and admin workflows are currently exercised with development tokens.

---

## Documentation

| Document | Contents |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Design, data model, retrieval and citation contracts |
| [docs/CONFIGURATION.md](docs/CONFIGURATION.md) | Every environment variable, its default and its meaning |
| [docs/DECISIONS.md](docs/DECISIONS.md) | Recorded design decisions and their reasons |
| [docs/PHASES.md](docs/PHASES.md) | Build phases and exit criteria |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Development workflow, conventions and review checklist |
| [SECURITY.md](SECURITY.md) | Security model, limits and vulnerability reporting |
| [CHANGELOG.md](CHANGELOG.md) | Notable changes by release |

---

## License

Released under the [MIT License](LICENSE).
