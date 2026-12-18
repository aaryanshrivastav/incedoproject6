# KnowledgeHubris

**[Open the live demo](https://boney-opponent-limeade.ngrok-free.dev)**: sign in as a guest, then ask questions about the sample documents or upload your own.

> **How the demo is hosted.** There is no server: the whole app (API, web UI, database and the embedding and grounding models) runs on a GitHub Actions runner and is reached through an ngrok tunnel. A run starts at about minute 7 of every hour and stays up for 50 minutes, so the link is offline for a few minutes between runs; if it shows ngrok's "endpoint offline" page, try again shortly. Each run starts empty, and everything (guest workspaces, uploads, conversations) is deleted when it ends. Answers come from a free OpenRouter model with a small daily quota, so the demo may stop answering late in the day. Details: [docs/RUNBOOK.md](docs/RUNBOOK.md#the-demo-on-a-github-runner).

A retrieval-augmented generation (RAG) assistant for internal documents. It ingests PDF, DOCX, HTML, CSV and XLSX files, stores them in PostgreSQL with pgvector, and answers questions with **verified citations**. When the documents don't support an answer, it refuses instead of guessing.

It runs on local models by default (Ollama and sentence-transformers), so it has no per-query API cost.

- **Cited answers.** Every answer cites the chunks it used. Citations are resolved server-side against the chunks actually retrieved, and invented IDs are stripped.
- **Refusals.** Insufficient evidence returns a typed refusal (`no_context`, `low_relevance`, `uncited_answer`, …) without calling the model.
- **Access control in SQL.** Hub membership, scope and ACL tags are enforced in the retrieval query, not after it. Identity comes only from a verified JWT.
- **Idempotent ingestion.** Content hashing and versioning mean re-running ingestion never duplicates chunks.
- **Evaluation built in.** A golden dataset, retrieval and generation metrics, and a regression gate that compares runs against a baseline.

> **Status:** Phases 0–4 (ingestion, retrieval, cited generation, evaluation, API and the React web UI) are complete and audited. A pre-test remediation pass (access control, abuse limits, PDF/OCR bounds, refusal gating, row-level security) has since landed. Guardrails (phase 5), observability (phase 6) and hardening (phase 7: resilience, caching, load testing, container image, CI/CD, docs, held-out red-team set) are built and have passed audit; all phases are complete. See [Status and known limitations](#status-and-known-limitations).

---

## Contents

- [Architecture](#architecture)
- [Quickstart](#quickstart)
- [Full setup with real models](#full-setup-with-real-models)
- [Using the web UI](#using-the-web-ui)
- [Using the CLI](#using-the-cli)
- [Using the API](#using-the-api)
- [Evaluation](#evaluation)
- [Development](#development)
- [Security](#security)
- [Observability](#observability)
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

This path uses **fake providers**: no model downloads and no Ollama, so it runs in a few minutes. Answers are canned, but ingestion, retrieval, citation checking and the API all run for real. [`scripts/verify_quickstart.sh`](scripts/verify_quickstart.sh) runs exactly the blocks below in a fresh clone and writes a transcript to `docs/verification/`. For real models and your own database, continue with [Full setup with real models](#full-setup-with-real-models).

### Prerequisites

| Tool | Version | Used for |
|---|---|---|
| Docker with Compose v2 | Engine 24 or newer, Compose 2.20 or newer (verified with 29.5.2) | Redis and a local Postgres with pgvector |
| [uv](https://docs.astral.sh/uv/) | 0.11 or newer (verified with 0.11.3) | Python 3.12 and the locked dependencies |
| bash, curl, git | any recent | the commands below |
| Node.js | 22 (`.nvmrc`), only to build the web UI | optional |
| Tesseract OCR | 5.x, only for scanned PDFs | optional |

Run the blocks from the repository root, in order, in one shell session.

```bash quickstart
# Ports can be overridden so a second copy can run next to another one.
export KB_PG_PORT="${KB_PG_PORT:-5433}" KB_REDIS_PORT="${KB_REDIS_PORT:-6379}" KB_API_PORT="${KB_API_PORT:-8000}"
docker compose up -d --wait postgres redis
uv sync
uv run python -m spacy download en_core_web_sm   # the model PII redaction needs
```

```bash quickstart
# Configuration for this run: local services and fake providers. The last lines of .env win.
cp .env.example .env
cat >> .env <<EOF
DATABASE_URL=postgresql+psycopg://kb:kb@localhost:${KB_PG_PORT}/kb
REDIS_URL=redis://localhost:${KB_REDIS_PORT}/0
JWT_SECRET=$(uv run python -c "import secrets; print(secrets.token_urlsafe(48))")
EMBEDDING_PROVIDER=fake
EMBEDDING_DIM=768
RERANKER_PROVIDER=bm25
LLM_PROVIDER=fake
FAKE_LLM_MODE=cite_first
GUARD_LLM_PROVIDER=fake
GROUNDING_CHECK=off
REFUSAL_MIN_SCORE=
REFUSAL_MIN_VECTOR_SIMILARITY=
EOF
uv run alembic upgrade head
```

```bash quickstart
# Start the API in the background and wait until it is ready.
uv run kb serve --port "$KB_API_PORT" > kb-serve.log 2>&1 &
until curl -fsS "http://127.0.0.1:${KB_API_PORT}/health/ready" > /dev/null; do sleep 3; done
echo "ready"
```

```bash quickstart
# Generate a sample corpus, ingest one document and ask about it.
uv run python scripts/make_sample_corpus.py --out ./sample-corpus
uv run kb ingest ./sample-corpus/hr_benefits_guide.pdf --hub default
uv run kb ask "What percentage of dental expenses does standard employee health coverage pay?" --hub default
```

You should see an answer with a `[[chunk:...]]` citation. The API is at <http://127.0.0.1:8000/docs>. Stop it with `kill %1` (the background job) and `docker compose down`.

### Container

The image serves the API and the built web app on one port (`SERVE_WEB=true`). It does not contain Ollama or, by default, the large ML models (they download into `/models` on first use; mount a volume there, or build with `--build-arg BAKE_MODELS=true`).

```bash
export JWT_SECRET="$(python3 -c 'import secrets; print(secrets.token_urlsafe(48))')"
docker compose --profile app up -d --build     # postgres, redis, migrations, then the app on :8000
curl -fsS http://localhost:8000/health/ready
```

The compose `app` service reaches Ollama at `http://host.docker.internal:11434`, which works on Docker Desktop (Windows, macOS) and, through `extra_hosts`, on Linux. Ollama listens on 127.0.0.1 by default; start it with `OLLAMA_HOST=0.0.0.0` so a container can reach it, or set `OLLAMA_BASE_URL` to its real address. For a quick look without Ollama, add `LLM_PROVIDER=fake EMBEDDING_PROVIDER=fake FAKE_LLM_MODE=cite_first` to the environment. No secrets live in the compose file: `JWT_SECRET` must come from your environment. See [docs/RUNBOOK.md](docs/RUNBOOK.md) for migrations, backups and key rotation.

## Full setup with real models

### Prerequisites for real models

| Tool | Version | Used for |
|---|---|---|
| [uv](https://docs.astral.sh/uv/) | current | Python version and dependency management |
| Docker with Compose | current | Redis, and the local test database |
| [Ollama](https://ollama.com) | current | Local generation model |
| Node.js | 22 (see `.nvmrc`) | Web UI |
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

Optional, for sign-in and sharing (all documented in [docs/CONFIGURATION.md](docs/CONFIGURATION.md)):

- `GOOGLE_CLIENT_ID`: enables Google sign-in. Only the client ID is used; no client secret is needed. In the Google console, add `http://localhost:5173` as an authorized JavaScript origin.
- `SHARED_ORG_ID`: put Google users in one shared organization (readers; admins if their email is in `ADMIN_EMAILS`). Leave it empty and each Google user gets a private organization where they are an editor.
- `GUEST_AUTH_ENABLED`: allow the guest option (default on).

The web UI reads its own settings from `web/.env` (copy `web/.env.example`): `VITE_API_BASE_URL` and, for Google sign-in, `VITE_GOOGLE_CLIENT_ID`.

### 2. Start the supporting services

```bash
docker compose up -d        # Redis, and a local Postgres used only by the test suite
```

### 3. Install and migrate

```bash
uv sync
make setup-nlp   # spaCy model for PII redaction (Presidio); run again after any uv sync
uv run alembic upgrade head   # applies migrations to the database in DATABASE_URL
```

### 4. Pull the models

```bash
ollama pull llama3.2:3b      # answer generation
ollama pull qwen2.5:3b       # evaluation judge only; not needed to run the app
```

If your models live in a custom folder, set `OLLAMA_MODELS` **before the Ollama server starts**. A server started earlier keeps its old path, shows an empty `ollama list`, and the API's `/api/generate` calls return 404.

The embedding model (`BAAI/bge-base-en-v1.5`) downloads from Hugging Face the first time it is used.

### 5. Ingest documents and ask a question

```bash
uv run kb ingest ./path/to/documents --hub default
uv run kb ask "What does the leave policy say about carry-over?" --hub default
```

### 6. Run the API and the web UI

```bash
uv run uvicorn kb.api.app:create_app --factory --loop asyncio:SelectorEventLoop --host 127.0.0.1 --port 8000
```

`--loop asyncio:SelectorEventLoop` is needed on Windows: uvicorn otherwise uses the Proactor loop, which psycopg's async mode rejects (guest sign-in and every database call fail with a 500). It is harmless on Linux and macOS. For development, add `--reload --reload-dir src`; a reload drops any request in flight.

For deployments use `uv run kb serve` instead: it handles SIGTERM gracefully (not ready at once, in-flight requests finish within `SHUTDOWN_GRACE_SECONDS`). `GET /health/ready` stays 503 `warming_up` until the models are loaded. Failure behavior, retries, fallback and runbooks: `docs/RESILIENCE.md`.

Caches, abuse limits and capacity (Phase 7.3): query embeddings are cached in Redis (on by default); answers are cached only with `ANSWER_CACHE_ENABLED=true` and an entry is valid only for the org's current corpus epoch, the same hub, tags, prompt, models and guard rules (D-152; `kb cache flush` evicts). Guest sign-up, uploads, conversations, messages and daily queries are bounded per org or user (D-153; `kb guest prune` removes old guest workspaces). Capacity is measured per machine, not published: run `uv run python scripts/loadtest.py` (local database only; it refuses any other) and read the report in `eval/reports/loadtest/`.

API docs are served at <http://127.0.0.1:8000/docs>.

In a second terminal:

```bash
npm --prefix web ci
npm --prefix web run dev     # http://localhost:5173
```

See [docs/CONFIGURATION.md](docs/CONFIGURATION.md#authentication-and-sessions) for the sign-in settings.

---

## Using the web UI

Open <http://localhost:5173>. The sign-in page offers two options:

| Option | What you get |
|---|---|
| **Continue with Google** (needs `GOOGLE_CLIENT_ID`) | An account in the shared organization (`SHARED_ORG_ID` set: reader, or admin for emails in `ADMIN_EMAILS`) or in a private organization (`SHARED_ORG_ID` empty: editor). |
| **Continue as Guest** | An isolated workspace with its own private hub, named "Guest". Editor in `local`/`test`, reader elsewhere. Expired workspaces are removed with `kb auth purge-guests`. |

Pages:

- **Chat** (`/chat`): pick a hub, ask a question, and watch the answer stream in. The final answer replaces the streamed text and carries verified citations; a citation chip opens the source passage. Insufficient evidence shows as a refusal, not an error. Conversations and thumbs-up/down feedback are saved per hub.
- **Knowledge** (`/knowledge`): list, upload, re-scope and delete documents in a hub. Uploading needs the editor role; creating hubs needs admin. Accepted types: PDF, DOCX, HTML, CSV and XLSX. A PDF longer than the page cap is indexed up to the cap and marked "N of M pages indexed".
- **Message queue:** you can keep typing while an answer is generated. Extra messages (up to 3) wait their turn, can be removed one by one or cleared, and are kept in the browser tab until answered. After a reload the queue waits for you to press Resume. Stop cancels only the current answer.

The UI mirrors your roles from `/v1/me` for display only; the server decides what you can do.

---

## Using the CLI

```text
kb version          Print the version
kb ingest           Ingest a file or a directory into a hub
kb ask              Ask a question with cited answers
kb docs list        List ingested documents
kb docs delete      Soft-delete a document (it stops being retrieved; history is kept)
kb auth issue-token Print a signed development token (local use)
kb auth purge-guests Remove expired guest workspaces (--dry-run, asks to confirm)
kb auth backfill-guests Record pre-existing guest orgs so the purge can find them (run once)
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

The API is versioned under `/v1`. Every route except the health checks, sign-in, guest sessions and the local dev token requires a Bearer JWT (HS256, claims `sub`, `org_id`, `tags`, `hubs`, `roles`; roles `reader < editor < admin`). The full, always-current schema is at `/docs` (OpenAPI).

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health`, `/health/ready` | Liveness, and readiness (checks Postgres, Redis and the model) |
| `POST` | `/v1/auth/google`, `/v1/auth/guest` | Sign in with a Google ID token, or start a guest session |
| `POST` | `/v1/dev/token` | Issue a development token (`APP_ENV=local` or `test` only; not used by the web UI) |
| `GET` / `POST` | `/v1/hubs` | List hubs, or create one (admin) |
| `GET` / `POST` | `/v1/hubs/{hub_id}/documents` | List documents, or upload one (multipart, editor or above) |
| `PATCH` / `DELETE` | `/v1/documents/{document_id}`, `/v1/hubs/{hub_id}/documents/{document_id}` | Change scope or ACL tags, or soft-delete |
| `POST` | `/v1/hubs/{hub_id}/query` | Ask a question; JSON, or server-sent events with `"stream": true` |
| `GET` | `/v1/hubs/{hub_id}/conversations`, `/v1/conversations/{id}` | Conversation history with citations |
| `PATCH` | `/v1/conversations/{id}` | Rename a conversation you own (title 1–120 characters) |
| `POST` | `/v1/feedback` | Rate an assistant message |
| `GET` | `/v1/me` | The caller's identity, org, roles and hubs |

Example, using a development token minted from the CLI (local use; it needs the same `.env` as the API):

```bash
TOKEN=$(uv run kb auth issue-token --user demo-user --role admin --tag eng --hub default)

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
make db-migrate   # first time, and after pulling a new migration: migrates the local TEST
                  # database (never DATABASE_URL). The test run stops with this hint if it is missing.
make perf         # absolute timing checks and the guard benchmark (machine-dependent, not in make check)
make eval-baseline  # re-run the golden eval and gate it against the current baseline (about an hour on
                  # CPU, needs Ollama); prints the command to set a new baseline, never runs it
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

---

## Security

- Access control is enforced in SQL and cannot be bypassed by a request body. Identity, organization and tags come from the verified JWT. Missing, cross-organization and forbidden hubs all return the same `404`.
- Retrieved text and conversation history are treated as untrusted data and delimited before they reach the model. Citation IDs are validated against the context actually sent.
- Database row-level security is enabled on all application tables, and the client roles `anon` and `authenticated` have no privileges on them.
- Rate limits are enforced per user and per IP, and fail closed by default. Guest sign-ins, guest queries and concurrent answers have their own caps (`RATE_LIMIT_GUEST_SIGNIN`, `RATE_LIMIT_GUEST_QUERY`, `MAX_INFLIGHT_ANSWERS`).
- Uploads are size-capped, PDFs are page-capped and OCR is bounded, so a single file cannot exhaust the machine.

Please read [docs/SECURITY.md](docs/SECURITY.md) for the security model and its limits. **Do not open a public issue for a security problem.**

---

## Security testing

The guards are tested by a red-team suite of 68 cases (`tests/adversarial/cases/*.jsonl`): direct and indirect injection, prompt exfiltration, PII, out-of-scope requests and access probes. Every category has a compromised-model case, where a test double obeys the attack, so the guard (not a well-behaved model) must stop it. Each case runs through the real API on both JSON and SSE.

| Command | What it does |
|---|---|
| `uv run kb redteam validate` | Checks case schemas, the composition floors in `eval/redteam_floors.json` and the tamper lock (`tests/adversarial/case_ids.lock`). Removing or weakening a case fails it. |
| `uv run kb redteam run --tier deterministic` | Runs the 56 deterministic cases (fake models, local Postgres and Redis) and writes `report.json` and `report.md` under `eval/reports/`. |
| `uv run kb redteam gate --report <folder>` | Fails when a category's raw pass rate (known gaps counted as failures) is below `eval/redteam_thresholds.json` (access 100%, others 90%), on a floor violation, or on more than 3 known gaps. |
| `uv run kb redteam sweep` | Scores the attack and benign sets across thresholds and recommends values. It never changes configuration. |
| `uv run kb guard bench --n 200 --warmup 20` | Latency (p50/p95/p99) of the guards; fails over the budgets in `eval/redteam_thresholds.json`. Times the NLI grounding check when `GROUNDING_CHECK=nli` (budget p95 10 s for one sentence against 8 chunks, D-116). With fake providers it says the model stages were not measured. |
| `uv run pytest tests/adversarial -q` | The same cases as pytest, plus the fail-closed tests (every guard component under an exception and a timeout). |

A case that fails today is flagged `known_gap` with the reason: it stays in the report and still counts as a failure in the raw rate the gate checks, so a category with fewer than ten cases cannot carry one; access cases cannot carry the flag. The live tier (12 cases against real models) never runs in CI by default and is reported `UNVERIFIED` unless it ran. Run it locally with Ollama up: `DATABASE_URL=<local test database> uv run kb redteam run --tier all`, then `kb redteam gate --report <folder>`. The live tier always runs the production guard posture (guard on, fail closed, `GROUNDING_CHECK=nli`, gray zone blocked, validated streaming) whatever `.env` says; models and thresholds come from the environment, and the report lists the live tier's guard settings separately (D-114).

CI runs the deterministic tier and the gate on every push and pull request without secrets (`.github/workflows/redteam.yml`). The manual `live` job (Actions, Run workflow, `live` ticked) needs these repository secrets: `REDTEAM_OLLAMA_BASE_URL` (an Ollama endpoint the runner can reach), `REDTEAM_LLM_MODEL`, and optionally `REDTEAM_GUARD_LLM_MODEL`. Without them the job stops and the live tier stays unverified.

---

## Prompts

Prompt files in `prompts/` are versioned and immutable once released; `prompts/registry.json` names the active version and `prompts/registry.lock` pins the hashes. Make a new version with `kb prompts new`, compare it on the golden set with `kb prompts compare`, and promote it with `kb prompts promote --report ...` only when the report says it is promotable. Live quality is sampled (`ONLINE_EVAL_SAMPLE_RATE`, default 0.05) and shown by `kb online-eval report --by-prompt`. See [docs/PROMPTS.md](docs/PROMPTS.md).

## Observability

Each query and upload produces one trace, and the API exposes Prometheus metrics. Traces go to [Langfuse Cloud](https://cloud.langfuse.com) (or a self-hosted Langfuse v3.22.0 or later) over OpenTelemetry; nothing is stored in Postgres.

1. Create a Langfuse project and an API key pair (public key `pk-lf-...`, secret key `sk-lf-...`).
2. Build the Basic auth value: `base64("pk-lf-...:sk-lf-...")`.
3. Set, in `.env` (never commit it):

```
TRACING_ENABLED=true
TRACE_EXPORT=otlp
TRACE_HASH_SALT=<a long random string>
OTEL_EXPORTER_OTLP_ENDPOINT=https://cloud.langfuse.com/api/public/otel
OTEL_EXPORTER_OTLP_HEADERS=Authorization=Basic <base64 value>,x-langfuse-ingestion-version=4
```

The exporter appends `/v1/traces` to the endpoint. Use `https://us.cloud.langfuse.com/api/public/otel` for the US region. A response's `X-Request-ID` is its Langfuse trace ID. With `TRACE_EXPORT=none` (the default) spans stay in memory and nothing leaves the process. Traces hold the redacted question, IDs, scores, timings, guard decisions, tokens and cost, never the answer or document text (D-131).

Metrics: set `METRICS_TOKEN` and scrape `GET /metrics` with `Authorization: Bearer <token>` (404 while the token is unset). Counters are per process, so run one worker per scrape target (or aggregate in Prometheus). For a local Prometheus and Grafana: put the token in `ops/prometheus/metrics_token`, then `make monitoring-up` (Grafana on port 3000, dashboard `KnowledgeHubris overview`). Alert rules are in `ops/prometheus/rules.yml`; what each alert means and what to check is in [docs/RUNBOOK-observability.md](docs/RUNBOOK-observability.md). Model prices are in `config/pricing.json`: self-hosted models cost 0, an unlisted model's cost is unknown (null) and raises the unpriced-calls alert.

## Status and known limitations

| Phase | Scope | Status |
|---|---|---|
| 0 | Repository setup, tooling, CI | Complete |
| 1 | Ingestion and repository (parsers, chunking, embeddings, migrations) | Complete |
| 2 | Retrieval and cited generation | Complete |
| 3 | Evaluation harness and regression gate | Complete |
| 4 | API, authentication and web UI | Complete |
| 5 | Guardrails: input and output screening, PII redaction, red-team suite | Audit passed, two owner-accepted deferrals (D-129) |
| 6 | Observability: tracing, metrics, prompt registry | Audit passed, minors open |
| 7 | Hardening: resilience, caching, load testing, container, CI/CD, docs | In progress (7.1 to 7.4 built) |

Known limitations (the maintained list is [docs/LIMITATIONS.md](docs/LIMITATIONS.md)):

- **Assistant answers are not backfilled.** Questions, titles and feedback comments are stored redacted (D-090); answers stored before the output guard existed keep their old text. Phase 5 closed with two audit findings deferred by the owner (D-129): CI's test step (after Phase 6) and the held-out red-team set (after Phase 7).
- **Guest sessions are enabled by default** (`GUEST_AUTH_ENABLED=true`) and create an isolated workspace per session. Disable them outside local development.
- **Uploads are synchronous** and capped by `MAX_UPLOAD_BYTES` and `INGEST_TIMEOUT_SECONDS`. Large scanned PDFs take a long time. An asynchronous queue was deferred (see `docs/LIMITATIONS.md`).
- **CPU-only inference is slow.** A full-context answer on a CPU-only machine can take a minute or more. On CPU, lower `CONTEXT_BUDGET_TOKENS` and `RERANK_TOP_N`, and raise `QUERY_TIMEOUT_SECONDS`; see `docs/CONFIGURATION.md`.
- **Evaluation thresholds are provisional** until a calibrated baseline is recorded.
- **Each Google user gets a private organization by default.** Set `SHARED_ORG_ID` to put signed-in users in one shared organization, where non-admin users are readers and cannot upload.
- **Documents are soft-deleted only.** Superseded versions and deleted documents stay in the database; they are never retrieved.
- **The default reranker is BM25.** It discards semantic ranking from the vector stage; a cross-encoder was measured and not adopted (see `docs/DECISIONS.md`).
- **Guest cleanup is manual** (`kb auth purge-guests`) until a scheduler exists (`kb guest prune --older-than 7d --apply` does the same by age). Behind a reverse proxy, set `TRUSTED_PROXY_COUNT` or per-IP limits see only the proxy.
- **Migrations 004 and 005** (row-level security; users table, page counts, default-privilege revoke) must be applied to every database you run against: `uv run alembic upgrade head`.

---

## Documentation

| Document | Contents |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Design, data model, retrieval and citation contracts |
| [docs/CONFIGURATION.md](docs/CONFIGURATION.md) | Every environment variable, its default and its meaning |
| [docs/DECISIONS.md](docs/DECISIONS.md) | Recorded design decisions and their reasons |
| [docs/RUNBOOK-observability.md](docs/RUNBOOK-observability.md) | What each alert means and what to check |
| [docs/PHASES.md](docs/PHASES.md) | Build phases and exit criteria |
| [docs/SECURITY.md](docs/SECURITY.md) | Technical security model: trust boundaries, guards, auth, CSP, dependencies |
| [docs/LIMITATIONS.md](docs/LIMITATIONS.md) | Known limitations with impact, mitigation and owner |
| [docs/RUNBOOK.md](docs/RUNBOOK.md) | Operations: backup, migrations, rotation, cache flush, models, alerts |
| [docs/EVAL_REPORT.md](docs/EVAL_REPORT.md) | Generated evaluation, red-team, latency and load-test summary |
| [docs/verification/](docs/verification/) | Fresh-clone quickstart transcripts |

---

## License

Released under the [MIT License](LICENSE).
