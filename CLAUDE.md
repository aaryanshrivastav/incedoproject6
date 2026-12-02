# CLAUDE.md

Guidance for Claude Code in this repo. `AGENTS.md` is the checked-in source of truth for workflow, stack, invariants (I1–I10) and definition of done; read it first. This file summarizes the aim and adds working notes. If the two disagree, `AGENTS.md` wins.

## Aim

**KnowledgeHubris** is an enterprise RAG knowledge assistant. It ingests PDF/DOCX/HTML/CSV/XLSX (with OCR fallback), stores chunks and embeddings in Supabase Postgres 16 + pgvector, and answers questions through a FastAPI gateway (JSON or SSE) with **verified citations**, a **refusal path** when evidence is insufficient, access control by hub/scope/ACL tags, and automated evaluation. A React web UI sits on top. Guardrails, observability, and hardening are still to come.

Two paths meet only at the knowledge repository:
- **Online:** gateway (JWT, rate limit) → input guard → query rewrite → hybrid retrieve (vector + `tsvector`, RRF k=60) → rerank → context assembly → cited generation → output guard.
- **Offline:** parse/OCR → chunk → embed → idempotent, versioned upsert.

Cross-cutting: prompt registry, evaluation, observability.

## Status (2026-12-03)

Phases 0–4 are `audit passed`. **Phase 5 (Guardrails) is next and not started.** Phases 6 (observability, prompt registry/A-B) and 7 (hardening, caching, load test, docs) follow. `src/kb/guardrails/` and `src/kb/observability/` are currently empty stubs. Exit criteria live in `docs/PHASES.md` (don't edit them or the invariants unless asked). Status fields change only via `/phase-closeout`.

**Pre-test remediation is in progress** before Phase 5: a repository audit (commit b7a608c) produced 45 fixes arranged in lanes A–G. See the "KnowledgeHubris pre-test audit" and "KnowledgeHubris fix dependency graph" artifacts (https://claude.ai/artifact/MKLQwEwiK6MvSg7BFsbaYB and https://claude.ai/artifact/7rcWp9anYLVzrjFCpJZLS2). Working agreement for this effort: one node at a time in dependency order, report after each node and wait for approval, mark the node green in both artifacts once approved, **no commits** until the owner says so. Done and approved so far: B1–B6, C-1 to C-9 (Lane C complete).

## Working rules (from AGENTS.md and `.agents/rules/`)

1. Read `AGENTS.md`, `docs/ARCHITECTURE.md`, and the current phase in `docs/PHASES.md` before work.
2. **Plan first and wait for approval before editing files.** One prompt = one scoped change = one commit. Never start later-phase work.
3. Ambiguity or a conflict with an invariant → stop and ask.
4. Every change ships with tests. Report real command output only; never claim a pass you didn't run.
5. End each task with three lists: what changed, what was verified (commands), what is unverified/deferred.
6. Commit format: `<phase>.<step>: <imperative summary>` (e.g. `5.1: input guard ...`); body lists tests and commands. No force-push or history rewrites. Don't commit `eval/reports/` (baselines in `eval/baselines/` only, as deliberate separate commits).
7. Record design choices in `docs/DECISIONS.md` (next ID: D-047). `docs/DESIGN.md` is UI reference only.
8. Audits (`/audit-phase N`) write only to `docs/audits/`, never source. Other workflows: `/phase-kickoff N`, `/fix-audit-findings N`, `/phase-closeout N`. Skills in `.agents/skills/` cover ACL filtering, cited generation, guardrails red-team, ingestion, eval harness, phase audit.

## Invariants that bite most often

- **I1** Access filter (org, hub membership/global scope, ACL tags, active status) lives **in the SQL** via `retrieval/filters.py` (`eligible_chunk_conditions` / `eligible_document_conditions`). Never post-filter. Identity, org, and tags come from the JWT, never the request body (request schemas use `extra="forbid"`). Inaccessible/missing/cross-org hubs all return identical `404`.
- **I2** Non-refusal answers must carry citations resolving to chunk IDs in the context. The model sees and cites short labels (`<chunk id="S1">`, `[[chunk:S1]]`; D-047) and the server maps them back, so the final answer carries `[[chunk:<uuid>]]`. Prompt is `answer.v2.0.0.md`. Model emits strict JSON `{answer, citations, refusal, refusal_reason}`. Empty context or score below `REFUSAL_MIN_SCORE` refuses without calling the LLM. Snippets come from stored chunk text, never LLM output.
- **I3** Retrieved text and history are untrusted, delimited (`<context>`, `<history>`), and closing tags are sanitized.
- **I4** Config only through `kb.config.Settings`; no `os.environ`/`os.getenv` in `src/`; every variable is in `.env.example`. No raw queries, document text, or PII in logs at INFO+.
- **I6/I7** Vendor SDKs are imported only in `src/kb/llm/`; every LLM call goes through `llm/client.py`'s `LLMClient`.
- **I9** Prompts are files: `prompts/<name>.vX.Y.Z.md` with a version header. No inline prompt strings.
- **I5/I8** Content-hash idempotent ingestion with versioning; `hub_id`/`scope`/`acl_tags` exist in the schema.

## Environment and stack notes

- **$0 budget, fully local models** (D-006–D-009): Ollama (`llama3.2:3b` generation, `qwen2.5:3b` judge), `BAAI/bge-base-en-v1.5` embeddings (`EMBEDDING_DIM=768`), local cross-encoder/BM25 reranker, Tesseract OCR (native Tesseract 5.5 on this Windows machine; a WSL copy also exists but is unused). Don't introduce paid/hosted providers without a decision entry.
- Hardware: CPU only (i5-1335U, ~16 GB RAM, no GPU). A full-context answer takes 30–110 s. Ollama requests always send JSON mode (so **prompts must ask for JSON**, or the model rambles), `OLLAMA_NUM_CTX` (8192 here, ~3.1 GB for llama3.2:3b), `OLLAMA_KEEP_ALIVE`, `OLLAMA_TIMEOUT_SECONDS` (per-socket-read timeout) and `OLLAMA_MAX_TOKENS` (default output cap, 1024). Both `generate()` and `stream()` are async httpx calls, so cancelling them stops Ollama. `stream()` yields text chunks and may end with one `TokenUsage` item (D-046); any consumer must handle both. `QUERY_TIMEOUT_SECONDS` (240 here) is one end-to-end budget for rewrite + retrieval + generation (D-044).
- Datastore is **cloud Supabase** (`DATABASE_URL` in `.env`); `docker compose up -d` starts Redis and a local test Postgres (`kb-postgres`, pgvector, `localhost:5433`, user/password/db `kb`). Requires pgvector ≥ 0.8.0 (iterative scan, D-020).
- **Integration tests TRUNCATE every table in `DATABASE_URL`**, which is Supabase in `.env`. Until the test-database guard (node A1) lands, never run `pytest` or `make check` unfiltered. Run fast checks with `-m "not integration and not live"`, and run integration tests against the local container by overriding the variable for that command only, e.g. `DATABASE_URL=postgresql+psycopg://kb:kb@localhost:5433/kb APP_ENV=test uv run pytest tests/integration/<file> -q`.
- Tests default to fakes in `src/kb/llm/fakes.py`. Opt-in markers: `integration`, `live`, `requires_tesseract`, `eval_fixture`. Security behavior needs negative tests (`tests/adversarial/`).
- Never read or print `.env` contents.
- Platform is Windows (PowerShell); README commands use `uv run`.

## Commands

```
uv sync
docker compose up -d                       # Redis + local test Postgres (kb-postgres, :5433)
uv run alembic upgrade head                # migrations 001-003 (runs against DATABASE_URL)
uv run pytest -q -m "not integration and not live"   # safe unit run; plain pytest wipes DATABASE_URL (see above)
uv run ruff check . && uv run ruff format --check .
uv run mypy src                            # strict
make check                                 # lint + typecheck + FULL test run: unsafe until A1 lands
uv run kb --help                           # ingest, ask, eval
uv run kb ask "<q>" --hub <id> --user-tag <t> [--show-context] [--json]
uv run kb eval setup|run|baseline set|gate|calibrate
uv run uvicorn kb.api.app:create_app --factory --host 127.0.0.1 --port 8000
npm --prefix web run dev|lint|typecheck|test|build|check:tokens|check:conversion|gen:api|e2e
uv run python scripts/export_openapi.py    # then npm run gen:api; CI fails on drift
```

Definition of done: pytest, ruff check, ruff format --check, and mypy all pass; docs updated if an interface, schema, or command changed; no TODO without a mention in the final report.

## Code map

```
src/kb/config.py        pydantic-settings, only config source
src/kb/domain/          models, enums, Protocols (LLM, Embedder, Reranker)
src/kb/db/              SQLAlchemy models, session, repositories
src/kb/ingestion/       parsers/ (pdf, docx, html, tabular), chunkers/, normalize, pipeline
src/kb/retrieval/       filters, hybrid (RRF), rerank, parents, context, rewrite, retriever
src/kb/generation/      prompts loader, generator, citations, stream, context_prompt
src/kb/rag/service.py   end-to-end answer orchestration
src/kb/llm/             client wrapper, ollama, sentence_transformers, bm25_reranker, fakes, factory
src/kb/evaluation/      metrics/, golden, generate, runner, gate, calibrate, access_oracle
src/kb/api/             app, auth, google_auth, deps, errors, middleware, ratelimit, routers/, schemas
migrations/versions/    001 initial, 002 secure alembic_version, 003 conversations/feedback
eval/                   golden/, baselines/, thresholds.json, reports/ (not committed)
web/                    React 18 + Vite + TS strict + Tailwind 3 (features/, components/ui/, pages/)
docs/DESIGN.md UI design reference only (Stitch mock-ups live in the cloud, not in the repo)
```

## API and frontend notes

- All `/v1` routes need a JWT (HS256, claims `sub, org_id, tags, hubs, roles`; roles `reader < editor < admin`). Public exceptions: `/v1/auth/google`, `/v1/auth/guest`, dev-only `/v1/dev/token` (`APP_ENV=local|test`). Any new endpoint requires auth by default and must be added to the authorization-matrix tests.
- Errors use the uniform envelope `{"error": {code, message, request_id, details?}}`; never leak stack traces, SQL, or paths. Rate limiting is Redis Lua fixed-window (429 + `Retry-After`, fail-closed by default).
- SSE: `meta` → provisional `token` deltas → authoritative `final` (validated citations). Clients must replace streamed text with `final`.
- A query turn (conversation if new, question, answer) is written in one transaction only after the answer exists (D-045); a timeout, error or disconnect stores nothing, so the question is not saved on failure.
- Frontend rules (`.agents/rules/06-frontend.md`): design tokens only (no hard-coded colors), `schema.d.ts` is generated (never hand-edit), no `dangerouslySetInnerHTML`/raw HTML markdown, never render data the API doesn't return, no controls without backend support, server is the sole authority for permissions.

## Known limitations to keep in mind

- Conversations/feedback are stored unredacted until Phase 5 PII redaction lands (see `docs/ARCHITECTURE.md`).
- Upload is synchronous with size/time caps; async queue deferred to Phase 7.
- `README.md` still says the UI is Streamlit and Phase 4 is "not started"; both are stale (React UI shipped, Phase 4 passed). Correct it only when a prompt covers docs.
- Eval thresholds in `eval/thresholds.json` are provisional pending a calibrated baseline (D-029).
- Known defects still open (see the audit artifact): the Ollama "stream" is not incremental (H1), UUID citations make the model fail to cite (H3), the default BM25 reranker discards semantic ranking (H6), no document delete (M2), and the Supabase tables have row level security off (C1). `.env` sets `OLLAMA_NUM_CTX=8192` and `QUERY_TIMEOUT_SECONDS=240`; the other Ollama settings use their defaults.
