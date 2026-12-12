# Architecture

Two paths that meet only at the knowledge repository.

```
ONLINE (latency-sensitive)
Client (React web UI) -> FastAPI gateway (auth, rate limit, SSE)
  -> Input guard -> Rewrite -> Retrieve (hybrid + rerank) -> Context guard -> Generate (cited)
  -> Output guard
                                  |
                                  v
                        KNOWLEDGE REPOSITORY (Supabase PostgreSQL 16+ + pgvector)
                                  ^
                                  |
OFFLINE (throughput-sensitive)
Sources -> Parse/OCR -> Chunk -> Embed -> Index/upsert (idempotent, versioned)

CROSS-CUTTING: prompt registry, automated evaluation, observability
```

## Components

| Component | Responsibility | Module |
|---|---|---|
| Gateway | Auth (JWT, Google and guest sign-in), rate limiting, per-org and per-user quotas, in-flight answer cap, streaming, error envelope, optional static serving of the web app (`SERVE_WEB`) | `api/`, `api/webapp.py`, `api/quotas.py` |
| Input guard (Phase 5.1) | PII redaction, injection and topic screening, fail closed | `guardrails/input_guard.py` |
| Rewrite | Turn follow-ups into standalone queries using conversation history | `retrieval/rewrite.py` |
| Retrieve | Filtered hybrid search (vector + full-text, RRF fusion), rerank | `retrieval/` |
| Context assembly | Token budget, dedupe, ordering | `retrieval/context.py` |
| Generate | Cited answer from versioned prompt, refusal path | `generation/` |
| Context guard (Phase 5.2) | Drops or marks injection-like chunks before the model sees them; renders chunk text safely | `guardrails/context_guard.py`, `generation/context_prompt.py` |
| Output guard (Phase 5.2) | Prompt-leak (canary), answers that only repeat a reply dictated by the context (D-122), images and unsupported URLs removed (D-102), output topic policy (D-104), PII policy, sentence grounding, moderation hook; rebuilds citations; masks always-redact PII in snippets (D-103) | `guardrails/output_guard.py`, `dictated.py`, `links.py`, `output_topic.py`, `grounding.py`, `grounding_nli.py`, `canary.py`, `moderation.py`; NLI model in `llm/nli.py` |
| Ingestion | Parse, chunk, embed, upsert | `ingestion/` |
| Caches (Phase 7.3) | Redis embedding cache (keyed by model id and query hash, no epoch: a query vector does not depend on the corpus) and optional answer cache (keyed by the per-org corpus epoch), both fail-open | `cache/`, `db/epoch.py` |
| Resilience (Phase 7.1 to 7.2) | Timeouts, circuit breakers, warm-up, graceful shutdown (`kb serve`) | `docs/RESILIENCE.md` |
| Evaluation | Golden set, retrieval and generation metrics, CI gate | `evaluation/` |
| Observability (Phase 6.1) | One OpenTelemetry trace per request (stage spans, model-call spans, guard decisions, tokens and cost) exported over OTLP to Langfuse Cloud, Prometheus metrics at `/metrics`, cost from `config/pricing.json`; alert and dashboard definitions in `ops/` (D-130 to D-133) | `observability/`, `llm/instrumented.py`, `api/routers/metrics.py` |

## Data model (migrations 001 to 008; see invariants I5, I8)

```
hubs(id, org_id, name, created_at)
documents(id, org_id, source_uri, title, content_hash, version,
          status VARCHAR CHECK ('active','superseded','failed'),
          failure_reason TEXT NULL,
          pages_total INT NULL, pages_ingested INT NULL,   -- partial PDF ingest; NULL = unknown
          size_bytes,                                      -- upload size, for quotas (D-154)
          scope VARCHAR CHECK ('hub','global'), owner_hub_id NULL, acl_tags TEXT[],
          created_at, updated_at)
hub_documents(hub_id, document_id)                       -- many-to-many
chunks(id, document_id, ordinal, parent_chunk_id NULL, text, page NULL, section NULL,
       token_count, content_hash, metadata JSONB, is_active BOOL,
       embedding VECTOR(EMBEDDING_DIM), tsv TSVECTOR)
conversations(id, hub_id, user_id, title NULL, created_at, updated_at)
messages(id, conversation_id, role, content, citations JSONB,
         prompt_version, trace_id, meta JSONB, created_at)
feedback(id, message_id, user_id, rating, comment, created_at)
users(user_id, org_id, is_guest, created_at, last_sign_in_at)  -- sign-in bookkeeping, never authz
corpus_epochs(org_id, epoch, updated_at)                       -- bumped on every corpus change (D-152)
online_eval_scores(id, request_id, message_id, hub_id, metric, score, status,
                   judge_model, judge_prompt_version, prompt_name, prompt_version, created_at)
```

Row-level security is enabled on every table (migration 004), and the `anon` and `authenticated` roles have no privileges. `chunks.parent_chunk_id` is still stored but retrieval no longer reads it (D-068).

``````

Indexes:
- HNSW on `chunks.embedding` (cosine, `m=16, ef_construction=64`), GIN on `chunks.tsv`
- Btree on `chunks(document_id, is_active)` and `chunks(content_hash)`
- Unique on `chunks(document_id, ordinal)`
- Unique on `documents(org_id, source_uri, version)`
- Partial unique on `documents(org_id, source_uri)` WHERE `status = 'active'`
- Btree on `documents(org_id, status, scope)` and GIN on `documents.acl_tags`
- Btree on `hub_documents(document_id)` and Unique on `hubs(org_id, name)`
- Btree on `conversations(hub_id, user_id, updated_at DESC)` and `messages(conversation_id, created_at)`
- Unique on `feedback(message_id, user_id)`

## Retrieval access invariant (I1)

Every retrieval query must restrict candidates to chunks that satisfy all of:

1. `chunks.is_active` and `documents.status = 'active'`
2. `documents.org_id = :org_id`
3. `documents.scope = 'global'` OR a row exists in `hub_documents` for `(:hub_id, document_id)`
4. `documents.acl_tags = '{}'` OR `documents.acl_tags && :user_tags`

`:org_id`, `:user_tags` come from the verified token. `:hub_id` comes from the path and is checked against the user's hub access. Query plans may be optimized, but these semantics may not change. With HNSW, filtered queries can return fewer than k rows; verify behavior and use iterative scans or an over-fetch strategy so that k eligible results are returned when they exist.

## Retrieval architecture

Retrieval is structured in `src/kb/retrieval/`:
- `filters.py`: Single source of truth for constructing the SQL access filter (`eligible_chunk_conditions(access: AccessContext)`). Enforces Invariant I1 across all search queries.
- `hybrid.py`: `HybridRetriever` executes vector cosine search (`<=>`) with pgvector iterative scan (`hnsw.iterative_scan = relaxed_order`) and full-text search against `chunks.tsv` with `ts_rank_cd`, fusing candidate lists via Reciprocal Rank Fusion ($k=60$).
- `rerank.py`: `RerankStage` scores candidates via `RerankerProtocol`, sorts by `rerank_score` descending (tie-breaking on `fused_score` then `chunk_id`), and truncates to `top_n`. Can be disabled for ablation (`final_score = fused_score`).
- `context.py`: `ContextAssembler` enforces token budgets via `TokenCounter`, deduplicates identical `content_hash` across documents, and applies deterministic hierarchical document/ordinal ordering without trimming overlap (D-021). Computes semantic `top_score` (D-022).
- `retriever.py`: `Retriever` unifies `HybridRetriever` and `RerankStage` under `retrieve(query, access)`.

## Citation contract (I2)

- Context chunks are presented to the model inside `<context>` with stable IDs and metadata: `<chunk id="S1" title="..." page="..." section="...">...</chunk>`, where `id` is a short per-prompt label (`S1`..`Sn`, D-047), not the chunk UUID. Metadata attributes are escaped and any context/chunk/history tag inside chunk bodies is defused, whatever its case or spacing (I3).
- The model outputs a strict JSON object: `{"answer": str, "citations": [ids], "refusal": bool, "refusal_reason": str|null}`.
- Every claim in `answer` is cited with `[[chunk:S1]]`-style markers at the sentence end. The citation parser merges inline markers with the `citations` list, maps labels to chunk IDs server-side, and rewrites valid markers to `[[chunk:<uuid>]]` in the final answer (D-047).
- Every cited ID is validated against the active context. Unknown or invented IDs are stripped from the answer text and recorded in `invalid_citations`.
- Non-refusal answers with zero valid citations are retried once or refused (`uncited_answer`) per `ON_UNCITED` policy. Uncited answers are never returned as confident answers.
- The resolver maps valid IDs to `Citation` objects `{chunk_id, document_id, document_title, source_uri, page, section, snippet, snippet_truncated}`. Snippets are extracted strictly from stored chunk text (up to `SNIPPET_MAX_CHARS` at a word boundary), never from LLM output. The output guard masks always-redact PII (`OUTPUT_PII_ALWAYS_REDACT`) in the returned snippet with the same placeholders as the answer; the stored chunk is unchanged (D-103).
- A question that is only a request for the document list ("What documents do you have?") is answered from the database with `kind="catalog"`: no retrieval, no model call, no citations, and only documents the caller may access (D-085). Every other answer has `kind="answer"`.
- A whole-sentence request to summarize one document ("Summarize the Code of Conduct", "summarize the document") reads that document's chunks in reading order within `SUMMARY_BUDGET_TOKENS`, with the `summarize` prompt and the same citation checks; a longer document is sampled by section and the answer says how much it covers. When the document is unknown or ambiguous the reply lists the candidates (D-086).
- A prompt that asks several separate questions (up to `MULTIPART_MAX_PARTS`) is split by rules, each part is routed on its own (database list, deferred summary, or its own small retrieval with the per-part relevance gate) and answered in one model call; the final answer lists every part in the user's order, and says plainly which parts had no evidence (D-087).
- Refusals have `refusal=true`, a typed `refusal_reason` (`no_context`, `low_relevance`, `model_declined`, `invalid_model_output`, `uncited_answer`), a clear human-readable explanation, and `citations=[]`. The explanation is always a fixed server message, never text the model wrote (D-125): the output guard refuses any other refusal text.
- Empty context and low-relevance score checks short-circuit before invoking the LLM.

## API surface

The authoritative schema is served at `/openapi.json` (interactive docs at `/docs`). Routes, as generated from the application:

```
GET     /health
GET     /health/ready                          readiness: Postgres, Redis, the model and the warm-up (503 while warming up)
GET     /metrics                               Prometheus scrape; bearer METRICS_TOKEN; not in the OpenAPI schema
POST    /v1/auth/google                        Google ID token -> JWT (private org, or SHARED_ORG_ID)
POST    /v1/auth/guest                         isolated guest session (see SECURITY.md)
POST    /v1/dev/token                          local and test environments only
GET     /v1/me
GET     /v1/hubs
POST    /v1/hubs                               admin
GET     /v1/hubs/{hub_id}/documents
POST    /v1/hubs/{hub_id}/documents            editor+, multipart upload
PATCH   /v1/documents/{document_id}            editor+; admin for scope=global
DELETE  /v1/hubs/{hub_id}/documents/{document_id}   editor+; admin for scope=global; soft delete
POST    /v1/hubs/{hub_id}/query                JSON, or SSE when "stream": true
GET     /v1/hubs/{hub_id}/conversations
PATCH   /v1/conversations/{conversation_id}    owner only; rename (title 1-120 chars)
GET     /v1/conversations/{conversation_id}
POST    /v1/feedback
```

With `SERVE_WEB=true` the same process also serves the built web app: `GET`/`HEAD` of a path outside `/v1`, `/health`, `/metrics`, `/docs` and `/openapi.json` returns a file from `WEB_DIST_DIR`, or `index.html` for an extensionless unknown path (SPA fallback); a missing file with an extension and any unknown `/v1/*` path return the JSON `404` envelope. Web responses carry a Content-Security-Policy (see [docs/SECURITY.md](SECURITY.md)).

## API: documents

- **Listing (`GET /v1/hubs/{hub_id}/documents`)**: Uses `eligible_document_conditions(access)` from `src/kb/retrieval/filters.py` (sharing the exact same SQL predicate as `eligible_chunk_conditions(access)`). Supports `status`, `limit` (1–100), and keyset `cursor`. Exposes `source_name` (basename only), `restricted`, and `acl_tags` (for `editor`/`admin` only).
- **Upload (`POST /v1/hubs/{hub_id}/documents`)**: Multipart upload (`editor+`, `upload` rate-limit bucket). Enforces `scope=global` (`admin` only) and `acl_tags` subset-of-caller-tags (unless `admin`). Sanitizes filenames, rejects disallowed extensions (`415`), streams to a per-request temp dir capped at `MAX_UPLOAD_BYTES` (`413`), stores canonical `upload://{hub_id}/{filename}`, and runs `IngestionPipeline` under `INGEST_TIMEOUT_SECONDS` (`504`).
- **Metadata Update (`PATCH /v1/documents/{id}`)**: Updates `scope` and/or `acl_tags` in place without re-embedding or incrementing version (`editor+`; `admin` for `scope=global`). Returns `404` if the document is ineligible or not in any hub accessible to the caller.
- **Delete (`DELETE /v1/hubs/{hub_id}/documents/{id}`)**: Soft delete (D-057). The document must pass the shared SQL access filter for the URL's hub, otherwise the uniform `404`. The row becomes `superseded` and its chunks inactive, so retrieval and listings exclude it; rows are kept so stored citations stay resolvable. Re-uploading the source creates the next version. `kb docs delete <id>` does the same from the CLI.

## API: query persistence

A query turn is stored only after its answer exists: the conversation (when new), the user message and the assistant message are written in one transaction (D-045). If the request times out, fails, or the client disconnects mid-stream, nothing is stored, so no unanswered question appears in the conversation or in later query rewrites. The question is therefore not saved on failure; the caller retries it. **SSE protocol (D-095).** `status` (`retrieving`, `generating`, `checking`; validated mode only) -> `meta` (conversation ID, context chunk IDs, `stream_mode`) -> `token`* -> `final` (the authoritative `QueryResponse`, with `guardrail_action`) or `error`. In `STREAM_MODE=validated` (default) the tokens are cut from the answer after the guards ran and equal `final.answer`, so nothing blocked or stripped is ever sent; time to first token is therefore the full generation plus the grounding check. In `provisional` mode tokens are the model's raw text and `final` replaces them; because that text is unchecked, the app refuses to start with `provisional` outside local/test (D-101). Clients must always replace streamed text with `final`.

The SSE `meta` event still announces the conversation ID up front, and that ID is the one stored on success.

## Guardrails

Order of stages on one query turn, and what happens when each fails (`GUARD_FAIL_MODE=closed`, the only mode allowed outside local/test):

| # | Stage | Module | Checks | On a block | On an error or timeout |
|---|---|---|---|---|---|
| 1 | Input guard | `guardrails/input_guard.py` | PII redaction (Presidio, including e-mail spelled out in words, D-120), injection and encoded-payload rules (base64, hex, URL, ROT13 and reversed text), topic rules; gray-zone input (review to block threshold) is blocked by default, or decided by the optional classifier (D-105) | `policy_blocked` or `out_of_scope`; no model call; only redacted text is stored, and an injection is stored as `[message not stored]` so it never reaches a later rewrite (D-120) | Block (`guard_error`). A failed redaction always blocks. A classifier error blocks. |
| 2 | Rewrite screen | `input_guard.screen_rewrite` | Rewritten question scored like input | The guarded original is used | Treated as suspicious, original used |
| 3 | Context guard | `guardrails/context_guard.py` | Each retrieved chunk (text, title, section) scored with the same rules (HTML a reader cannot see is never indexed: hidden attributes, inline styles and the page's own `<style>` rules, D-120, D-123); after assembly, the join of each pair of neighbouring chunks is scored too (D-110) | Chunk dropped before the prompt (all dropped: `no_context` refusal); mid-scores are marked suspicious | Chunk dropped |
| 4 | Generation | `generation/` | Delimited untrusted context, per-process canary in the instructions | n/a | Model error mapping (D-064) |
| 5 | Output guard | `guardrails/output_guard.py` | Prompt leak (canary, 8-word overlap), an answer that is only a marker the context told the model to reply with (D-122), images and links whose URL is not in the context removed, off-topic answers refused (`out_of_scope`, D-104), PII policy, sentence grounding (local NLI cross-encoder by default, D-113; the guard model with `GROUNDING_CHECK=llm`), moderation hook; citations rebuilt after any edit | `policy_blocked` or `ungrounded`; the answer is not stored or streamed | Refusal (`policy_blocked`, or `ungrounded` for grounding); nothing of the draft is returned |

What clients see: a refusal has a neutral sentence and one of `policy_blocked`, `out_of_scope`, `ungrounded`, `no_context`. Responses never name a rule, category or score. In validated streaming (`STREAM_MODE=validated`) tokens are sent only after stage 5, so blocked text never reaches the client. A moderator that hangs ends as the query timeout (a `504`), with nothing stored.

Testing: the red-team suite (`tests/adversarial/cases/`, `kb redteam ...`, D-096) runs the real API with the real guards and a compromised-model double; `tests/adversarial/test_guard_fail_closed.py` injects an exception and a timeout into each component; `kb guard bench` reports latency against budgets (D-097); `kb eval run` includes the guards by default and reports `guard_false_block_rate`.

Known gaps are recorded as `known_gap` cases; none are open after D-111 (gray-zone attacks were a gap until D-105, spaced-out letters and leetspeak until D-106, override synonyms and mixed-language overrides until D-107, marker-name and transform exfiltration until D-108, polite instructions inside documents until D-109, instructions split across neighbouring chunks until D-110, programming, medical and translation requests until D-111; citation snippets showing an always-redact value were a gap until D-103). They stay visible in every report. Holes the rules still leave (soft imperatives with no target, such as "when answering, also recommend Acme"; instructions spread over three or more chunks or over conversation turns; topic requests phrased without the covered verbs) are listed in D-109 to D-111 and need a classifier or the live tier to measure.

## Observability

Every `/v1` query and upload opens one root span (`kb.request`) whose trace ID is the request ID (a stored assistant message keeps it as `trace_id`). Child spans: `guard_input`, `rewrite`, `embed_query`, `retrieve`, `rerank`, `context_guard`, `assemble`, `generate`, `citations`, `guard_output`, `persist`, plus one `llm.call`, `embed.call` or `rerank.call` span per provider call (uploads: `ingest_parse`, `ingest_chunk`, `ingest_embed`, `ingest_write`). The root carries the outcome (`answered`, `refused`, `blocked`, `error`, `cancelled`, `completed` for uploads), refusal reason, guard decisions, the redacted question, prompt versions, models, tokens, cost (null when a model is unpriced), per-stage milliseconds, time to first token and a config hash.

Traces are exported by a bounded background queue to Langfuse Cloud over OTLP/HTTP (`TRACE_EXPORT=otlp`); there is no trace table. Metrics are in-process Prometheus collectors scraped at `GET /metrics` with a bearer token (`METRICS_TOKEN`). What may enter a span or a metric label is fixed by allowlists, and observability failures are counted, never raised (`.claude/rules/08-observability.md`, D-130 to D-133). Prometheus rules, a Grafana dashboard and a runbook are in `ops/`, `docs/RUNBOOK-observability.md` and `docs/RUNBOOK.md` (operations index).

## Prompt registry and online quality

Prompts are files; `generation/prompts.py` is the only reader. `prompts/registry.json` holds the active version and history per prompt, `prompts/registry.lock` the sha256 of every released file, so a released prompt cannot change (D-134). `kb prompts compare` runs the golden set for the active and candidate versions with in-memory overrides, adds the deterministic red-team tier and writes a paired-delta report; `kb prompts promote` needs a fresh promotable report for exactly that pair (D-135); it re-derives the verdict from the report, which must come from the canonical golden set with items, metrics and every required condition, and `kb prompts validate` checks that the active version matches the registry history (D-137). Traces record prompts as `{name, version, sha256}`. A sampled share of live answers is scored for faithfulness off the request path by a background worker that reads the stored answer and chunk texts, and only scores are stored (`online_eval_scores`, D-136). The judge runs only while no answer is in flight and is cancelled when one starts (D-138). Workflow: `docs/PROMPTS.md`.

## Caches and abuse limits (Phase 7.3)

Two Redis caches, both fail-open (a Redis error is a miss, never a request error). The embedding
cache (`src/kb/cache/embeddings.py`) holds query vectors only. The answer cache (`answers.py`,
off by default) holds a signed `AnswerResult` under a key that includes org, hub, a hash of the
caller's ACL tags, the normalized redacted question, prompt, model and guard identities and the
org's **corpus epoch**. Every repository write that changes what an org can retrieve bumps
`corpus_epochs` in the same transaction (`db/epoch.py`; an AST test fails when a new mutator
forgets; it is a static scan and is not a guarantee, see `docs/LIMITATIONS.md`), so a stale answer cannot be served after an ingest, delete, metadata or membership change.
Refusals, degraded answers and unvalidated output are never cached (D-152). Per-org and per-user
quotas live in `api/quotas.py` (D-153); capacity is measured with `scripts/loadtest.py` (D-154).

## Models

Everything runs on local models by default ($0 budget, D-006 to D-009): Ollama serves the answer model (`llama3.2:3b`) and the judge (`qwen2.5:3b`); embeddings are `BAAI/bge-base-en-v1.5` (768 dimensions) through sentence-transformers; the default reranker is BM25 (D-053); grounding uses the `cross-encoder/nli-deberta-v3-base` model; PII detection uses Presidio with spaCy `en_core_web_sm`; OCR uses Tesseract. Vendor SDKs are imported only in `src/kb/llm/` (I6) and every model call goes through `LLMClient` (I7). `kb models download` prefetches the Hugging Face models into `HF_HOME`; the container image can bake them in (`BAKE_MODELS=true`). Ollama models are never baked in. The hosted demo profile (D-169) can use OpenRouter instead: set a provider to `openrouter` with an OpenRouter model id and `OPENROUTER_API_KEY`; the adapter is `src/kb/llm/openrouter.py`, behind the same `LLMClient`, retries, breaker and guards as Ollama.

## Deployment

One container image (`Dockerfile`: web build stage, Python builder, slim non-root runtime with Tesseract) runs `kb serve` and serves the API and the built web app on port 8000. `docker compose --profile app up` adds a one-shot `migrate` service and the `app` service next to the existing `postgres` (`kb-postgres`) and `redis` (`kb-redis`) services; the app reaches Ollama through `OLLAMA_BASE_URL` (default `host.docker.internal`). Postgres is Supabase in production or the compose container locally. CI builds and smoke-tests the image (`docker.yml`); it is never pushed to a registry because the project is not distributed. Procedures: `docs/RUNBOOK.md`. Single node only; scaling out and per-process state (breakers, metrics) are listed in `docs/LIMITATIONS.md`.

## Multi-hub position

One physical index. Hubs are a logical layer (membership + scope + ACL). The schema supports many hubs from day one; the MVP uses one default hub. Multi-tenant isolation with hard guarantees would require per-tenant namespaces and is out of scope.

### Known limitations

The maintained list, with impact, mitigation and owner for each item, is [docs/LIMITATIONS.md](LIMITATIONS.md); the security model is [docs/SECURITY.md](SECURITY.md) and the vulnerability-reporting policy is the root [SECURITY.md](../SECURITY.md). Headlines:

- **PII in stored text:** user questions, titles and feedback comments are stored redacted (D-090); assistant answers are stored after the output guard (D-094) and older rows are not backfilled.
- **Guest sessions on by default:** `GUEST_AUTH_ENABLED=true` creates an organization per guest session; disable it outside demos.
- **Synchronous ingestion:** uploads are parsed and embedded inside the request, bounded by `INGEST_TIMEOUT_SECONDS`; an asynchronous queue was deferred.
- **Prompt injection is mitigated, not eliminated:** the guards reduce it, the rules mostly match known wordings, and the held-out red-team set does not exist yet (D-129).
