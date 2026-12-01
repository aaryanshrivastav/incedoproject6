# Phase 4 Audit

## Verdict

**PASS** — Every Phase 4 exit criterion (`E4.1`–`E4.9`) and applicable invariant (`I1`–`I4`, `I6`, `I7`, `I9`, `I10`) is satisfied, with zero blocker, major, or minor findings.

## Scope

- **Audited commit:** `a135e683bc5dc3961ee54a4501e9530ded03df91` (`a135e68 UI`, clean working tree)
- **Automated checks executed:**
  - `uv run --no-sync ruff check .` -> `All checks passed!`
  - `uv run --no-sync ruff format --check .` -> `165 files already formatted`
  - `uv run --no-sync mypy src` -> `Success: no issues found in 81 source files`
  - `uv run --no-sync pytest tests/unit -q` -> `83 passed in 19.05s`
  - `uv run --no-sync pytest tests/integration/test_api_foundation.py tests/integration/test_api_documents.py tests/integration/test_api_query_sse_conv_feedback.py -v` (against live Supabase Postgres + local Redis) -> `14 passed, 1 warning in 339.65s`
  - `npm --prefix web run lint && npm --prefix web run typecheck && npm --prefix web run test && npm --prefix web run build` -> ESLint clean, `tsc --noEmit` clean, Vitest `4 passed (14 tests)`, Vite production build succeeded (`dist/assets/index-DGdx1MhU.js`, `390.00 kB`)
- **Probes executed:** OpenAPI route inspection, `git grep` invariant scans, and an adversarial probe suite covering all Phase 4 probes from `probes.md` plus 3 custom probes.

## Exit Criteria

| ID | Criterion | Status | Evidence |
|---|---|---|---|
| **E4.1** | OpenAPI lists every endpoint in `docs/ARCHITECTURE.md` | **PASS** | Inspected `create_app(Settings()).openapi()["paths"]`: `/health` (`get`), `/health/ready` (`get`), `/v1/hubs` (`get`, `post`), `/v1/hubs/{hub_id}/documents` (`get`, `post`), `/v1/documents/{document_id}` (`patch`), `/v1/hubs/{hub_id}/query` (`post`), `/v1/hubs/{hub_id}/conversations` (`get`), `/v1/conversations/{conversation_id}` (`get`), `/v1/feedback` (`post`), `/v1/me` (`get`), and dev-only `/v1/dev/token` (`post` when `APP_ENV` is `local`/`test`). |
| **E4.2** | Query response includes `answer`, `citations[]`, `conversation_id`, `usage`, `prompt_version`, `refusal` flag | **PASS** | Verified in `QueryResponse` (`src/kb/api/schemas.py:58-68`), `_build_query_response` (`src/kb/api/routers/query.py:118-133`), and `test_query_json_followup_rewrite_isolation_and_restricted_refusal` (`tests/integration/test_api_query_sse_conv_feedback.py:287`). |
| **E4.3** | SSE streams tokens and ends with a final event carrying resolved citations | **PASS** | Verified in `query_hub` SSE path (`src/kb/api/routers/query.py:258-373`) emitting `meta`, `token`, `: keep-alive`, and authoritative `final` (`QueryResponse`), plus `finally` block cancelling `producer` and calling `_release_stream_slot` under `anyio.CancelScope(shield=True)`. Tested by `test_sse_streaming_events_keepalive_cancellation_and_concurrency_cap` (`tests/integration/test_api_query_sse_conv_feedback.py:441`) and `web/src/test/sse-and-citations.test.ts:15-99`. |
| **E4.4** | JWT required on all `/v1` routes; identity, org, and ACL tags come from token only | **PASS** | All `/v1` routers attach `Depends(get_auth_context)` (`src/kb/api/routers/v1.py`, `documents.py:37`, `query.py:32`, `conversations.py:31`). `JwtVerifier` (`src/kb/api/auth.py`) pins `algorithms=["HS256"]` and extracts `sub`, `org_id`, `tags`, `hubs`, `roles`. `verify_hub_access` (`src/kb/api/deps.py:34-71`) builds `AccessContext` exclusively from `AuthContext`. Request schemas (`QueryRequest`, `DocumentPatchRequest`, `FeedbackRequest`) set `ConfigDict(extra="forbid")`. Verified by `test_structural_v1_routes_require_auth` and `test_authorization_matrix_all_routes`. |
| **E4.5** | Rate limiting returns 429 with `Retry-After` | **PASS** | `rate_limit` / `_enforce_rate_limit` (`src/kb/api/ratelimit.py:52-119`) uses Redis Lua fixed-window counters and raises 429 with `Retry-After` and `X-RateLimit-*` headers. Verified by `test_rate_limiting_reset_isolation_xff_and_fail_policy` (`tests/integration/test_api_foundation.py:245`) and adversarial Probe 4 (`Retry-After: 60`). |
| **E4.6** | Uniform error envelope; no stack traces or internal paths leak | **PASS** | `error_envelope` and exception handlers (`src/kb/api/errors.py`) return `{"error": {"code", "message", "request_id"}}`, scrub raw input values from 422 errors, and return generic `"An internal server error occurred."` on unhandled 500s. Verified by `test_errors_request_ids_log_sanitation_cors_headers_and_body_limits` (`tests/integration/test_api_foundation.py:337`) and Probe 3. |
| **E4.7** | Follow-up questions use rewrite step with conversation history; test covers elliptical follow-up | **PASS** | `query_hub` (`src/kb/api/routers/query.py:199-216`) loads `REWRITE_HISTORY_TURNS * 2` recent turns and calls `QueryRewriter.rewrite` (`src/kb/retrieval/rewrite.py:59-122`), passing through unchanged when `history` is empty and rewriting via `LLMClient` + `prompts/rewrite.v1.0.0.md` when history exists. Verified by `test_query_json_followup_rewrite_isolation_and_restricted_refusal` and Probe 6. |
| **E4.8** | UI renders clickable citations showing source snippet, and thumbs up/down feedback is stored | **PASS** | `MarkdownAnswer` (`web/src/features/chat/MarkdownAnswer.tsx:61-79`) renders validated citations as clickable `[N]` `Chip` buttons opening `SourcePanel` (`web/src/features/chat/SourcePanel.tsx:53-83`) with `document_title`, `section`, `page`, and verbatim `snippet`. `FeedbackActions` (`web/src/features/chat/FeedbackActions.tsx:21-43`) persists `up`/`down` (and optional comment) via `POST /v1/feedback` (`src/kb/api/routers/conversations.py:158-205`). Verified by Vitest (`web/src/test/api-client-and-safety.test.tsx:122-138`) and backend integration test `test_conversations_pagination_isolation_cap_and_feedback` (`tests/integration/test_api_query_sse_conv_feedback.py:607`). |
| **E4.9** | Integration tests cover every endpoint including unauthorized and cross-hub attempts | **PASS** | `tests/integration/test_api_foundation.py`, `test_api_documents.py`, and `test_api_query_sse_conv_feedback.py` (14 integration tests) cover all endpoints, missing/expired/invalid JWTs (401), role matrix (403), and cross-hub/cross-org 404 masking; all 14 passed against live Supabase + Redis. |

## Invariants Checked

- **I1 (Access filter in SQL; token-only identity):** Verified `eligible_document_conditions` in `list_hub_documents` (`src/kb/api/routers/documents.py:166`) and `patch_document` (`src/kb/api/routers/documents.py:394-400`); `git grep -n "ChunkModel" -- src/` confirmed `documents.py` only queries `ChunkModel` for `func.count` on already-authorized `doc_ids`. Request bodies forbid extra fields (`user_tags`, `org_id` -> 422).
- **I2 (Grounded & cited):** SSE `final` event replaces provisional streamed text with the citation-resolved, output-guarded `QueryResponse`.
- **I3 (Untrusted content delimited):** `QueryRewriter.build_user_prompt` (`src/kb/retrieval/rewrite.py:76-92`) strips `[[chunk:...]]` markers and wraps history in `<history>...</history>`; `prompts/rewrite.v1.0.0.md:13` explicitly instructs the model to treat `<history>` as untrusted passive context. `MarkdownAnswer` renders untrusted HTML/XSS and `javascript:` URLs as inert text (`web/src/test/api-client-and-safety.test.tsx:73-89`).
- **I4 (No secrets/raw PII in config/logs):** `git grep -n -E "os\.environ|os\.getenv" -- src/` returned 0 matches.
- **I6 / I7 / I9 (Provider isolation, single LLM call path, prompts in files):** `git grep` for direct vendor SDK imports outside `src/kb/llm/` returned 0 matches; `QueryRewriter` calls `self.client.generate(...)` (`LLMClient`, `src/kb/retrieval/rewrite.py:106`) and loads `prompts/rewrite.v1.0.0.md` via `load_prompt` (`src/kb/retrieval/rewrite.py:74`).
- **I10 (Typed and tested):** `ruff check`, `ruff format --check`, `mypy --strict src`, 83 unit tests, 14 API integration tests, and 14 web Vitest tests all pass.

## Probes Executed

1. **All `/v1` routes with missing or expired JWT:** Sent `GET`/`POST`/`PATCH` across all 10 `/v1` endpoints with no `Authorization` header and with an expired HS256 token -> all returned `401`.
2. **Identity/ACL fields in request body (`user_tags`, `org_id`):** Sent `user_tags`/`org_id` in `POST /v1/hubs/{hub_id}/query`, `PATCH /v1/documents/{id}`, and `POST /v1/feedback` -> all rejected with `422` (`extra="forbid"`).
3. **Unhandled exception leak check:** Triggered `RuntimeError("secret db password=xyz at d:/project/incedoproject6/src/kb/secret.py")` inside a route -> returned `500` with `{"error": {"code": "internal_error", "message": "An internal server error occurred.", "request_id": "..."}}`, zero traceback or path leaked.
4. **Rate limiting 429 + `Retry-After`:** Exceeded `RATE_LIMIT_DEFAULT=3` on `GET /v1/me` -> returned `[200, 429, 429, 429, 429]` with `Retry-After: 60`.
5. **SSE mid-stream disconnect cleanup:** Verified by `test_sse_streaming_events_keepalive_cancellation_and_concurrency_cap` (`tests/integration/test_api_query_sse_conv_feedback.py:441`) and `finally` shield in `src/kb/api/routers/query.py:359-364` (releases Redis `stream_slots:{user_id}` and cancels `producer`).
6. **Elliptical follow-up with and without history:** `QueryRewriter.rewrite("What about 2023?", [])` returned `used_history=False` and original question without calling `LLMClient`; with prior turns it called `LLMClient` once and returned `used_history=True` with `"What is the parental leave policy for 2023?"`.
7. **Custom Probe 1 (Production mode hides `/v1/dev/token`):** `create_app` with `APP_ENV="production"` omitted `/v1/dev/token` from `openapi()["paths"]`.
8. **Custom Probe 2 (`X-Forwarded-For` spoofing with `TRUSTED_PROXY_COUNT=0`):** Rotating `X-Forwarded-For: 10.0.0.1..5` on `/v1/dev/token` still triggered `429` under IP bucket.
9. **Custom Probe 3 (Prompt injection in `<history>`):** `QueryRewriter.build_user_prompt` wrapped injected history in `<history>...</history>`, stripped `[[chunk:...]]` markers, and `prompts/rewrite.v1.0.0.md` included `UNTRUSTED DATA BOUNDARY`.

## Findings

None (`0` blockers, `0` major, `0` minor).

## Unverified

- **Playwright browser E2E (`web/e2e/app.spec.ts`):** Not executed against a live running API + Vite server in this audit (`web` component behavior was verified via Vitest unit/component tests with mocked `fetch`, and API endpoints were verified via integration tests against live Supabase + Redis).
- **Live external LLM/reranker providers:** API integration tests ran with `LLM_PROVIDER=fake`, `EMBEDDING_PROVIDER=fake`, and `RERANKER_PROVIDER=fake`.
