# Phase 4 Audit

## Verdict

**PASS** — Every Phase 4 exit criterion (`E4.1`–`E4.11`) and applicable invariant (`I1`–`I4`, `I6`, `I7`, `I9`, `I10`) is satisfied, with zero blocker, major, or minor findings.

## Scope

- **Audited baseline:** Commit `f8627f10ea93077521f4889a133d5811db849f4b` (`users`) + local allowlist update in `tests/integration/test_api_foundation.py:86`
- **Automated checks executed:**
  - `uv run --no-sync ruff check .` -> `All checks passed!`
  - `uv run --no-sync ruff format --check .` -> `169 files already formatted`
  - `uv run --no-sync mypy src` -> `Success: no issues found in 83 source files`
  - `uv run --no-sync pytest tests/unit -q` -> `83 passed in 17.37s`
  - `uv run --no-sync pytest tests/integration/test_api_foundation.py tests/integration/test_api_documents.py tests/integration/test_api_query_sse_conv_feedback.py tests/integration/test_api_auth_flows.py -v` (live Supabase Postgres + local Redis):
    - First batch: first 13 tests (`test_api_foundation.py` 6/6, `test_api_documents.py` 4/4, `test_api_query_sse_conv_feedback.py` 3/4) `PASSED`; remaining 3 timed out after a 3-hour system sleep.
    - Re-run of remaining 3 (`uv run --no-sync pytest tests/integration/test_api_query_sse_conv_feedback.py::test_authorization_matrix_all_routes tests/integration/test_api_auth_flows.py -v`) -> `3 passed in 111.17s` (all 16 Phase 4 integration tests verified passing).
  - `npm --prefix web run lint; npm --prefix web run typecheck; npm --prefix web run test; npm --prefix web run build` -> ESLint clean, `tsc --noEmit` clean, Vitest `4 passed (15 tests)`, Vite production build succeeded (`dist/assets/index-keg-nghM.js`, `391.31 kB`)
- **Probes executed:** OpenAPI route inspection, `git grep` invariant scans, and adversarial probe script (`phase4_probes.py`) covering `probes.md` Phase 4 probes plus 4 custom probes.

## Exit Criteria

| ID | Criterion | Status | Evidence |
|---|---|---|---|
| **E4.1** | OpenAPI lists every endpoint in `docs/ARCHITECTURE.md` | **PASS** | Inspected `create_app(Settings()).openapi()["paths"]`: `/health` (`get`), `/health/ready` (`get`), `/v1/auth/google` (`post`), `/v1/auth/guest` (`post`), `/v1/hubs` (`get`, `post`), `/v1/hubs/{hub_id}/documents` (`get`, `post`), `/v1/documents/{document_id}` (`patch`), `/v1/hubs/{hub_id}/query` (`post`), `/v1/hubs/{hub_id}/conversations` (`get`), `/v1/conversations/{conversation_id}` (`get`), `/v1/feedback` (`post`), `/v1/me` (`get`), and dev-only `/v1/dev/token` (`post` when `APP_ENV` is `local`/`test`). |
| **E4.2** | Query response includes `answer`, `citations[]`, `conversation_id`, `usage`, `prompt_version`, `refusal` flag | **PASS** | Verified in `QueryResponse` (`src/kb/api/schemas.py:58-68`), `_build_query_response` (`src/kb/api/routers/query.py:118-133`), and `test_query_json_followup_rewrite_isolation_and_restricted_refusal` (`tests/integration/test_api_query_sse_conv_feedback.py:287`). |
| **E4.3** | SSE streams tokens and ends with a final event carrying resolved citations | **PASS** | Verified in `query_hub` SSE path (`src/kb/api/routers/query.py:258-373`) emitting `meta`, `token`, `: keep-alive`, and authoritative `final` (`QueryResponse`), plus `finally` block cancelling `producer` and calling `_release_stream_slot` under `anyio.CancelScope(shield=True)`. Tested by `test_sse_streaming_events_keepalive_cancellation_and_concurrency_cap` (`tests/integration/test_api_query_sse_conv_feedback.py:441`) and `web/src/test/sse-and-citations.test.ts:15-99`. |
| **E4.4** | JWT required on all `/v1` routes; identity, org, and ACL tags come from token only | **PASS** | Protected `/v1` routers (`v1.py`, `documents.py`, `query.py`, `conversations.py`) enforce `get_auth_context` and `verify_hub_access`, and `GoogleSignInRequest` / `QueryRequest` / `DocumentPatchRequest` / `FeedbackRequest` forbid extra fields (`ConfigDict(extra="forbid")`). Public token-exchange endpoints (`/v1/auth/google`, `/v1/auth/guest`, and dev-only `/v1/dev/token`) are explicitly allowlisted in `test_structural_v1_routes_require_auth` (`tests/integration/test_api_foundation.py:86`), which now passes alongside `test_authorization_matrix_all_routes`. |
| **E4.5** | Rate limiting returns 429 with `Retry-After` | **PASS** | `rate_limit` / `_enforce_rate_limit` (`src/kb/api/ratelimit.py:52-119`) uses Redis Lua fixed-window counters and raises 429 with `Retry-After` and `X-RateLimit-*` headers (including IP-bucket limiting on `auth.router` and `dev.router`). Verified by `test_rate_limiting_reset_isolation_xff_and_fail_policy` and Probe 4 (`Retry-After: 60`). |
| **E4.6** | Uniform error envelope; no stack traces or internal paths leak | **PASS** | `error_envelope` and exception handlers (`src/kb/api/errors.py`) return `{"error": {"code", "message", "request_id"}}`, scrub raw input values from 422 errors, and return generic `"An internal server error occurred."` on unhandled 500s. `JwksGoogleVerifier` (`src/kb/api/google_auth.py:76-81`) returns generic 401 `"Invalid Google credential."` on verification errors. Verified by `test_errors_request_ids_log_sanitation_cors_headers_and_body_limits` and Probe 3. |
| **E4.7** | Follow-up questions use rewrite step with conversation history; test covers elliptical follow-up | **PASS** | `query_hub` (`src/kb/api/routers/query.py:199-216`) loads `REWRITE_HISTORY_TURNS * 2` recent turns and calls `QueryRewriter.rewrite` (`src/kb/retrieval/rewrite.py:59-122`). Verified by `test_query_json_followup_rewrite_isolation_and_restricted_refusal` and Probe 6. |
| **E4.8** | UI renders clickable citations showing source snippet, and thumbs up/down feedback is stored | **PASS** | `MarkdownAnswer` (`web/src/features/chat/MarkdownAnswer.tsx:61-79`), `SourcePanel` (`web/src/features/chat/SourcePanel.tsx:53-83`), and `FeedbackActions` (`web/src/features/chat/FeedbackActions.tsx:21-43`) render clickable `[N]` citation chips, display source snippets, and persist feedback via `POST /v1/feedback`. Verified by Vitest (`15 passed`) and `test_conversations_pagination_isolation_cap_and_feedback`. |
| **E4.9** | Integration tests cover every endpoint including unauthorized and cross-hub attempts | **PASS** | All 16 integration tests across `test_api_foundation.py`, `test_api_documents.py`, `test_api_query_sse_conv_feedback.py`, and `test_api_auth_flows.py` pass, covering every registered route in OpenAPI (`test_authorization_matrix_all_routes`), 401/403/404 masking, and Google/guest workspace isolation. |
| **E4.10** | CORS allowlist, security headers, and request IDs are in place | **PASS** | `RequestContextAndSecurityMiddleware` (`src/kb/api/middleware.py:26-68`) sets `X-Request-ID`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `X-Frame-Options: DENY`, and `Cache-Control: no-store` on `/v1/*`; CORS middleware configured in `middleware.py`. Verified by `test_errors_request_ids_log_sanitation_cors_headers_and_body_limits`. |
| **E4.11** | Frontend lint, type check, tests, and build run in CI | **PASS** | `.github/workflows/web.yml:10-56` runs OpenAPI/TS schema drift check, `npm run lint`, `npm run typecheck`, `npm run check:tokens`, `npm run check:conversion`, `npm run test`, and `npm run build` (plus Playwright `e2e` job). |

## Invariants Checked

- **I1 (Access filter in SQL; token-only identity):** Verified `eligible_document_conditions` in `list_hub_documents` and `patch_document`. `POST /v1/auth/google` and `POST /v1/auth/guest` (`src/kb/api/routers/auth.py:66-74,104-112`) always issue `roles=["editor"]`, `tags=[]`, and a newly provisioned personal `org_id` + `"Personal"` hub; `GoogleSignInRequest` sets `extra="forbid"`.
- **I2 / I3 / I4 / I6 / I7 / I9:** `git grep -n -E "os\.environ|os\.getenv" -- src/` returned 0 matches; `JwksGoogleVerifier` (`src/kb/api/google_auth.py`) pins `algorithms=["RS256"]`, `audience`, `iss`, and `email_verified is True`; `QueryRewriter` uses `LLMClient` + `prompts/rewrite.v1.0.0.md` with `<history>` delimiters.
- **I10 (Typed and tested):** `ruff`, `mypy --strict`, 83 unit tests, 16 API integration tests, and 15 web Vitest tests all pass.

## Probes Executed

1. **All `/v1` protected routes with missing or expired JWT:** All 10 protected `/v1` endpoints returned `401` on missing and expired tokens.
2. **Identity/ACL fields in request body (`user_tags`, `org_id`):** Rejected with `422` (`extra="forbid"`) on query, document patch, and feedback.
3. **Unhandled exception leak check:** Returned `500` `internal_error` with generic message and `request_id`; zero traceback or file path leaked.
4. **Rate limiting 429 + `Retry-After`:** Exceeding `RATE_LIMIT_DEFAULT=3` returned `[200, 429, 429, 429, 429]` with `Retry-After: 60`.
5. **SSE mid-stream disconnect cleanup:** Verified by `test_sse_streaming_events_keepalive_cancellation_and_concurrency_cap` (`tests/integration/test_api_query_sse_conv_feedback.py:441`).
6. **Elliptical follow-up with and without history:** `QueryRewriter.rewrite("What about 2023?", [])` returned `used_history=False`; with prior turns returned `used_history=True`.
7. **Custom Probe 1 (`APP_ENV="production"`):** `/v1/dev/token` omitted from OpenAPI.
8. **Custom Probe 2 (`X-Forwarded-For` spoofing with `TRUSTED_PROXY_COUNT=0`):** Rotating `XFF` headers still hit `429`.
9. **Custom Probe 3 (Prompt injection in `<history>`):** Delimited in `<history>...</history>`, `[[chunk:...]]` stripped, `UNTRUSTED DATA BOUNDARY` in `prompts/rewrite.v1.0.0.md`.
10. **Custom Probe 4 (`/v1/auth/google` IP rate-limiting):** Calls to `/v1/auth/google` shared IP rate-limit enforcement and returned `429` once the IP bucket was exhausted.

## Findings

None (`0` blockers, `0` major, `0` minor).

## Unverified

- **Playwright browser E2E (`web/e2e/app.spec.ts`):** Not executed against a live running API + Vite server in this audit (`web` unit/component tests ran with Vitest + mocked `fetch`).
- **Live Google JWKS signature verification & external LLM/reranker providers:** Integration tests used `_FakeGoogleVerifier`, `FakeLLM`, `FakeEmbedder`, and `FakeReranker`.
