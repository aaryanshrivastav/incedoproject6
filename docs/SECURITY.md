# Security model

Technical description of how KnowledgeHubris protects data and what it does not protect. Do not report a vulnerability in a public issue. Known gaps are tracked in [`LIMITATIONS.md`](LIMITATIONS.md). Invariants I1 to I10 are defined in `AGENTS.md`.

## Trust boundaries

| Boundary | Trusted side | Untrusted side | Control |
|---|---|---|---|
| Browser or API client to gateway | The gateway | Everything in the request: body, headers, path | JWT on every `/v1` route; request schemas use `extra="forbid"`; uniform error envelope with no stack traces, SQL or paths |
| Gateway to database | The service | Identity claims | Identity, org, hub membership and tags are taken from the JWT, never from the body (I1) |
| Retrieved chunks and history to the model | The prompt's instruction text | Chunk text, conversation history | Delimited (`<context>`, `<history>`), closing tags sanitized, context guard drops or flags injected chunks (I3) |
| Model to user | The server | Model output | Citations validated against the context set (I2), output guard (PII, prompt leak, links, topic), grounding check |
| Operator to process | The process | Environment | Config only through `kb.config.Settings` (I4); `.env` is never committed or baked into the image |

## Access control (I1)

The access filter (organization, hub membership or global scope, ACL tags, active status) is part of the SQL statement built in `retrieval/filters.py`; results are never post-filtered. An inaccessible, missing or cross-organization hub returns the same `404`. Enforcement points: hybrid retrieval (vector and full text), parent expansion, document listing, document delete and citation resolution. Negative tests live in `tests/adversarial/` (access probes through the real API, RLS client roles). Migration 004 enables row-level security on every application table and revokes privileges from the `anon` and `authenticated` roles; it must be applied to any shared database (see `LIMITATIONS.md`).

## Guard layers

1. **Input guard** (`guardrails/input_guard.py`): heuristic injection rules, topic rules, PII redaction (Presidio, spaCy `en_core_web_sm`). Only the redacted text is stored, logged or sent on (D-089).
2. **Rewrite screening:** the rewritten query is untrusted and screened before use.
3. **Context guard:** scores retrieved chunks for injected instructions; drops or flags them.
4. **Output guard:** PII, prompt-leak overlap, link stripping, topic rules, dictated-output check.
5. **Grounding check:** every sentence must be supported by the cited context (NLI or LLM judge).
6. **Fail closed:** a guard error or timeout blocks the request; outside `local` and `test` the app refuses to start with the guard off or a fail mode other than `closed`.

Client responses are generic (`policy_blocked`, `out_of_scope`, `ungrounded`); they never reveal the rule, category or score. Gaps: the injection rules match mainly their own example wordings, there is no held-out red-team set yet, and person names are not redacted (see `LIMITATIONS.md`). Evidence is in `docs/EVAL_REPORT.md`.

## Authentication and sessions

* HS256 JWTs with claims `sub, org_id, tags, hubs, roles` (roles `reader < editor < admin`). The signing key is `JWT_SECRET`; production must set a long random value. Rotation: `docs/RUNBOOK.md`.
* **Google sign-in** (`/v1/auth/google`): the server verifies the Google ID token. The sign-in page loads Google's script, so the web CSP allows Google origins only when `GOOGLE_CLIENT_ID` is set.
* **Guest sign-in** (`/v1/auth/guest`, `GUEST_AUTH_ENABLED`): creates a private workspace and a short-lived session. Risks: anonymous users can spend model capacity and store data. Controls: per-IP sign-in and query limits (`RATE_LIMIT_GUEST_SIGNIN`, `RATE_LIMIT_GUEST_QUERY`), hourly signup cap (`GUEST_SIGNUPS_PER_HOUR`), a global in-flight answer cap (`MAX_INFLIGHT_ANSWERS`), quotas (`QUOTA_*`: documents, upload bytes, conversations and messages per organization, queries per user per day), retention (`GUEST_RETENTION_HOURS`) and manual purge. Set `GUEST_AUTH_ENABLED=false` for deployments that must not allow anonymous use.
* `/v1/dev/token` exists only when `APP_ENV` is `local` or `test`.
* Rate limiting is a Redis fixed window, fail-closed by default (`RATE_LIMIT_ON_ERROR=deny`).

## Web serving and CSP

With `SERVE_WEB=true` the API serves the built UI. Static responses carry:

`default-src 'self'; script-src 'self'; connect-src 'self'; style-src 'self'; frame-src 'none'; img-src 'self' data:; font-src 'self' data:; object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'`

When `GOOGLE_CLIENT_ID` is set, these Google origins are added, as Google's Identity Services documentation lists for its client library:
`script-src https://accounts.google.com/gsi/client`, `connect-src https://accounts.google.com/gsi/`, `frame-src https://accounts.google.com/gsi/` (replacing `'none'`), `style-src https://accounts.google.com/gsi/style`; and the `Referrer-Policy` becomes `strict-origin-when-cross-origin` (Google's page recommends that referrer policy for the sign-in flow).

Source: <https://developers.google.com/identity/gsi/web/guides/client-library>, fetched 2026-12-07. The page shows no last-updated date; re-read it when upgrading the sign-in code. The exact policy string is asserted by `tests/unit/test_webapp.py`. Path traversal (`..`, encoded variants, backslashes, NUL, symlinks) is rejected and the SPA fallback applies only to `GET` and `HEAD` outside `/v1`, `/health`, `/metrics`, `/docs` and `/openapi.json`.

## Secrets

No secret lives in code, tests, fixtures or logs. `.env` is git-ignored and excluded from the image (`.dockerignore`); `docker-compose.yml` takes secrets from the caller's environment. Note that Compose reads a local `.env` for variable interpolation, so values from it can reach the container (for example `GOOGLE_CLIENT_ID`). CI generates a throwaway `JWT_SECRET` per run. The OpenRouter key (`OPENROUTER_API_KEY`, D-169) is a secret like `JWT_SECRET`: it travels only in the `Authorization` header of calls to OpenRouter, and the adapter keeps it out of logs, error messages, traces and `repr` (tested). A key that was ever pasted into a chat, ticket or commit must be rotated.

## Dependencies and supply chain

`security.yml` runs `pip-audit` on the locked Python dependencies and `npm audit --omit=dev --audit-level=high` weekly, on pull requests and on demand. Accepted findings live in `.security/allowlist.yml`; every entry needs a reason and an expiry date and an expired entry fails the job (`scripts/check_audit_allowlist.py`). The current allowlist holds one entry (`react-router`). Workflows use least-privilege `permissions`; no job holds more than `contents: read`, and no workflow pushes an image. Third-party actions in use: `actions/checkout`, `actions/setup-node`, `actions/upload-artifact`, `actions/download-artifact`, `astral-sh/setup-uv`, and the `docker/*` build actions in `docker.yml`. The base images are pinned by tag (Python by digest).

## Data and retention

Stored: documents and chunks, embeddings, conversations (redacted user text), feedback, a `users` table (id, org, guest flag, sign-in times). Not stored or logged at INFO or above: raw queries, document text, PII, tokens. Traces carry IDs, counts, scores and timings only (D-131). Documents are soft-deleted only (D-057). Guest data is removed by `kb auth purge-guests` or `kb guest prune`. Caches (embedding and answer) are keyed per organization and flushed with `kb cache flush`.
