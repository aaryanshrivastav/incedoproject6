# Security policy

## Supported versions

KnowledgeHubris has not had a tagged release yet. Security fixes are applied to the `main` branch only. Once releases exist, this table will list which versions receive fixes.

| Version | Supported |
|---|---|
| `main` (pre-release) | Yes |

## Reporting a vulnerability

**Please do not open a public issue, pull request or discussion for a security problem.**

Report it privately through GitHub's private vulnerability reporting:

1. Go to the repository's **Security** tab.
2. Choose **Report a vulnerability**.
3. Describe the problem and include the steps below.

If that option is not available, contact the repository owner through the contact details on their GitHub profile and ask for a private channel. Do not send exploit details by any other public route.

A useful report includes:

- The affected component and commit or branch.
- A description of the impact (for example, cross-hub data access, injection, credential exposure, denial of service).
- Steps to reproduce, ideally as a failing test in `tests/adversarial/` or a minimal request sequence.
- Whether the issue needs a particular configuration (for example `GUEST_AUTH_ENABLED=true` or `APP_ENV=local`).

This is a small project. Reports are reviewed on a best-effort basis, and no response time is guaranteed. Reporters will be credited in the fix's release notes unless they prefer to stay anonymous.

### In scope

- Code in this repository: the API, the retrieval and access-control logic, the ingestion pipeline, the CLI and the web UI.
- Configuration defaults that this repository ships.

### Out of scope

- Vulnerabilities in third-party services (Supabase, Redis, Ollama, Google Identity Services) or in their default configuration. Report those to their maintainers.
- Findings that require administrator access to the database or the host.
- Denial of service through sheer request volume against a deployment you control.

## Security model

These controls are implemented and covered by tests:

- **Access control in SQL.** Retrieval applies organization, hub, scope and ACL-tag conditions in the query itself (`src/kb/retrieval/filters.py`). Results are never fetched and then filtered in application code.
- **Identity from tokens only.** Organization, user, roles, hubs and tags come from verified JWTs (HS256, with issuer, audience and expiry checks). Request bodies cannot set them, and request schemas reject unknown fields.
- **Uniform not-found responses.** Hubs that are missing, in another organization or not accessible all return the same `404`, so callers cannot probe for hub existence.
- **Citation validation.** Model-produced citation IDs are validated against the chunks actually in the context. Invented IDs are removed. Snippets are taken from stored text, never from model output.
- **Prompt-injection hygiene.** Retrieved text and conversation history are placed in delimited blocks, and closing delimiter tags are neutralised. This reduces, but does not eliminate, the risk of prompt injection.
- **Row-level security.** Row-level security is enabled on every application table in the `public` schema, and the `anon` and `authenticated` roles hold no privileges on them. The application connects as the table owner.
- **Upload hardening.** Filenames are sanitised, extensions are allow-listed, body size is capped while streaming, and temporary files are removed.
- **Rate limits.** Per-user and per-IP limits use a Redis fixed window. They fail closed (`RATE_LIMIT_ON_ERROR=deny`) by default.
- **Errors.** Responses use one envelope and never include stack traces, SQL or file paths.
- **Secrets.** No secrets are in the repository. Configuration is read only through `kb.config.Settings`. Logs at INFO and above do not contain raw queries or document text.

## Known limitations

These are real gaps. Do not rely on the software for them until they are addressed.

- **No PII redaction.** Questions, answers and feedback comments are stored unredacted until Phase 5.
- **Guest sessions are on by default** (`GUEST_AUTH_ENABLED=true`). Each guest session receives its own organization and an editor role. Anyone who can reach the API can create guest sessions, and each one consumes storage and, on upload, CPU for OCR. Disable guests outside local development.
- **Development tokens.** `POST /v1/dev/token` mints tokens for any user and role. It is available only when `APP_ENV` is `local` or `test`. Never run a deployment with either value and a public address.
- **Symmetric JWT signing.** Tokens are signed with a shared HS256 secret. Anyone with `JWT_SECRET` can mint tokens. Rotating the secret invalidates all sessions, and there is no key-rotation mechanism.
- **Synchronous uploads.** Parsing and OCR run inside the upload request, bounded by `INGEST_TIMEOUT_SECONDS`. A burst of large uploads can exhaust CPU. Asynchronous ingestion is planned for Phase 7. The parse runs in a worker thread, so it does not block other requests, but it still uses CPU.
- **Prompt injection is mitigated, not solved.** A model can still be steered by content it is asked to summarise. Output guardrails are planned for Phase 5.
- **Shared-organization configuration.** When `SHARED_ORG_ID` is set, all Google sign-ins join one organization. Check the ACL tags on documents before enabling it.

## Hardening checklist for a deployment

- [ ] `APP_ENV` is `production` (or anything other than `local` or `test`), so development tokens are unavailable.
- [ ] `JWT_SECRET` is a random value of at least 64 bytes, from a secret store, not from `.env` committed anywhere.
- [ ] `GUEST_AUTH_ENABLED=false`, unless guest access is deliberately wanted.
- [ ] `CORS_ALLOW_ORIGINS` lists only the origins that serve your web UI.
- [ ] `TRUSTED_PROXY_COUNT` matches the number of reverse proxies in front of the API, so rate limits see the real client address.
- [ ] `RATE_LIMIT_ON_ERROR=deny` (the default).
- [ ] Redis and PostgreSQL are not reachable from the public internet.
- [ ] Row-level security is verified on the database (`tests/adversarial/test_rls_client_roles.py` against a copy of the schema).
- [ ] Database backups and access logs are configured by the operator.
