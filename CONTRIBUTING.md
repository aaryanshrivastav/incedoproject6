# Contributing to KnowledgeHubris

Thanks for your interest in contributing. This document covers how to set up a development environment, what a change needs before it can be merged, and the rules the codebase relies on. Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) first if you are changing retrieval, generation or access control.

If you have found a security issue, do **not** open a public issue. Follow [SECURITY.md](SECURITY.md).

## Table of contents

- [Getting set up](#getting-set-up)
- [Making a change](#making-a-change)
- [Definition of done](#definition-of-done)
- [Tests](#tests)
- [Invariants you must not break](#invariants-you-must-not-break)
- [Working on specific areas](#working-on-specific-areas)
- [Commits and pull requests](#commits-and-pull-requests)

---

## Getting set up

Follow the [Quickstart in the README](README.md#quickstart). For a development environment you also need:

- `make`, or the equivalent commands in the Makefile.
- Node.js 22 (the version in `.nvmrc`) for the web UI.
- Tesseract OCR, if you change the OCR path. Tests that need it are marked `requires_tesseract`.

Windows users: the commands in this repository work in PowerShell. The Makefile needs GNU make, or you can run the commands it lists directly.

## Making a change

1. **Open an issue first** for anything larger than a small fix, so the approach can be agreed before code is written.
2. **Branch from `main`.** Keep each pull request to one logical change.
3. **Write the test with the change.** A change without tests will not be merged, and security changes need negative tests (see [Tests](#tests)).
4. **Update the docs in the same pull request** when you change an interface, a schema, a configuration variable or a command.
5. **Record design decisions** in [docs/DECISIONS.md](docs/DECISIONS.md) when a choice affects how the system behaves or is built, and explain why.

## Definition of done

A pull request is ready for review when all of these pass locally:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest -q -m "not integration and not live"
```

Also, when they apply:

- Touched database code: run `uv run pytest -q -m integration` (needs `docker compose up -d`).
- Touched the web UI: `npm --prefix web run lint`, `… typecheck` and `… test`.
- Changed an API route or schema: run `uv run python scripts/export_openapi.py`, then `npm --prefix web run gen:api`. CI fails if the generated files drift.
- Added or changed a configuration variable: add it to `.env.example`, add it to a group in `scripts/export_config_docs.py`, then run `uv run python scripts/export_config_docs.py` to regenerate [docs/CONFIGURATION.md](docs/CONFIGURATION.md). The unit test `tests/unit/test_config_docs.py` fails until the file is regenerated.
- Changed a command: update the README and `--help` text.

State in the pull request which commands you ran and what they printed. Do not report a check as passing unless you ran it.

## Tests

| Marker | Meaning | Needs |
|---|---|---|
| _(none)_ | Unit tests. Use fakes, not live services. | Nothing |
| `integration` | Real PostgreSQL and Redis. | `docker compose up -d` |
| `live` | Calls a running model service or daemon. | Ollama and the model |
| `requires_tesseract` | Needs the Tesseract binary. | Tesseract |
| `eval_fixture` | Evaluation pipeline on fixture data with fake providers. | Nothing |

- Fakes live in `src/kb/llm/fakes.py`. Prefer them to mocks.
- **Security behaviour needs negative tests** in `tests/adversarial/`: injection attempts, forged citations, access probes through the real API, and row-level security for client roles.
- End-to-end paths (upload to answer) live in `tests/e2e/`.
- **Tests never use `DATABASE_URL`.** They use `TEST_DATABASE_URL`, which must be a local host, and they refuse to start otherwise. Do not work around this guard; `tests/db_guard.py` explains why it exists.

## Invariants you must not break

These are enforced in review. Each is explained in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

1. **Access filters live in the SQL.** Hub, scope and ACL checks belong in `retrieval/filters.py`. Never fetch first and filter in Python. Identity and tags come from the JWT, never from a request body; request schemas use `extra="forbid"`.
2. **Every non-refusal answer cites chunks that were in the context.** Citations are resolved and validated on the server. Snippets come from stored chunk text, never from model output.
3. **Retrieved text and history are untrusted.** They are delimited (`<context>`, `<history>`), and closing tags are neutralised.
4. **Configuration comes only from `kb.config.Settings`.** Do not call `os.environ` or `os.getenv` in `src/`. Logs at INFO and above must not contain raw queries, document text or personal data.
5. **Vendor SDKs are imported only in `src/kb/llm/`.** Every model call goes through `LLMClient`.
6. **Prompts are files.** Put them in `prompts/<name>.vX.Y.Z.md` with a version header. No inline prompt strings.
7. **Ingestion is idempotent and versioned.** Re-ingesting unchanged content must not create chunks or versions.
8. **Every new `/v1` endpoint requires authentication** by default and must be added to the authorization-matrix tests.
9. **Errors use the standard envelope** and never expose stack traces, SQL or file paths.

## Working on specific areas

**Database schema.** Add a new Alembic migration under `migrations/versions/`. Never edit a migration that has been applied anywhere. A new table in the `public` schema needs row-level security; `tests/adversarial/test_rls_client_roles.py` checks every public table automatically.

**Prompts.** Create a new versioned file rather than editing a released one, so evaluation results stay comparable.

**Evaluation baselines.** `eval/baselines/` changes only in a deliberate commit of its own, with the report it was promoted from described in the message. Do not commit `eval/reports/`; it is generated output.

**Web UI.** Use design tokens, not hard-coded colours. Do not use `dangerouslySetInnerHTML` or render Markdown as raw HTML. `web/src/api/schema.d.ts` is generated; do not edit it by hand. Never show data the API does not return, and do not add a control the backend cannot support.

**Ingestion parsers.** Add tests with small fixture files that cover the failure modes (empty, corrupt, encoding, large), not just the happy path.

## Commits and pull requests

- Write each commit subject as an imperative summary, for example `Add cursor pagination to document listing`. Keep it under 72 characters.
- The body explains *why*, and lists the tests you ran.
- Use separate commits for refactors, behaviour changes and documentation.
- Do not force-push a branch that someone else is reviewing, and do not rewrite published history.

A pull request description should include:

- What changed and why.
- How it was tested, with the commands you ran.
- Any configuration, schema or API change, and whether docs or generated files were updated.
- Anything you chose not to do, and why.

Maintainers review for correctness, the invariants above, test coverage, and whether the change is as small as it can be.
