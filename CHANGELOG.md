# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). This project has no tagged release yet.

## [Unreleased]

### Added (Phase 7.4)

- A multi-stage container image (non-root, Tesseract, CPU-only torch), `.dockerignore` and a compose `app` profile with a one-shot `migrate` service (D-156).
- `SERVE_WEB` and `WEB_DIST_DIR`: the API serves the built web app with an SPA fallback, cache headers and a Content-Security-Policy (D-156).
- `kb models download` to prefetch the Hugging Face models (D-157).
- Workflows `security`, `docker` and `quickstart`; least-privilege permissions, concurrency and timeouts on every workflow; a dependency-audit allowlist that needs a reason and an expiry (D-158 to D-160).
- `scripts/verify_quickstart.sh` and the README quickstart blocks it runs; transcript in `docs/verification/` (D-160).
- `docs/SECURITY.md`, `docs/LIMITATIONS.md`, `docs/RUNBOOK.md`, and `docs/EVAL_REPORT.md` (generated) (D-162).

### Changed (Phase 7.4)

- `docs/ARCHITECTURE.md` brought in line with the code: migrations 001 to 008, the `corpus_epochs`, `online_eval_scores` and `size_bytes` schema items, `/metrics`, web serving, caches, models and deployment sections, and the stale known-limitations list.
- The README status table and quickstart; compose service names `kb-postgres` and `kb-redis` are unchanged.

### Fixed (Phase 7.4)

- A fresh copy of `.env.example` failed to load because `RETRIEVAL_HNSW_EF_SEARCH=` was blank; blank optional numbers now mean unset.

### Security (Phase 7.4)

- High-severity `react-router` advisory GHSA-x8j4-g9rr-8j87 is allowlisted until 2027-03-07 pending a major-version migration.

### Security

- Row-level security is enabled on every application table, and the `anon` and `authenticated` roles have no privileges on them (migration `004`).
- The test suite refuses to run against any database other than a local one, so tests cannot truncate a shared database.

### Added

- `docs/CONFIGURATION.md`: reference for every environment variable, generated from the settings class.
- `CONTRIBUTING.md`, `SECURITY.md` and this changelog.
- Ollama settings for context size, keep-alive, request timeout and maximum output tokens.
- `EMBEDDING_QUERY_PREFIX`, applied to search queries only.
- `LOG_LEVEL` is now applied at startup, for both the API and the CLI.

### Changed

- The web UI is documented as React; the Streamlit references are removed.
- `kb docs list --hub <name>` no longer creates a hub that does not exist; it reports an error and exits with status 1.
- Directory ingestion no longer collects `.txt` files, which have no parser.
- Unused settings are removed: `LLM_API_KEY`, `JUDGE_API_KEY`, `JWT_ALGORITHM` and the `LANGFUSE_*` variables. `.env.example` is updated to match.
- Database timestamp columns are timezone-aware in the ORM, matching the migrations.
- The unit test for `/health` no longer loads the embedding model.

### Fixed

- Parsing runs off the event loop, so a large upload no longer stalls other requests.
- A UTF-8 byte-order mark no longer ends up in the first CSV column header.
- CSV cells containing newlines are read as one cell.
- Files that are not valid UTF-8 fall back to cp1252 and then latin-1, so they decode without errors.

### Removed

- The empty `ui/` directory.
