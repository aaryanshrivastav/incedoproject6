# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). This project has no tagged release yet.

## [Unreleased]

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
