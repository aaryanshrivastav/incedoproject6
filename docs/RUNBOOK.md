# Runbook

Operating KnowledgeHubris: what to do when an alert fires, and the routine tasks. Commands assume the
repository root and `uv run`; in the container use `docker compose --profile app exec app kb ...` (the
same `kb` commands). Anything marked **UNVERIFIED** has not been exercised in this repository's tests or
on a real deployment.

Contents: [Alerts](#alerts) · [Start, stop, health](#start-stop-health) · [Migrations](#migrations) ·
[Backup and restore](#backup-and-restore) · [Rotating secrets](#rotating-secrets) ·
[Guest data](#guest-data) · [Caches](#caches) · [Models](#models) · [Changing the embedding model](#changing-the-embedding-model) ·
[Changing a prompt](#changing-a-prompt)

## Alerts

Every alert in `ops/prometheus/rules.yml` has a `runbook` annotation pointing at one of the sections
below; a test (`tests/unit/test_runbook_anchors.py`) fails if an annotation points at a heading that
does not exist or an alert is missing from this list. Thresholds are starting points: tune them from a
week of real traffic and record the change in `docs/DECISIONS.md`.

| Alert | What it means | Section |
|---|---|---|
| KbHighLatencyP95 | p95 query latency is high | [RUNBOOK-observability.md](RUNBOOK-observability.md#kbhighlatencyp95) |
| KbHighErrorRatio | too many 5xx responses | [RUNBOOK-observability.md](RUNBOOK-observability.md#kbhigherrorratio) |
| KbCostAnomaly | model spend per hour is unusual | [RUNBOOK-observability.md](RUNBOOK-observability.md#kbcostanomaly) |
| KbUnpricedModelCalls | calls to a model with no price | [RUNBOOK-observability.md](RUNBOOK-observability.md#kbunpricedmodelcalls) |
| KbRefusalSpike | refusals jumped | [RUNBOOK-observability.md](RUNBOOK-observability.md#kbrefusalspike) |
| KbGuardErrors | a guard stage raises | [RUNBOOK-observability.md](RUNBOOK-observability.md#kbguarderrors) |
| KbTraceExportFailing | traces are not reaching Langfuse | [RUNBOOK-observability.md](RUNBOOK-observability.md#kbtraceexportfailing) |
| KbOnlineFaithfulnessDrop | sampled answers score lower | [RUNBOOK-observability.md](RUNBOOK-observability.md#kbonlinefaithfulnessdrop) |
| KbOnlineJudgeFailureRate | the online judge fails | [RUNBOOK-observability.md](RUNBOOK-observability.md#kbonlinejudgefailurerate) |
| KbOnlineEvalQueueDrops | sampled answers are dropped | [RUNBOOK-observability.md](RUNBOOK-observability.md#kbonlineevalqueuedrops) |
| KbCircuitBreakerOpen | the model breaker is open | [RESILIENCE.md](RESILIENCE.md#kbcircuitbreakeropen) |
| KbHighFallbackRate | the fallback model serves much traffic | [RESILIENCE.md](RESILIENCE.md#kbhighfallbackrate) |
| KbQueueRejections | requests are shed with 503 | [RESILIENCE.md](RESILIENCE.md#kbqueuerejections) |
| KbDegradedComponent | a component runs degraded | [RESILIENCE.md](RESILIENCE.md#kbdegradedcomponent) |

## Start, stop, health

- **Run:** `uv run kb serve` (or the container's default command). `GET /health` is liveness;
  `GET /health/ready` is 200 only when Postgres, Redis and the models are up, and is 503 `warming_up`
  while the models load (Presidio alone takes about 26 s; `WARMUP_TIMEOUT_SECONDS`).
- **Stop / roll:** send SIGTERM (`docker stop` does). The server turns not ready at once, finishes
  in-flight requests and streams within `SHUTDOWN_GRACE_SECONDS`, cancels the rest, then closes pools
  (D-150). Set the container stop timeout above the grace period, and roll instances one at a time so
  the others stay ready.
- **Ports:** the container listens on 8000 and serves the API and the web app (`SERVE_WEB=true`).

## Migrations

Migrations are Alembic scripts in `migrations/versions/` (001 to 008). They run against whatever
`DATABASE_URL` points at.

- **Run:** `uv run alembic upgrade head`, or `docker compose --profile app run --rm migrate`
  (the compose `migrate` service uses `KB_DATABASE_URL`, the compose Postgres by default; if you point
  it at a shared database it runs there). Take a backup first on anything you care about.
- **Roll back one step:** `uv run alembic downgrade -1`. Check the downgrade first: for example 008
  drops `corpus_epochs` and `documents.size_bytes`, so rolling back loses that data, and rolling back
  past 004 removes row-level security. Redeploy the matching application version before or with the
  rollback, because older code does not know the newer tables.
- **Order:** upgrade the database, then start the new application version; the old version keeps
  working against the new schema only for additive migrations (check each script).
- **Never** run migrations or tests against the production database from a laptop by accident: the
  test suite refuses a non-local `TEST_DATABASE_URL` (D-049), but `alembic` uses `DATABASE_URL` as given.
- Migrations 004 (row-level security) and 005 (users table, page counts, default-privilege revoke) must
  be applied to every database you run against; check `pg_tables.rowsecurity` afterwards.

## Backup and restore

Postgres is the only state that matters. Redis holds caches and rate-limit counters (safe to lose; the
embedding and answer caches rebuild). The application does not keep the original uploaded files: an
upload is parsed in a per-request temporary directory that is deleted afterwards, so the database
(chunks, text, embeddings, conversations) is the only copy and the originals must come from your own
file store.

- **Managed (Supabase):** use the provider's scheduled backups or point-in-time recovery (plan
  dependent: **UNVERIFIED** for this project's plan).
- **Self-hosted:** `pg_dump --format=custom --file kb.dump "<DATABASE_URL without the +psycopg suffix>"`.
- **Restore:** create an empty database with the `vector` extension available (pgvector 0.8 or newer),
  then `pg_restore --clean --if-exists --no-owner --dbname "<url>" kb.dump`, then
  `uv run alembic current` (it must equal `head` for the version you deploy) and `kb cache flush`.
- Restore into a scratch database and run `GET /health/ready` plus one question before you need it.
  The commands above are standard PostgreSQL and were **not** exercised in this repository.

## Rotating secrets

- **`JWT_SECRET`** (HS256, one shared secret, no key id): changing it invalidates every issued token,
  so all users, guests and service tokens must sign in again. Pick a quiet time, set the new value on
  every instance, restart them together (a mixed fleet rejects each other's tokens), then
  `kb cache flush` (outside local/test the answer-cache key is `CACHE_HMAC_KEY`, but in local/test it is
  derived from `JWT_SECRET`). Re-issue service tokens with `kb auth issue-token`.
- **`CACHE_HMAC_KEY`** (signs cached answers): set a new value and restart. Entries signed with the old
  key fail verification, are counted as `invalid` misses and deleted when read, so nothing stale is
  served; `kb cache flush` clears them at once.
- **`METRICS_TOKEN`:** change it in the app and in the Prometheus scrape config together
  (`ops/prometheus/metrics_token` is a git-ignored local file).
- **Other secrets** (`DATABASE_URL`, Langfuse keys, provider keys): change at the provider, update the
  environment and restart. Never commit them; `.env` is git-ignored and excluded from the image.

## Guest data

Guests get a private organization (`GUEST_AUTH_ENABLED`). Nothing deletes them automatically.

- Preview: `uv run kb guest prune --older-than 7d` (dry run, counts only).
- Delete: `uv run kb guest prune --older-than 7d --apply`. The default org and `SHARED_ORG_ID` are
  never touched, and each org's cache epoch is bumped so cached answers die with the data.
- `kb auth purge-guests [--dry-run] [--yes]` does the same by the `users` table; run
  `kb auth backfill-guests --dry-run` once after migration 005, before the first purge.
- Run it from a scheduler of your choice (cron, a CI schedule); the application has none.

## Caches

- Flush everything: `uv run kb cache flush`. One org: `kb cache flush --org <uuid>`.
- You rarely need to: answer-cache keys include the org's corpus epoch, which every ingest, delete,
  metadata or membership change bumps. Flush after a restore, after changing a model or a prompt you
  did not promote through the registry, and after rotating `JWT_SECRET`.
- The caches fail open: if Redis is down, requests are served without them (and rate limiting fails
  closed by default, see `docs/RESILIENCE.md`).

## A document nobody can see any more

An admin can `PATCH` a document's `acl_tags` to a tag that the admin's own token does not carry.
The document then fails the access filter for that admin too, so any further `GET`, `PATCH` or
`DELETE` on it answers `404`, the same as a missing document (I1: the filter is in the SQL and
nobody is exempt). Nothing is lost; the document is only unreachable until a token with the tag
exists.

1. Issue an operator token that carries the new tag and the admin role:
   `uv run kb auth issue-token --user ops --role admin --tag <new-tag> --hub <hub>`.
2. `PATCH` the document with that token to the tag set you meant (the document id is in the
   earlier response, in the ingest report or in the `documents` table).
3. The corpus epoch is bumped by the `PATCH`, so cached answers made under the old tags are not
   served; no cache flush is needed.

## Models

- **Ollama** (generation): `ollama pull llama3.2:3b`. It runs outside the container; set
  `OLLAMA_BASE_URL` (default in compose: `http://host.docker.internal:11434`, and start Ollama with
  `OLLAMA_HOST=0.0.0.0` so the container can reach it).
- **Hugging Face models** (embedder, NLI grounding): they download on first use into `HF_HOME`
  (`/models` in the image). Prefetch with `uv run kb models download` (`--dry-run` lists them), or build
  the image with `--build-arg BAKE_MODELS=true`, or mount a volume at `/models`. An air-gapped host
  needs them prefetched elsewhere and copied into `HF_HOME`.
- **spaCy model** `en_core_web_sm` (PII redaction): installed in the image; elsewhere
  `uv run python -m spacy download en_core_web_sm`.

## Changing the embedding model

A different embedder means different vectors. **Every active chunk must be re-embedded**: similarity
between vectors from two models is meaningless, so a mixed index returns wrong results without
raising an error. Each chunk records `metadata.embedding_model`, which shows what is in the index.

- **Same dimension:** set `EMBEDDING_MODEL`. There is **no re-embed command**: ingestion skips
  documents whose content is unchanged (I5). Today the way is to re-ingest the source files into a new
  hub or database, or clear the corpus and re-upload: `uv run kb docs delete-all` reports what it
  would soft-delete per org, `--apply` does it (D-057, D-178; rows are kept, so it can be undone),
  then `kb cache flush`. Vectors cached by content hash are reused only for the same model.
  **UNVERIFIED** at scale; plan to do it against a copy first.
- **Different dimension:** `chunks.embedding` is `VECTOR(EMBEDDING_DIM)` with an HNSW index. Changing
  the dimension needs a new Alembic migration that alters the column and rebuilds the index (the
  initial migration says so), plus the re-ingest above. Update `EMBEDDING_DIM` everywhere.
- Also review `EMBEDDING_QUERY_PREFIX` (applied to queries only), and re-run the golden evaluation;
  the committed baseline belongs to the old model (`kb eval run`, then `kb eval gate --report <folder>`).

## Changing a prompt

Prompts are immutable files (D-134). Full steps are in `docs/PROMPTS.md`; in short:
`uv run kb prompts new answer --from <version> --bump patch`, edit only the new file,
`kb prompts validate`, `kb prompts compare <name> --a <active> --b <candidate>` (writes a report folder), then
`kb prompts promote <name> <version> --report <report folder>` and, if it regresses,
`kb prompts rollback <name>`. Commit `prompts/registry.lock` with the new file. `kb cache flush` is not needed
(the prompt hash is part of every answer-cache key).

## Railway (free plan)

The always-on demo (D-178). Railway's free plan gives a service 0.5 GB of memory, which the local
models do not fit in, so this deployment uses hosted models:

- **Build argument** `LOCAL_MODELS=false` (set it as a service variable; Railway passes variables
  to the Dockerfile's `ARG`s). The image then has no PyTorch, transformers or sentence-transformers,
  and refuses a local-model setting at start-up.
- **Variables:** `APP_ENV=production`, `EMBEDDING_PROVIDER=gemini`,
  `EMBEDDING_MODEL=gemini-embedding-001`, `EMBEDDING_DIM=768`, `EMBEDDING_QUERY_PREFIX=` (empty),
  `RERANKER_PROVIDER=bm25`, `GROUNDING_CHECK=llm`, `GUARD_LLM_PROVIDER=openrouter` and
  `GUARD_LLM_MODEL` (a `:free` model id), `LLM_BACKEND=openrouter`, `OPENROUTER_LLM_MODEL`,
  `OPENROUTER_MIN_OUTPUT_TOKENS=1024` (the free models reason before replying; without a floor the
  short grounding call comes back empty and every answer is withheld as ungrounded),
  `DATABASE_URL`, `REDIS_URL` (with its `rediss://` scheme), `CORS_ALLOW_ORIGINS` (the Railway
  domain), `TRUSTED_PROXY_COUNT=1`, `GUEST_CAN_UPLOAD=true` and `ONLINE_EVAL_SAMPLE_RATE=0`.
- **Secrets:** `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `JWT_SECRET` and `CACHE_HMAC_KEY` (each at
  least 32 random characters).
- **Data:** on Gemini's free tier Google may use the text sent to it (documents and questions) to
  improve its products. Upload demo documents only.
- **Limits:** each question makes several OpenRouter calls (answer, guard, grounding), counted by
  `OPENROUTER_DAILY_CALL_CAP`. A free service sleeps after 5 to 10 minutes without outbound
  traffic and wakes on the next request (the first one is slow), and the $5 monthly credit bounds
  how long it runs; past it the service stops until the next billing cycle.
- **Switching an existing database to Gemini:** the old vectors cannot be searched with Gemini
  queries. Before the first deploy with Gemini, run `railway run uv run kb docs delete-all`
  (dry run), check the counts, then add `--apply`, and `railway run uv run kb cache flush`.
- **Refusal threshold:** `REFUSAL_MIN_VECTOR_SIMILARITY=0.55` (D-178). With Gemini, clearly
  off-topic questions score about 0.48 to 0.52 and short questions about an upload 0.57 and up;
  0.64, tuned on the golden set alone, refused a real "what skills" question about a resume.
  Near-topic questions the documents cannot answer are left to the model and the grounding check.
- **Grounding time limit:** `GUARD_LLM_TIMEOUT_SECONDS=40` (default 8). The free reasoning model
  can take longer than 8 s to check a multi-sentence answer; on a timeout the answer is withheld.
- **Memory check:** Metrics in the Railway dashboard. Measured locally under a 512 MB limit
  (fake models, OCR included): about 200 MB when ready, 253 MB peak.

## The demo on a GitHub runner

For a review, not a production deployment (D-176, D-177). Add, under Settings > Secrets and variables > Actions: the secrets `OPENROUTER_API_KEY`, `NGROK_AUTHTOKEN` and `NGROK_DOMAIN` (your free static ngrok domain, without `https://`), and the variable `OPENROUTER_LLM_MODEL` (a `:free` model id).

Two ways to start it:

- **By hand:** **Actions > Demo (on this runner) > Run workflow**, with the minutes to stay up (at most 150; the job itself is capped at 180).
- **Every hour:** set the repository variable `DEMO_SCHEDULE_UNTIL` to the last UTC day the demo should run (`YYYY-MM-DD`). From then on a run starts at about minute 7 of each hour and serves for 50 minutes. Delete the variable, or let the date pass, to stop it; scheduled runs then end in seconds without starting the app. GitHub may start a scheduled run some minutes late and turns schedules off in a public repository after 60 days without activity.

The app is ready a few minutes after a run starts (about 3 with warm caches, up to 15 without). Between hourly runs the address shows ngrok's "endpoint offline" page for those few minutes. Open `https://<NGROK_DOMAIN>` and choose guest sign-in; the sample documents appear a few seconds later, and uploads are allowed. When a run ends, its database and every upload are deleted, so nothing carries over to the next run.

The model-call cap (`OPENROUTER_DAILY_CALL_CAP`, D-175) is counted in the run's own Redis, so it limits each run, not the day. Across runs the bound is OpenRouter's own daily limit on the key's account; past it, OpenRouter answers 429, the app retries, and the question fails with 502 "The model service failed to answer." until the provider's day resets (D-177).

If the tunnel does not open, the step prints ngrok's log: `ERR_NGROK_105` means the `NGROK_AUTHTOKEN` value is not an authtoken (copy it from the dashboard's Authtoken page, not an API key).
