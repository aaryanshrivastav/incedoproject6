# Known limitations

Compiled from the phase audits (`docs/audits/`), `docs/DECISIONS.md` and the project notes. Each row says what the limitation is, who it affects, what reduces the harm today, and who owns the follow-up. "Owner" means the project owner; nothing here has an assigned delivery date unless a decision says so. Audit finding IDs are as written in the audit files.

## Security and guardrails

| Limitation | Impact | Mitigation today | Owner |
|---|---|---|---|
| **Injection rules match mainly their own example wordings** (P5-F9, accepted). New override phrasings often score 0 in the rule layer. | A novel prompt-injection phrasing can pass the input guard. | Structural checks (delimiters, dictated-output, link stripping), the context guard, output guard and grounding check still apply; phrase rules are forbidden by D-124. The 110 development red-team cases pass. | Owner |
| **Held-out red-team set is built but not yet committed** (P5-F3; D-163, D-164). Split A was scored before the freeze, so those scores are provisional; split B is unscored. | Until committed, CI's gating validate job fails and the frozen-set claim cannot be checked from history. | `kb redteam heldout validate` passes locally; commit the set as one commit before any more scoring. | Owner |
| **Live held-out benign false-block rate is 0.15** against the 5% ceiling (D-164; accepted by the owner in D-172; the attack stop rate was 1.0). The guard rules are unchanged. | About 1 in 7 benign questions in split A is refused by the live guard stack. | Reported as FAIL in the scoring log (`benign_status`). Tuning needs a red-team case and a sweep (`.claude/rules/07-guardrails.md`). | Owner |
| **Unsigned prompt-promotion reports** (D-137). A consistent forged comparison report is accepted. | Someone with shell access to the repo can promote a prompt without a real comparison. | Checks refuse hand-written, empty and wrong-golden reports; `kb prompts validate` flags hand edits. | Owner: signed reports if the threat model needs it. |
| **Stored assistant answers are not backfilled for PII** (D-090). New answers pass the output guard; older stored answers keep whatever they contained. | Old conversations may hold unredacted personal data. | User text is redacted before storage; `kb guard backfill-redact` handles user rows. | Owner |
| **Person names and region identifiers beyond the configured recognizers are not redacted** (D-090, D-116). | Names in questions reach the models and the database. | Recognizer list is configurable (`PII_ENTITIES_INPUT`). | Owner |
| **Guests get a private hub** and a Google-less sign-in; quotas (D-153) are shared through Redis and the database, but the guest limits are per IP and each guest session is a new user, so the per-user answer cap (D-165) does not bound a guest who opens several sessions. `TRUSTED_PROXY_COUNT` is 0 by default. | Behind a reverse proxy the per-IP limit sees only the proxy until the setting is raised. | Set `TRUSTED_PROXY_COUNT`; guest purge is manual (`kb auth purge-guests`, `kb guest prune`). | Owner |
| **Migrations 004 (row-level security) and 005 are not applied to the hosted Supabase database** (pre-test audit A3). | The hosted database lacks RLS and the default-privilege revoke until applied. | Tested against the local database; apply with `alembic upgrade head` against the production URL, then verify `pg_tables.rowsecurity`. | Owner |
| **Dependency finding: `react-router`** high severity (GHSA-x8j4-g9rr-8j87), allowlisted in `.security/allowlist.yml` until 2027-03-07. | The web app depends on an affected range; exposure depends on the router mode the app uses. | Allowlist entry has a reason and an expiry; the security workflow fails after expiry. | Owner: migrate to the fixed major version. |

## Retrieval and quality

| Limitation | Impact | Mitigation today | Owner |
|---|---|---|---|
| **The default BM25 reranker discards semantic ranking** (H6; D-053). The cross-encoder ranked better but caused false refusals and was not adopted. | Lower ranking quality than a tuned cross-encoder on paraphrased questions. | Hybrid retrieval already puts evidence in the top 5 on the golden set (see `docs/EVAL_REPORT.md`). | Owner |
| **The eval baseline predates later changes** (P5-F6, owner-deferred). Chunk text changed again in D-076; the baseline config hash does not match the current configuration. | Gate results compare against numbers measured on older code. | `docs/EVAL_REPORT.md` states the mismatch; re-run `kb eval setup`, `kb eval run`, `kb eval gate`, `kb eval baseline set`. | Owner (needs the local models, hours of CPU) |
| **Baseline is for local models only** (D-029). Thresholds in `eval/thresholds.json` are provisional. | A hosted model needs its own baseline. | None beyond the note. | Owner |
| **Answers take 30 to 110 s on CPU** with the local 3B model. | Poor interactive latency without a GPU or hosted model. | Streaming, answer cache (7.3), concurrency gates. | Owner |

## Data and operations

| Limitation | Impact | Mitigation today | Owner |
|---|---|---|---|
| **Documents are soft-deleted only** (D-057). Superseded rows and chunks stay in the database. | Storage grows; deleted content remains recoverable by an administrator. | Excluded from retrieval by the access filter. | Owner |
| **Upload is synchronous** with size and time caps. | A large file occupies a request for its duration. | `PDF_MAX_PAGES`, `OCR_MAX_PAGES`, caps; a long PDF is indexed to the cap and flagged partial. Async queue was deferred. | Owner |
| **Circuit-breaker and metrics state are per process.** The corpus epoch and quotas are in Postgres and Redis and are shared. | With several replicas each keeps its own breaker view; alerts aggregate in Prometheus but breakers do not share state. | Documented in `docs/RESILIENCE.md`. | Owner |
| **Guest and prune jobs have no scheduler**; they are manual commands. | Guest workspaces accumulate until pruned. | `kb guest prune --older-than 7d`, `kb auth purge-guests`. | Owner |
| **The `KbHighErrorRatio` floor (5 requests a second) is a starting value**, not tuned from real traffic (P6-F9 fixed in code, rules.yml:40). | A quiet service may still page on a small absolute number of errors. | Tune the floor from real traffic. | Owner |
| **The epoch scan is static.** `tests/unit/test_epoch_guard.py` now catches attribute writes on loaded rows and run-time table names, but a write that avoids every pattern it reads is not caught. There is no database-level backstop yet (D-166). | A future mutation that bypasses the scan could leave a stale answer served until its TTL. | Code review; the scan's own tests; a trigger or `before_flush` hook is offered as a follow-up. | Owner |
| **Answer-cache hit rate is lower for case and compatibility variants** (D-166). Questions that differ only in case (`US`/`us`) or in compatibility characters do not share an entry. | Fewer cache hits; no wrong answers from this cause. | None needed. | Out of scope |
| **The NLI grounding scorer has its own breaker, not the LLM resilience layer** (phase 7 audit F12; D-173). A failing or hung scorer is refused as `ungrounded` (the earlier `500 internal_error` did not reproduce); after 3 consecutive failures the scorer is skipped for 30 s. The breaker is per process and its thresholds are constructor defaults, not settings. | Fails closed with an honest refusal; while the breaker is open every answer is refused. | Make the thresholds settings if a deployment needs to tune them. | Owner |
| **A guest can hold several answer slots** through several sessions (D-165); the per-IP guest limits are the only bound. | Several guest sessions from one IP can take more of the global answer slots than one user should. | `RATE_LIMIT_GUEST_QUERY`, `MAX_INFLIGHT_ANSWERS`. | Owner |
| **The container runs no HSTS header** (phase 7 audit F13). | Browsers are not told to keep to HTTPS. | Set HSTS at the TLS-terminating proxy. | Owner |
| **Hosted-model load figures cover JSON answers only** (phase 7 audit F16, F7; local untracked `docs/CAPACITY.md`). JSON was re-run with 20 requests per level on OpenRouter (2 concurrent sustained, p95 6.7 s); SSE and the mixed workload were run with fake providers only. | Streaming latency on the hosted model is not measured. | The 50-call daily cap (D-175) makes a full hosted run cost most of a day's budget; the owner dropped it. | Owner |
| **CI is not green on `main` until the held-out set is committed** (phase 7 audit F1). The integration and unit jobs were green at `a665606`; the Red team workflow was red. The quickstart and prompt-compare workflows have never run on GitHub. | No hosted evidence for those yet. | Commit the set; run the workflows once. | Owner |
| **No horizontal-scale or multi-region story** and no Kubernetes or Terraform. | Single-node deployment only. | `docker compose --profile app`. | Out of scope |

## Not limitations

These are intentional: refusal responses are generic by design (the client never learns which rule fired); a blocked question is stored redacted and withheld from traces (D-089, D-131).
