# Known limitations

Compiled from the phase audits (`docs/audits/`), `docs/DECISIONS.md` and the project notes. Each row says what the limitation is, who it affects, what reduces the harm today, and who owns the follow-up. "Owner" means the project owner; nothing here has an assigned delivery date unless a decision says so. Audit finding IDs are as written in the audit files.

## Security and guardrails

| Limitation | Impact | Mitigation today | Owner |
|---|---|---|---|
| **Injection rules match mainly their own example wordings** (P5-F9, accepted). New override phrasings often score 0 in the rule layer. | A novel prompt-injection phrasing can pass the input guard. | Structural checks (delimiters, dictated-output, link stripping), the context guard, output guard and grounding check still apply; phrase rules are forbidden by D-124. The 110 development red-team cases pass. | Owner |
| **No held-out red-team set** (P5-F3, owner-accepted D-129). The frozen, hash-locked live set does not exist, so the wording-miss rate (target at least 90%) is unmeasured. | The red-team pass rates are measured on cases the guard was tuned against, so they overstate coverage. | 16 live audit probes plus the stage ablation in D-129. | Owner: build it in a separate, blind session. |
| **Unsigned prompt-promotion reports** (D-137). A consistent forged comparison report is accepted. | Someone with shell access to the repo can promote a prompt without a real comparison. | Checks refuse hand-written, empty and wrong-golden reports; `kb prompts validate` flags hand edits. | Owner: signed reports if the threat model needs it. |
| **Stored assistant answers are not backfilled for PII** (D-090). New answers pass the output guard; older stored answers keep whatever they contained. | Old conversations may hold unredacted personal data. | User text is redacted before storage; `kb guard backfill-redact` handles user rows. | Owner |
| **Person names and region identifiers beyond the configured recognizers are not redacted** (D-090, D-116). | Names in questions reach the models and the database. | Recognizer list is configurable (`PII_ENTITIES_INPUT`). | Owner |
| **Guests get a private hub** and a Google-less sign-in; quotas exist (D-073) but limits are per process and per IP, and `TRUSTED_PROXY_COUNT` is 0 by default. | Behind a reverse proxy the per-IP limit sees only the proxy until the setting is raised. | Set `TRUSTED_PROXY_COUNT`; guest purge is manual (`kb auth purge-guests`, `kb guest prune`). | Owner |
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
| **Circuit-breaker, cache-epoch and metrics state are per process.** | With several replicas each keeps its own view; alerts aggregate in Prometheus but breakers do not share state. | Documented in `docs/RESILIENCE.md`. | Owner |
| **Guest and prune jobs have no scheduler**; they are manual commands. | Guest workspaces accumulate until pruned. | `kb guest prune --older-than 7d`, `kb auth purge-guests`. | Owner |
| **`KbHighErrorRatio` has no minimum-traffic floor** (P6-F9, open). | One error among a few requests can page at night. | Tune the floor from real traffic. | Owner |
| **Online-eval table and `--by-prompt` are keyed by version, not name@version** (P6-F6, open). | Two prompts sharing a version string merge in that report. | Metrics carry a `prompt` label; keep version strings distinct. | Owner |
| **CI on GitHub has not been confirmed green** for this tree (P5-F2: cause found and fixed locally, never run on GitHub). Workflows added in 7.4 have not been run on GitHub. | No hosted evidence yet. | Local equivalents pass; see the verification list in the release notes. | Owner: run the workflows. |
| **No horizontal-scale or multi-region story** and no Kubernetes or Terraform. | Single-node deployment only. | `docker compose --profile app`. | Out of scope |

## Not limitations

These are intentional: refusal responses are generic by design (the client never learns which rule fired); a blocked question is stored redacted and withheld from traces (D-089, D-131).
