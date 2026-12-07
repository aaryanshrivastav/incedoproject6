# Prompts: registry, comparison, promotion, online quality

Prompts are files in `prompts/`: `<name>.vX.Y.Z.md`. Decisions: D-134 (registry and immutability), D-135 (comparison and promotion), D-136 (online sampling).

## The rules

- A **released** prompt (one that is or was active) is never edited. `prompts/registry.lock` holds its sha256; a mismatch stops the API at startup and fails `kb prompts validate` and CI.
- A change is a **new version file**. Nothing becomes active without a passing comparison report.
- `prompts/registry.json` names the active version and keeps the history (bootstrap, promote, rollback) with date, report path and operator.
- Code loads prompts only through `kb.generation.prompts` (a test fails if any other module reads prompt files).
- `ANSWER_PROMPT_VERSION` and `PROMPTS_DIR` exist for local/test only; production startup refuses them.

## File header

```
---
name: answer
version: 2.3.0
purpose: One line saying what the prompt is for
variables: [canary]
changelog: 2.3.0: What changed and why
---
```

`variables` lists every `{{slot}}` in the body (the registry fills `canary`); an unused or undeclared slot is a validation error, and rendering with a missing or unknown variable raises.

## Workflow, step by step

1. **Create a draft.** `uv run kb prompts new answer --from 2.2.0 --bump patch` copies the file to the next version and rewrites the header. Edit the new file only.
2. **Check it.** `uv run kb prompts validate`, `uv run kb prompts diff answer 2.2.0 2.2.1`.
3. **Compare on the golden set.** `uv run kb prompts compare answer --a 2.2.0 --b 2.2.1 [--repeats 3] [--require-improvement faithfulness:0.02]`. It runs the golden set with each version, then the deterministic red-team tier with the candidate, and writes `eval/reports/prompt-compare-<UTC>-answer/report.json` and `report.md` (not committed). Use a real configuration with a judge that is not the generator; under fakes the run proves the machinery, not the prompt.
4. **Read the verdict.** The report lists every condition. The candidate is promotable only when all hold (D-135): no gated metric regresses, no leaks, guard false-block under the ceiling, red-team passes, judge is not the generator, judge metrics measured, reviewed items only, no failed items, same golden/models/config, both runs used the hashes under test, and any `--require-improvement` is met.
5. **Promote.** `uv run kb prompts promote answer 2.2.1 --report eval/reports/prompt-compare-...-answer`. It refuses without a fresh report for exactly the active version to this version. It does not trust the report's stored verdict (D-137): the report must come from a comparison on the canonical `eval/golden/golden.jsonl` (hash checked; a smaller or edited golden file is refused), have evaluated items and metrics, carry every required condition, and have no failed condition or failing gated metric. On this CPU a full comparison takes hours (75 items per side). It locks the file, activates it, appends the history and prints the git commands. It never commits: review `git diff prompts/` and commit yourself.
6. **Re-baseline the eval** deliberately, in its own commit (`kb eval baseline set ...`), then run the red-team gate.
7. **Watch live quality.** `uv run kb online-eval report --since 24h --by-prompt` (grouped by `name@version`, D-144; the Prometheus `prompt` label has the same form).
8. **Roll back** if needed: `uv run kb prompts rollback answer` reactivates the version the active one replaced, records it, and reminds you to re-baseline and run the red-team gate.

Never edit `registry.json` by hand: `kb prompts validate` (run in CI) fails when a prompt's active version differs from its last history entry, or when a promotion is recorded without a report (D-137).

`kb prompts list` shows the active version, history and drafts; `kb prompts show NAME [--version V]` prints a file with its hash.

## Trying a version without promoting it

`kb eval run --prompt answer=2.2.1` and `kb redteam run --prompt answer=2.2.1` use a version in memory for that run only. A scratch copy of the folder can be selected with `PROMPTS_DIR` (local/test only).

## Online quality sampling

`ONLINE_EVAL_SAMPLE_RATE` (default 0.05, 0 = off) samples answered, cited, unblocked requests deterministically by request ID. A background worker reloads the stored answer and chunk texts from the database, asks the judge (`JUDGE_PROVIDER`, `JUDGE_MODEL`) for faithfulness and stores only the score, status and versions in `online_eval_scores`. The judge runs only while no answer holds an answer slot, and is cancelled and retried later if an answer starts while it runs (D-138), so on a shared CPU it does not slow answers; a job preempted more than three times is stored as `skipped`. Settings: `ONLINE_EVAL_QUEUE_MAX`, `ONLINE_EVAL_TIMEOUT_SECONDS`, `ONLINE_EVAL_MIN_SAMPLES`. Metrics and alerts are in `docs/RUNBOOK-observability.md`.

A score is a judge reading, not a verdict. To look at a low-scoring request, take its ID from `kb online-eval report` and open that trace in Langfuse.
