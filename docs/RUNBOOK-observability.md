# Observability runbook

Where to look: the Langfuse project (traces, by request ID), the Grafana dashboard `KnowledgeHubris overview` (metrics), and the structured logs (request ID on every line). A response's `X-Request-ID` is the trace ID in Langfuse and the `trace_id` of the stored assistant message.

Alert thresholds in `ops/prometheus/rules.yml` are starting points. Tune them after about a week of real traffic and record the change in `docs/DECISIONS.md`.

## KbHighLatencyP95
p95 query latency is above 120 s. Open a slow trace and read the `kb.stage_ms` attribute: if `generate` dominates, the model is slow (CPU load, `OLLAMA_NUM_CTX`, a cold model); if `retrieve` or `rerank` dominates, check Postgres. Short-term: lower `OLLAMA_MAX_TOKENS` or the context budget.

## KbHighErrorRatio
More than 5% of responses are 5xx. Filter traces by `kb.outcome = error` and read `kb.error_code`. `upstream_error` or `timeout` points to the model provider; a database code points to Supabase. The fail-closed guards also return errors when a guard stage raises (see KbGuardErrors).

The alert needs more than 0.05 requests per second (about 3 a minute), so one 5xx among a few night-time requests does not page (D-147). If you tune the floor, change `ops/prometheus/rules.yml` and keep `KbRefusalSpike`'s floor in mind: both are literals checked by `tests/unit/test_observability_ops.py`.

## KbCostAnomaly
Hourly spend is above three times the trailing 7-day hourly average and above 0.5 USD. Find the model in `kb_llm_cost_usd_total` by `model` and `purpose`, then look for a retry loop (`kb.retry_count`) or a prompt that grew. Self-hosted models cost 0 by definition (D-132), so this alert only fires for hosted models.

## KbUnpricedModelCalls
A model has no entry in `config/pricing.json`, so its cost is unknown (shown as null, never 0). Add the model and its published price, bump `version`, and record the source in the file's `note`. Do not guess a price.

## KbRefusalSpike
More than half of answers are refusals. Check whether the corpus changed (a hub was emptied, documents superseded), whether `REFUSAL_MIN_SCORE` moved, and the refusal reasons panel. `no_context` points to retrieval, `ungrounded` to the output guard.

## KbGuardErrors
A guard stage raised and the request failed closed. The log line `output_guard stage=... error` or the input guard's error reason names the stage (never the text). Check the NLI model, the classifier model and Presidio.

## KbTraceExportFailing
Spans are not reaching Langfuse, or the in-process queue overflowed. Requests are not affected (D-133). Check `OTEL_EXPORTER_OTLP_ENDPOINT` and `OTEL_EXPORTER_OTLP_HEADERS` (public and secret key), the Langfuse status page, and outbound network access. `kb_trace_queue_dropped_total` rising with healthy export means the queue (`TRACE_QUEUE_MAX`) is too small for the burst.

## KbOnlineFaithfulnessDrop

Fires when the mean judged faithfulness of sampled live answers is below 0.6 over one hour and at least 20 samples back it (the same floor as `ONLINE_EVAL_MIN_SAMPLES`; keep the two equal). The 0.6 is a starting value: set it from the offline baseline's faithfulness, not above it.

1. Run `uv run kb online-eval report --since 1h --by-prompt`. If only one prompt version is low, a recent promotion is the likely cause: roll back with `kb prompts rollback <name>`.
2. Take the lowest request IDs it prints and open each trace in Langfuse by that ID. The trace shows the retrieval scores, the prompt name and version and the guard decisions; it never holds the answer or chunk text.
3. If scores fell across all versions, check whether documents were re-ingested or the judge model changed (judge model and prompt version are stored with each score).
4. A low score is a judge reading, not a verdict: confirm on a few answers before acting.

## KbOnlineJudgeFailureRate

Fires when more than 30% of online judgements failed over one hour (at least 20 jobs). The scores are missing, not low.

1. Check that the judge model is reachable (`JUDGE_PROVIDER`, `JUDGE_MODEL`, Ollama up) and not starved by the answer model on the same machine.
2. A timeout counts as a failure: if the judge is only slow, raise `ONLINE_EVAL_TIMEOUT_SECONDS` or lower `ONLINE_EVAL_SAMPLE_RATE`.
3. Requests are not affected: the judge runs off the request path and only while no answer is in flight; it yields to any answer that starts (D-138). Under steady traffic, judgements wait or end as `skipped`, which lowers the sample count rather than slowing answers.

## KbOnlineEvalQueueDrops

Fires when a sampled answer was dropped because the queue (`ONLINE_EVAL_QUEUE_MAX`) was full. The judge is slower than the sampling rate.

1. Lower `ONLINE_EVAL_SAMPLE_RATE`, or raise `ONLINE_EVAL_QUEUE_MAX` only if the drops are short bursts.
2. Dropped jobs are lost samples, not errors; no request was slowed.
