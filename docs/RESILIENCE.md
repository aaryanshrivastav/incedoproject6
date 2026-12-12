# Resilience

How the service behaves when a model is slow, down or overloaded, when traffic exceeds what one CPU can do, and when the process starts or stops. Phase 7.2; decisions D-148 to D-151 in `docs/DECISIONS.md`.

The design is shaped by the measured numbers on this hardware (CPU only, local models): an answer takes about 15 s, NLI grounding about 6 s at p95, the online judge about 24 s, and the first request used to pay about 26 s of Presidio warm-up. None of the defaults assumes cloud latencies.

## The rules that do not bend

1. **A guard never gets weaker.** Guard and judge calls get retries but **never** a fallback model. A guard failure that outlasts its retries still blocks the request (fail closed, `.claude/rules/07-guardrails.md`). A fallback *answer* goes through every guard exactly like a primary answer.
2. **Retry only what a retry can fix.** Timeouts, overload (HTTP 429/503) and connection failures. Never a refused request (4xx), a busy gate, a policy block or a cancellation.
3. **One deadline.** `QUERY_TIMEOUT_SECONDS` bounds *all* attempts, backoff sleeps and fallbacks of a request. A client that disconnects cancels the request and stops the retries.
4. **Honest errors.** Overload is `503 service_unavailable` with `Retry-After`; a dead embedder is `503 upstream_error`; a model that cannot answer is `502 upstream_error`; a deadline is `504 timeout`. Responses never say a fallback served the answer, which model ran, or why.
5. **Never silent.** Every retry, fallback, degradation and breaker change is logged (class names only, no text) and counted.

## Where it lives

| Piece | File |
|---|---|
| Retry, backoff, request deadline, circuit breaker, priority gate, fallback | `src/kb/llm/resilience.py` (used only by `llm/client.py` and `llm/instrumented.py`, I7) |
| Error classes (`LLMOverloadedError`, `LLMRejectedError`, `ServiceBusyError`, `CircuitOpenError`, `EmbedderUnavailableError`) | `src/kb/domain/protocols.py` |
| HTTP status to error class mapping (Ollama) | `src/kb/llm/ollama.py` (`_status_error`) |
| Reranker degradation | `src/kb/retrieval/rerank.py` |
| Warm-up and shutdown state | `src/kb/api/lifecycle.py`, `src/kb/api/app.py` |
| Readiness | `src/kb/api/routers/health.py` |
| `kb serve` (graceful SIGTERM) | `src/kb/serve.py` |
| Fault injector (APP_ENV=test only) | `src/kb/llm/faults.py` |

## Settings

All in `docs/CONFIGURATION.md` (group *Resilience*) and `.env.example`. Existing names are reused: guard calls use `GUARD_LLM_TIMEOUT_SECONDS`, grounding `GROUNDING_TIMEOUT_SECONDS`, the judge `ONLINE_EVAL_TIMEOUT_SECONDS`, and the existing `MAX_INFLIGHT_ANSWERS` Redis slot stays (see *Backpressure*).

| Purpose | Per-attempt limit |
|---|---|
| answer | `LLM_ANSWER_TIMEOUT_SECONDS` (110) |
| rewrite | `LLM_REWRITE_TIMEOUT_SECONDS` (60) |
| guard | `GUARD_LLM_TIMEOUT_SECONDS` (8) |
| grounding (NLI or guard model) | `GROUNDING_TIMEOUT_SECONDS` |
| embed (query) | `EMBED_TIMEOUT_SECONDS` (30) |
| rerank | `RERANK_TIMEOUT_SECONDS` (30) |
| judge | `ONLINE_EVAL_TIMEOUT_SECONDS` (30) |

Each limit is per attempt and is cut down to the request time left. Startup refuses non-positive values, a backoff cap below its base, and a fallback identical to the primary (`LLM_FALLBACK_PROVIDER`/`LLM_FALLBACK_MODEL` vs `LLM_PROVIDER`/`LLM_MODEL`). It **warns** when a timeout times `LLM_RETRY_ATTEMPTS` cannot fit in `QUERY_TIMEOUT_SECONDS`: the deadline still bounds the request, but the last attempt would be cut short.

## Failure matrix

What each failure does, what the client sees, and where to look. "Retry" means `LLM_RETRY_ATTEMPTS` total attempts (default 2) with full-jitter backoff `uniform(0, min(cap, base * 2^n))`.

| Component | Failure | Behavior | Client sees | Metric | Alert |
|---|---|---|---|---|---|
| Answer model | Timeout, connection error, HTTP 429/503/5xx | Retry; then the fallback (if configured); then fail | `200` answer (retry or fallback is invisible), else `502 upstream_error` (`504 timeout` if the deadline ran out) | `kb_llm_retries_total{purpose,reason}`, `kb_llm_fallback_total{purpose}`, `kb_llm_calls_total{outcome="error"}` | KbHighFallbackRate |
| Answer model | HTTP 4xx (not 408/429) | No retry, no fallback | `502 upstream_error` | `kb_llm_calls_total{outcome="error"}` | KbHighErrorRatio |
| Answer model | Circuit open | Skip the primary, go to the fallback; none configured: fail fast | `200` via fallback, else `502 upstream_error` | `kb_circuit_state` | KbCircuitBreakerOpen |
| Answer model | Malformed or uncited output | The generator's own prompt retry (separate layer, see below), then refusal | `200` refusal `invalid_model_output` / `uncited_answer` | `kb_refusals_total{reason}` | KbRefusalSpike |
| Answer stream (validated mode) | Failure at any point | The whole attempt is retried; text from a failed attempt is never emitted | `200` stream with a clean answer, else an SSE `error` event | `kb_llm_retries_total` | KbHighFallbackRate |
| Answer stream (provisional, test/local only) | Failure before the first text chunk | Retry (and fallback) | Normal stream | `kb_llm_retries_total` | - |
| Answer stream (provisional) | Failure after text reached the caller | No retry, no fallback; nothing is stored | SSE `error` event `upstream_error` after the tokens already sent | `kb_requests_total{status_class="5xx"}` | KbHighErrorRatio |
| Rewrite model | Same as the answer model | Same, including the fallback | Same | same, `purpose="rewrite"` | same |
| Input guard classifier | Timeout, error | Retry **inside** `GUARD_LLM_TIMEOUT_SECONDS`; no fallback; then block | `200` refusal `policy_blocked` | `kb_guard_errors_total{stage}` | KbGuardErrors |
| Output guard: grounding (NLI or guard model) | Timeout, error | NLI runs on the CPU in a thread and has no retry; the guard-model variant retries; no fallback; then refuse | `200` refusal `ungrounded` | `kb_guard_errors_total{stage}` | KbGuardErrors |
| Online judge | Timeout, error | Retry; no fallback; the job is stored `judge_failure`. The judge waits for an idle moment and yields to live work | Nothing (off the request path) | `kb_online_eval_samples_total{status}` | KbOnlineJudgeFailureRate |
| Reranker | Timeout, error, breaker open | One attempt, then the fused (RRF) order is used; the `rerank` span gets `kb.degraded=true`; logged by class | `200` answer (ranking quality may drop) | `kb_degraded_total{component="rerank"}` | KbDegradedComponent |
| Embedder (query path) | Timeout, error | Retry; then fail. There is no fallback embedder (a different model searches a different vector space) | `503 upstream_error`, `Retry-After` | `kb_llm_calls_total{purpose="embed",outcome="error"}`, `kb_requests_total` | KbHighErrorRatio |
| Embedder (ingestion) | Slow batch | No time limit (documents take as long as they take) | Upload timeout (`INGEST_TIMEOUT_SECONDS`) | - | - |
| Model queue | Full, or waited longer than `LLM_QUEUE_MAX_WAIT_SECONDS` | Refuse at once; the model is not called; no retry, no fallback | `503 service_unavailable`, `Retry-After: 5` | `kb_queue_rejected_total{purpose,reason}` | KbQueueRejections |
| Answer slots (Redis) | `MAX_INFLIGHT_ANSWERS` reached | Existing cross-process limit, refuses at once | `503 service_unavailable`, `Retry-After: 5` | `kb_requests_total{status_class="5xx"}` | KbHighErrorRatio |
| Redis | Down | Rate limiter fails closed (`RATE_LIMIT_ON_ERROR=deny`) | `503` | readiness | readiness probe |
| Postgres | Down | Request fails; readiness fails | `500`/`503` | readiness | readiness probe |
| Process start | Models still loading | Not ready; `/health` (liveness) stays `200` | Probe `503 warming_up` | `/health/ready` | readiness probe |
| Process start | Warm-up failed or timed out | Stays not ready, logged with the component; restart to recover | Probe `503` (`warming_up: fail`) | `/health/ready` | readiness probe |
| Process stop | SIGTERM | Not ready at once, `/v1` refuses new work, in-flight work finishes within `SHUTDOWN_GRACE_SECONDS`, the rest is cancelled | New work `503`; cancelled streams are cut, nothing stored | - | - |

## Retry layers (how they combine)

There are two separate retry layers, and they share one deadline:

1. **Transport layer** (`llm/resilience.py`): the call did not return a usable response (timeout, overload, connection). Counted in `kb_llm_retries_total`.
2. **Prompt layer** (`generation/generator.py`, `guardrails/classifier.py`, `guardrails/grounding.py`): the model answered, but with invalid JSON or an uncited answer, and the prompt is asked again once. Counted by the existing stage metrics and the `*_retry` prompt versions on the trace.

Each prompt-layer retry is a normal call through the client, so it gets its own transport retries. The worst case is therefore `prompt attempts x transport attempts`; the **request deadline** (`QUERY_TIMEOUT_SECONDS`) and the per-attempt limits bound it, and the startup warning flags a budget that cannot fit.

## Backpressure

Three gates, in this order:

0. **Per-user answer slot** (`MAX_INFLIGHT_ANSWERS_PER_USER`, default 1, Redis, JSON and SSE): one user may have this many answers running. Over it the user gets `429 rate_limited` with `Retry-After: 5`, before the global slot is touched, so one account cannot hold every global slot and turn others away with `503` (phase 7 audit F5, D-165). A guest signs in as a new user each time, so the per-IP guest limits (`RATE_LIMIT_GUEST_SIGNIN`, `RATE_LIMIT_GUEST_QUERY`) remain the bound for guests.
1. **Redis answer slot** (existing, `MAX_INFLIGHT_ANSWERS`, per cluster): admission control for whole requests. Full means an immediate `503`.
2. **In-process model gate** (new, `LLM_MAX_CONCURRENCY`, per process): bounds model calls actually running. Priority order: live **answer and rewrite**, then **guard**, then **judge**. Waiting calls queue up to `LLM_QUEUE_MAX_DEPTH`, each for at most `LLM_QUEUE_MAX_WAIT_SECONDS` (and never past the request deadline). Beyond that the call is refused with `ServiceBusyError`, which the API returns as `503` with `Retry-After`. Judge calls are exempt from the depth and wait limits (they wait for an idle moment as long as they must); the online evaluator also checks the gate and the Redis counter before it starts and while it runs, and abandons a judge call the moment live work appears (D-138). So the judge never delays live answers.

A request that waits in the queue is a request that spends its own deadline: the wait counts against `QUERY_TIMEOUT_SECONDS`.

The embedder and reranker do not use the gate (they are fast, local, and not the bottleneck), but they have limits and breakers. NLI grounding runs on a worker thread: a timed-out NLI call is abandoned, not killed, so the thread finishes in the background. That is a known limit; it cannot oversubscribe the gate because the next grounding call waits behind the same CPU, and the `GROUNDING_TIMEOUT_SECONDS` keeps the request moving.

## Circuit breaker

One breaker per **(model, purpose)**: `closed` (calls pass), `open` (calls fail fast for `LLM_BREAKER_COOLDOWN_SECONDS`), `half-open` (up to `LLM_BREAKER_HALF_OPEN_PROBES` probe calls; one success closes it, one failure reopens it). It opens after `LLM_BREAKER_FAILURE_THRESHOLD` retryable failures inside `LLM_BREAKER_WINDOW_SECONDS`. A refused request (4xx), a busy gate and a cancellation do not count. State is **per process** (not shared): with several processes each learns separately, and the `kb_circuit_state` gauge (0 closed, 1 half-open, 2 open) is per process, so the alert takes the `max` per model and purpose. Transitions are logged at WARNING.

## Fallback

`LLM_FALLBACK_PROVIDER` (empty = off) and `LLM_FALLBACK_MODEL` (default `qwen2.5:3b`, the judge model, so nothing extra is installed). For **answer and rewrite only**, and only when the primary is out of retries or its breaker is open. It runs on the same Ollama daemon, so it protects against a model that fails or is overloaded, not against the daemon being down. On one CPU the second model competes for memory; leave it off if RAM is tight. A refused request (4xx) is not sent to the fallback. The trace carries `kb.fallback=true`, the model actually used and `kb.retry_count`; the metrics are `kb_llm_fallback_total{purpose}` and `kb_llm_retries_total{purpose,reason}`.

## Readiness and warm-up

`GET /health` is liveness only. `GET /health/ready`:

- **Required** (any failure is `503`): Postgres, Redis, the warm-up and the embedder.
- **Informational** (`ok` or `degraded`, never fails readiness): the LLM, the LLM fallback and the reranker. A degraded LLM still lets the service refuse cleanly or answer through the fallback, and a failing reranker only costs ranking quality.

The warm-up loads and exercises, with tiny inputs, the input guard (Presidio and spaCy), the output guard (Presidio and the NLI grounding model), the embedder and the reranker. Each step runs twice, so the log shows its **cold** and **warm** time (`warm-up component=... cold_ms=... warm_ms=...`). It is bounded by `WARMUP_TIMEOUT_SECONDS`. The app waits up to 2 s at startup, so a fast warm-up is done before traffic arrives; a slow one carries on in the background while `/health/ready` answers `503` with `status: warming_up` and `checks.warming_up: warming_up`. A failed or timed-out warm-up leaves `checks.warming_up: fail` and the service not ready (logged with the failing component); restart to recover.

Example: `{"status":"ok","checks":{"postgres":"ok","redis":"ok","warming_up":"ok","embedder":"ok"},"components":{"llm":"ok","reranker":"ok"}}`.

## Graceful shutdown

Run the API with `uv run kb serve` (it wraps uvicorn). On SIGTERM or SIGINT:

1. The app is marked **not ready** and `/v1` refuses new work with `503` + `Retry-After` (the load balancer stops sending traffic).
2. uvicorn closes its listeners and waits up to `SHUTDOWN_GRACE_SECONDS` for in-flight requests and streams.
3. Whatever is still running is **cancelled**: a cancelled stream stores no assistant message and releases its stream and answer slots.
4. The app drains the online-evaluation queue (bounded by `ONLINE_EVAL_TIMEOUT_SECONDS` and the grace period), flushes the trace exporter, and closes the Postgres and Redis pools.

The plain `uvicorn kb.api.app:create_app --factory` command still works, but then readiness only flips at step 3 of uvicorn's own shutdown and the grace period is whatever uvicorn's default is; use `kb serve` in any deployment.

## Fault injection (tests)

`src/kb/llm/faults.py` wraps any LLM, embedder or reranker with a deterministic fault schedule: `latency`, `hang`, `timeout`, `connection`, `overloaded`, `server_error`, `rejected`, `malformed`, `slow_stream`, `mid_stream`. A schedule is a fixed `script` consumed one per call, then a `default`, optionally seeded random `rates`. In a running app it is driven by `FAULT_INJECTION`, which settings **refuse unless `APP_ENV=test`**, for example:

```
APP_ENV=test FAULT_INJECTION='{"llm": {"script": ["timeout", "ok"]}, "reranker": {"default": "connection"}}'
```

Keys are `llm`, `fallback`, `embedder`, `reranker`. Never set it anywhere else.

## Alerts and runbook

Alerts are in `ops/prometheus/rules.yml`; panels in `ops/grafana/kb-dashboard.json`. Each section below is the target of an alert's `runbook` annotation.

## KbCircuitBreakerOpen

A model circuit breaker has been open for more than 2 minutes: calls to that model and purpose fail fast. **Look at:** the `kb_circuit_state` panel (which model and purpose), the logs for `circuit breaker ...: closed -> open` and the failure reasons just before it (`model call failed ... reason=`). **Likely causes:** Ollama down or out of memory (`ollama ps`, model not loaded), a model pull in progress, CPU saturation making every call time out. **What to do:** restore the model service; the breaker probes by itself after `LLM_BREAKER_COOLDOWN_SECONDS` and closes on the first success. While it is open, answer and rewrite use the fallback if one is configured; guard calls fail closed (requests are refused, not unguarded). Do not raise the threshold to silence it.

## KbHighFallbackRate

More than 20% of answer and rewrite calls were served by the fallback model for 10 minutes (with at least about one call a minute). The primary is failing or overloaded, and answers are coming from a smaller or different model. **Look at:** `kb_llm_retries_total` by reason (`timeout` means too slow, `overloaded` means shedding, `unavailable` means down), the breaker panel, and CPU/memory. **What to do:** fix the primary; if the cause is load, lower `LLM_MAX_CONCURRENCY` or `MAX_INFLIGHT_ANSWERS` rather than raising timeouts. Answers from the fallback are still fully guarded.

## KbQueueRejections

More than 5 model calls in 10 minutes were refused because the queue was full or the wait ran out, so users got `503 service_unavailable`. **Look at:** `kb_queue_rejected_total` by `reason` (`full` or `timeout`), the p95 latency panel, and how many requests arrive. **What to do:** the machine is at capacity. Reduce load or add capacity; raising `LLM_QUEUE_MAX_DEPTH` only trades a fast 503 for a long wait that spends the request's own deadline. If it only happens when the online judge is on, check that `ONLINE_EVAL_SAMPLE_RATE` is not too high (the judge should yield).

## KbDegradedComponent

Requests are being served with a component degraded. Today that means the reranker failed and the fused (RRF) order was used. **Look at:** `kb_degraded_total` by `component`, the logs for `Reranker failed (...)` with the exception class, and the `kb.degraded` flag on `rerank` spans. **What to do:** fix the reranker (for the cross-encoder, memory or a corrupted model cache; the default BM25 reranker has no model). Answers stay correct and cited but the ranking is cruder.

## Known limits

- The breaker is per process; there is no shared state across processes (out of scope, D-149).
- A timed-out NLI grounding call abandons its worker thread; it finishes in the background.
- The fallback shares the primary's Ollama daemon and the same CPU; it does not help when the daemon is down.
- `kb serve` is needed for the pre-shutdown not-ready flip; plain uvicorn flips only when its own shutdown reaches the app.
- Multi-region, multi-process breaker state and queue state are out of scope.
