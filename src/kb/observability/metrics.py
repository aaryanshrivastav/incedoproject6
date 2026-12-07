"""Prometheus metrics (D-130, rules/08).

One registry per app. Every label value comes from a bounded enumeration: route templates, the
stage/purpose/outcome vocabularies in ``names``, and model or prompt-version names that exist in the
pricing file, the settings or the ``prompts/`` folder (anything else becomes ``other``). No user,
request, conversation, org or hub IDs, and no free text, ever become a label.

Every helper is a no-op when no metrics are installed and never raises into a request.
"""

import functools
import hmac
import logging
from collections.abc import Callable
from decimal import Decimal
from typing import Concatenate

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from kb.observability.names import (
    CACHE_NAMES,
    CACHE_RESULTS,
    CALL_OUTCOMES,
    CIRCUIT_STATES,
    DEGRADED_COMPONENTS,
    GUARD_ACTIONS,
    GUARD_STAGES,
    OTHER,
    OUTCOMES,
    PURPOSES,
    QUEUE_REJECTIONS,
    QUOTA_NAMES,
    RATE_BUCKETS,
    RETRY_REASONS,
    STAGES,
    STREAM_MODES,
)

logger = logging.getLogger("kb.observability")

_DURATION_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30, 45, 60)
_METHODS = frozenset(("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"))
_REFUSALS = (
    "no_context",
    "low_relevance",
    "model_declined",
    "invalid_model_output",
    "uncited_answer",
    "policy_blocked",
    "out_of_scope",
    "ungrounded",
)
FORBIDDEN_LABELS = frozenset(
    ("user", "user_id", "request_id", "conversation_id", "org_id", "hub_id", "message_id", "query")
)


class Metrics:
    """The collectors of one app and the label bounds that keep their cardinality fixed."""

    def __init__(
        self,
        *,
        routes: set[str],
        models: set[str],
        prompts: set[str],
    ) -> None:
        self.registry = CollectorRegistry()
        self._routes = routes | {"unmatched"}
        self._models = models
        # Prompt metrics are keyed by ``name@version`` (P6-F6, D-144): two prompts can share a
        # version string, so the version alone does not say which prompt answered. The set is
        # every prompt file in the registry, so the label stays bounded.
        self._prompts = prompts
        r = self.registry
        self.requests = Counter(
            "kb_requests", "HTTP requests", ["route", "method", "status_class"], registry=r
        )
        self.request_duration = Histogram(
            "kb_request_duration_seconds",
            "HTTP request duration (streams: until the last byte)",
            ["route"],
            buckets=_DURATION_BUCKETS,
            registry=r,
        )
        self.stage_duration = Histogram(
            "kb_stage_duration_seconds",
            "Pipeline stage duration",
            ["stage"],
            buckets=_DURATION_BUCKETS,
            registry=r,
        )
        self.ttft = Histogram(
            "kb_time_to_first_token_seconds",
            "Time from request start to the first streamed token",
            ["stream_mode"],
            buckets=_DURATION_BUCKETS,
            registry=r,
        )
        self.llm_calls = Counter(
            "kb_llm_calls", "Model calls", ["purpose", "model", "outcome"], registry=r
        )
        self.llm_tokens = Counter(
            "kb_llm_tokens", "Model tokens", ["purpose", "model", "kind"], registry=r
        )
        self.llm_cost = Counter(
            "kb_llm_cost_usd",
            "Model cost in USD (priced calls only)",
            ["purpose", "model"],
            registry=r,
        )
        self.llm_unpriced = Counter(
            "kb_llm_unpriced_calls", "Model calls with no price", ["model"], registry=r
        )
        self.answers = Counter(
            "kb_answers",
            "Query requests by outcome",
            ["outcome", "prompt"],
            registry=r,
        )
        self.refusals = Counter("kb_refusals", "Refusals by reason", ["reason"], registry=r)
        self.guard_decisions = Counter(
            "kb_guard_decisions", "Guard decisions", ["stage", "action"], registry=r
        )
        self.guard_errors = Counter("kb_guard_errors", "Guard stage errors", ["stage"], registry=r)
        self.feedback = Counter("kb_feedback", "Feedback by rating", ["rating"], registry=r)
        self.rate_limited = Counter(
            "kb_rate_limited", "Requests refused by a rate limit", ["bucket"], registry=r
        )
        self.online_faithfulness = Histogram(
            "kb_online_faithfulness",
            "Judge faithfulness of sampled live answers (0 to 1)",
            ["prompt"],
            buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
            registry=r,
        )
        self.online_eval_samples = Counter(
            "kb_online_eval_samples", "Online evaluation jobs by status", ["status"], registry=r
        )
        self.online_eval_dropped = Counter(
            "kb_online_eval_queue_dropped",
            "Sampled answers dropped because the online evaluation queue was full",
            registry=r,
        )
        self.llm_retries = Counter(
            "kb_llm_retries", "Model call retries", ["purpose", "reason"], registry=r
        )
        self.llm_fallbacks = Counter(
            "kb_llm_fallback", "Model calls served by the fallback model", ["purpose"], registry=r
        )
        self.circuit_state = Gauge(
            "kb_circuit_state",
            "Circuit breaker state per model and purpose (0 closed, 1 half-open, 2 open)",
            ["model", "purpose"],
            registry=r,
        )
        self.queue_rejected = Counter(
            "kb_queue_rejected",
            "Model calls refused because no slot was free in time",
            ["purpose", "reason"],
            registry=r,
        )
        self.cache_requests = Counter(
            "kb_cache_requests",
            "Cache lookups by cache and result (hit, miss, bypass, invalid)",
            ["cache", "result"],
            registry=r,
        )
        self.quota_rejections = Counter(
            "kb_quota_rejections",
            "Requests refused by an abuse quota or sign-up cap",
            ["quota"],
            registry=r,
        )
        self.degraded = Counter(
            "kb_degraded", "Requests served with a component degraded", ["component"], registry=r
        )
        self.trace_export_failures = Counter(
            "kb_trace_export_failures", "Trace export batches that failed", registry=r
        )
        self.trace_queue_dropped = Counter(
            "kb_trace_queue_dropped", "Spans dropped because the export queue was full", registry=r
        )
        self.trace_attr_dropped = Counter(
            "kb_trace_attr_dropped", "Span names or attributes outside the allowlist", registry=r
        )
        self.trace_internal_errors = Counter(
            "kb_trace_internal_errors", "Tracing helper errors that were swallowed", registry=r
        )

    def _bounded(
        self, value: str | None, allowed: set[str] | frozenset[str] | tuple[str, ...]
    ) -> str:
        return value if value is not None and value in allowed else OTHER

    def prompt_label(self, name: str | None, version: str | None) -> str:
        """``name@version`` when that prompt file exists in the registry, else ``other``."""
        label = f"{name}@{version}"
        return label if name and version and label in self._prompts else OTHER

    def route(self, template: str | None) -> str:
        """A route template known to the app, else 'unmatched' (never a raw path)."""
        return template if template in self._routes else "unmatched"

    def model(self, name: str | None) -> str:
        return self._bounded(name, self._models)

    def series_count(self) -> int:
        """Number of time series currently exported (cardinality guard for tests)."""
        return sum(len(m.samples) for m in self.registry.collect())

    def render(self) -> bytes:
        return generate_latest(self.registry)


_metrics: Metrics | None = None


def install(metrics: Metrics | None) -> None:
    """Make ``metrics`` the process's metrics (None switches them off)."""
    global _metrics
    _metrics = metrics


def current() -> Metrics | None:
    """The installed metrics, or None."""
    return _metrics


def tokens_match(supplied: str, expected: str) -> bool:
    """Constant-time bearer token comparison."""
    return hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8"))


def _safe[**P](fn: Callable[Concatenate[Metrics, P], None]) -> Callable[P, None]:
    """Run a metrics helper against the installed metrics; do nothing without them, never raise."""

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> None:
        m = _metrics
        if m is None:
            return
        try:
            fn(m, *args, **kwargs)
        except Exception as exc:
            logger.warning("metrics helper %s failed: %s", fn.__name__, type(exc).__name__)

    return wrapper


@_safe
def inc(m: Metrics, name: str) -> None:
    """Increment one of the unlabelled trace counters by name."""
    getattr(m, name).inc()


@_safe
def allow_route(m: Metrics, template: str) -> None:
    """Admit a matched route template as a label (templates come from code, so they are bounded)."""
    m._routes.add(template)


@_safe
def observe_request(
    m: Metrics, route: str | None, method: str, status: int, seconds: float
) -> None:
    """Count one HTTP request and record its duration."""
    label = m.route(route)
    verb = method if method in _METHODS else OTHER
    m.requests.labels(label, verb, f"{status // 100}xx").inc()
    m.request_duration.labels(label).observe(seconds)


@_safe
def observe_stage(m: Metrics, stage: str, seconds: float) -> None:
    """Record one pipeline stage's duration."""
    m.stage_duration.labels(stage if stage in STAGES else OTHER).observe(seconds)


@_safe
def observe_ttft(m: Metrics, stream_mode: str, seconds: float) -> None:
    """Record a streamed answer's time to first token."""
    m.ttft.labels(stream_mode if stream_mode in STREAM_MODES else OTHER).observe(seconds)


@_safe
def record_call(
    m: Metrics,
    purpose: str,
    model: str,
    outcome: str,
    tokens_in: int,
    tokens_out: int,
    cost: Decimal | None,
    *,
    unpriced: bool,
) -> None:
    """Count one model call with its tokens, its cost (priced calls only) and unpriced status."""
    p = purpose if purpose in PURPOSES else OTHER
    name = m.model(model)
    m.llm_calls.labels(p, name, outcome if outcome in CALL_OUTCOMES else OTHER).inc()
    if tokens_in:
        m.llm_tokens.labels(p, name, "input").inc(tokens_in)
    if tokens_out:
        m.llm_tokens.labels(p, name, "output").inc(tokens_out)
    if cost is not None:
        m.llm_cost.labels(p, name).inc(float(cost))
    if unpriced:
        m.llm_unpriced.labels(name).inc()


@_safe
def request_finished(
    m: Metrics,
    route: str,
    outcome: str,
    refusal_reason: str | None,
    prompt_version: str | None,
    prompt_name: str = "answer",
) -> None:
    """Count a finished query request by outcome (and refusals by reason)."""
    if route.endswith("/query"):
        m.answers.labels(
            outcome if outcome in OUTCOMES else OTHER, m.prompt_label(prompt_name, prompt_version)
        ).inc()
    if refusal_reason:
        m.refusals.labels(refusal_reason if refusal_reason in _REFUSALS else OTHER).inc()


@_safe
def guard_decision(m: Metrics, stage: str, action: str) -> None:
    """Count one guard decision."""
    m.guard_decisions.labels(
        stage if stage in GUARD_STAGES else OTHER, action if action in GUARD_ACTIONS else OTHER
    ).inc()


@_safe
def guard_error(m: Metrics, stage: str) -> None:
    """Count one guard stage that raised."""
    m.guard_errors.labels(stage if stage in GUARD_STAGES else OTHER).inc()


@_safe
def feedback(m: Metrics, rating: int) -> None:
    """Count one feedback submission."""
    m.feedback.labels("up" if rating > 0 else "down").inc()


@_safe
def rate_limited(m: Metrics, bucket: str) -> None:
    """Count one rate-limited request."""
    m.rate_limited.labels(bucket if bucket in RATE_BUCKETS else OTHER).inc()


_ONLINE_STATUSES = ("ok", "judge_failure", "skipped")


@_safe
def online_eval_result(
    m: Metrics,
    prompt_version: str | None,
    status: str,
    score: float | None,
    prompt_name: str = "answer",
) -> None:
    """Count one online evaluation job and record its faithfulness score when it has one."""
    m.online_eval_samples.labels(status if status in _ONLINE_STATUSES else OTHER).inc()
    if status == "ok" and score is not None:
        m.online_faithfulness.labels(m.prompt_label(prompt_name, prompt_version)).observe(score)


@_safe
def online_eval_dropped(m: Metrics) -> None:
    """Count one sampled answer dropped by a full queue."""
    m.online_eval_dropped.inc()


@_safe
def llm_retry(m: Metrics, purpose: str, reason: str) -> None:
    """Count one retry of a model call."""
    m.llm_retries.labels(
        purpose if purpose in PURPOSES else OTHER, reason if reason in RETRY_REASONS else OTHER
    ).inc()


@_safe
def llm_fallback(m: Metrics, purpose: str) -> None:
    """Count one call served by the fallback model."""
    m.llm_fallbacks.labels(purpose if purpose in PURPOSES else OTHER).inc()


@_safe
def circuit_state(m: Metrics, model: str, purpose: str, state: str) -> None:
    """Set a breaker's state gauge (closed 0, half_open 1, open 2)."""
    m.circuit_state.labels(m.model(model), purpose if purpose in PURPOSES else OTHER).set(
        CIRCUIT_STATES.get(state, 0)
    )


@_safe
def queue_rejected(m: Metrics, purpose: str, reason: str) -> None:
    """Count one model call the gate refused (queue full, or waited too long)."""
    m.queue_rejected.labels(
        purpose if purpose in PURPOSES else OTHER, reason if reason in QUEUE_REJECTIONS else OTHER
    ).inc()


@_safe
def cache_request(m: Metrics, cache: str, result: str) -> None:
    """Count one cache lookup (``cache`` and ``result`` come from bounded sets)."""
    m.cache_requests.labels(
        cache if cache in CACHE_NAMES else OTHER, result if result in CACHE_RESULTS else OTHER
    ).inc()


@_safe
def quota_rejected(m: Metrics, quota: str) -> None:
    """Count one request refused by a quota or the guest sign-up cap."""
    m.quota_rejections.labels(quota if quota in QUOTA_NAMES else OTHER).inc()


@_safe
def degraded(m: Metrics, component: str) -> None:
    """Count one request served with ``component`` degraded."""
    m.degraded.labels(component if component in DEGRADED_COMPONENTS else OTHER).inc()
