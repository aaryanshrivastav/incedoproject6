"""Request tracing on the OpenTelemetry API (D-130 to D-133, rules/08).

Every instrumented call site uses ``span()``, ``set_attrs()`` and the ``record_*`` helpers in this
module. Nothing outside ``kb.observability`` imports ``opentelemetry`` or ``prometheus_client``.

What a trace may hold is fixed by ``ATTRIBUTES`` and ``SPAN_NAMES``: redacted queries, IDs,
scores, counts, timings, model and prompt names, guard action and reason codes. Never
answer text, chunk text, tokens or canaries. An unknown attribute or span name is dropped and
counted (and raises when ``set_strict(True)``, which the test suite turns on). Tracing never
raises into a request: every helper catches its own errors, counts them and logs at WARNING.

The OpenTelemetry GenAI attribute names used here (``gen_ai.request.model``,
``gen_ai.usage.input_tokens``, ``gen_ai.usage.output_tokens``) are conventions that are still
evolving; Langfuse's own ``user.id`` and ``langfuse.trace.metadata.*`` attributes are likewise
subject to change.
"""

import contextvars
import hashlib
import hmac
import json
import logging
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Literal
from urllib.parse import unquote
from uuid import UUID

from opentelemetry import trace as otel_trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import Status, StatusCode

from kb.config import Settings
from kb.observability import metrics as _metrics
from kb.observability.cost import PricingTable
from kb.observability.names import INGEST_STAGES, REQUEST_PURPOSES, STAGES

logger = logging.getLogger("kb.observability")

# ---------------------------------------------------------------------------------------------
# Allowlists. A new span or attribute needs an entry here and a line in rules/08.
# ---------------------------------------------------------------------------------------------

ROOT_SPAN = "kb.request"
CALL_SPANS: tuple[str, ...] = ("llm.call", "embed.call", "rerank.call")
SPAN_NAMES: frozenset[str] = frozenset((ROOT_SPAN, *STAGES, *INGEST_STAGES, *CALL_SPANS))

Purpose = Literal["answer", "rewrite", "guard", "judge", "embed", "rerank"]

_STR, _INT, _FLOAT, _BOOL, _JSON = "str", "int", "float", "bool", "json"


@dataclass(frozen=True)
class AttrSpec:
    """One allowed span attribute: its OpenTelemetry key, value kind and size cap."""

    key: str
    kind: str
    cap: int = 0


ATTRIBUTES: dict[str, AttrSpec] = {
    # trace-level, copied onto every span by TraceContextProcessor
    "request_id": AttrSpec("kb.request_id", _STR, 64),
    "hub_id": AttrSpec("kb.hub_id", _STR, 64),
    "user_hash": AttrSpec("user.id", _STR, 16),
    # request
    "route": AttrSpec("kb.route", _STR, 128),
    "method": AttrSpec("http.request.method", _STR, 16),
    "status_code": AttrSpec("http.response.status_code", _INT),
    "outcome": AttrSpec("kb.outcome", _STR, 16),
    "refusal_reason": AttrSpec("kb.refusal_reason", _STR, 64),
    "guardrail_action": AttrSpec("kb.guardrail_action", _STR, 32),
    "error_code": AttrSpec("kb.error_code", _STR, 64),
    "conversation_id": AttrSpec("kb.conversation_id", _STR, 64),
    "message_id": AttrSpec("kb.message_id", _STR, 64),
    "stream_mode": AttrSpec("kb.stream_mode", _STR, 16),
    "query_redacted": AttrSpec("kb.query_redacted", _STR, 2000),
    "standalone_query_redacted": AttrSpec("kb.standalone_query_redacted", _STR, 2000),
    "config_hash": AttrSpec("kb.config_hash", _STR, 64),
    "prompts_used": AttrSpec("kb.prompts_used", _JSON, 2000),
    "models": AttrSpec("kb.models", _JSON, 2000),
    "stage_ms": AttrSpec("kb.stage_ms", _JSON, 2000),
    "retrieval": AttrSpec("kb.retrieval", _JSON, 32768),
    "guard": AttrSpec("kb.guard", _JSON, 8192),
    "tokens_in": AttrSpec("kb.tokens_in", _INT),
    "tokens_out": AttrSpec("kb.tokens_out", _INT),
    "cost_usd": AttrSpec("kb.cost_usd", _FLOAT),
    "pricing_version": AttrSpec("kb.pricing_version", _STR, 32),
    "latency_ms": AttrSpec("kb.latency_ms", _FLOAT),
    "ttft_ms": AttrSpec("kb.ttft_ms", _FLOAT),
    # stage
    "stage": AttrSpec("kb.stage", _STR, 32),
    "prompt_name": AttrSpec("kb.prompt.name", _STR, 64),
    "prompt_version": AttrSpec("kb.prompt.version", _STR, 32),
    "prompt_sha256": AttrSpec("kb.prompt.sha256", _STR, 64),
    "candidates": AttrSpec("kb.retrieval.candidates", _INT),
    "in_context": AttrSpec("kb.retrieval.in_context", _INT),
    "dropped": AttrSpec("kb.retrieval.dropped", _INT),
    "context_tokens": AttrSpec("kb.context.tokens", _INT),
    "reranker": AttrSpec("kb.reranker", _STR, 128),
    "guard_action": AttrSpec("kb.guard.action", _STR, 32),
    "guard_reason_codes": AttrSpec("kb.guard.reason_codes", _JSON, 1000),
    "guard_rule_ids": AttrSpec("kb.guard.rule_ids", _JSON, 1000),
    "entities": AttrSpec("kb.guard.entities", _INT),
    "context_text": AttrSpec("kb.context.text", _STR, 4000),  # TRACE_CAPTURE_CONTEXT_TEXT only
    # model calls
    "purpose": AttrSpec("kb.purpose", _STR, 16),
    "model": AttrSpec("gen_ai.request.model", _STR, 128),
    "input_tokens": AttrSpec("gen_ai.usage.input_tokens", _INT),
    "output_tokens": AttrSpec("gen_ai.usage.output_tokens", _INT),
    "tokens_estimated": AttrSpec("kb.tokens_estimated", _BOOL),
    "retry_count": AttrSpec("kb.retry_count", _INT),
    "fallback": AttrSpec("kb.fallback", _BOOL),
    "degraded": AttrSpec("kb.degraded", _BOOL),
    "cache_hit": AttrSpec("kb.cache_hit", _BOOL),
    "streamed": AttrSpec("kb.streamed", _BOOL),
    "texts": AttrSpec("kb.embed.texts", _INT),
    "items": AttrSpec("kb.rerank.items", _INT),
    "priced": AttrSpec("kb.priced", _BOOL),
    # ingestion
    "chunks": AttrSpec("kb.ingest.chunks", _INT),
    "pages": AttrSpec("kb.ingest.pages", _INT),
    "blocks": AttrSpec("kb.ingest.blocks", _INT),
    "ingest_status": AttrSpec("kb.ingest.status", _STR, 32),
}

_SENSITIVE_RE = re.compile(
    r"kbcanary-[0-9a-f]{6,}|Bearer\s+[A-Za-z0-9._~+/=-]{8,}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
)

_strict = False


def set_strict(strict: bool) -> None:
    """Tests turn this on so an attribute or span name outside the allowlists raises."""
    global _strict
    _strict = strict


class TraceAllowlistError(ValueError):
    """Raised in strict mode for an unknown span name or attribute key."""


# ---------------------------------------------------------------------------------------------
# Runtime: one per app, installed at startup; absent means every helper is a no-op.
# ---------------------------------------------------------------------------------------------


@dataclass
class _Counts:
    llm: int = 0
    embed: int = 0
    rerank: int = 0


class _CountingExporter(SpanExporter):
    """Wraps an exporter: counts failures, tracks the in-flight span count, never raises."""

    def __init__(self, inner: SpanExporter, owner: "ExportQueue") -> None:
        self._inner = inner
        self._owner = owner

    def export(self, spans: Any) -> SpanExportResult:
        try:
            result = self._inner.export(spans)
        except Exception as exc:  # exporter bugs must not reach the worker thread
            logger.warning("trace export raised %s", type(exc).__name__)
            result = SpanExportResult.FAILURE
        self._owner.release(len(spans))
        if result is not SpanExportResult.SUCCESS:
            _metrics.inc("trace_export_failures")
            logger.warning("trace export failed spans=%d", len(spans))
        return result

    def shutdown(self) -> None:
        try:
            self._inner.shutdown()
        except Exception:
            logger.warning("trace exporter shutdown failed")

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


class ExportQueue(SpanProcessor):
    """Bounded hand-off to a BatchSpanProcessor: when full, the span is dropped and counted."""

    def __init__(self, exporter: SpanExporter, max_queue: int, timeout_seconds: float) -> None:
        import threading

        self._max = max_queue
        self._pending = 0
        self._lock = threading.Lock()
        self._batch = BatchSpanProcessor(
            _CountingExporter(exporter, self),
            max_queue_size=max(max_queue, 1),
            max_export_batch_size=min(512, max(max_queue, 1)),
            schedule_delay_millis=2000,
            export_timeout_millis=int(timeout_seconds * 1000),
        )

    def release(self, n: int) -> None:
        with self._lock:
            self._pending = max(0, self._pending - n)

    def on_start(self, span: Span, parent_context: Any = None) -> None:
        return None

    def on_end(self, span: ReadableSpan) -> None:
        with self._lock:
            if self._pending >= self._max:
                full = True
            else:
                full = False
                self._pending += 1
        if full:
            _metrics.inc("trace_queue_dropped")
            logger.warning("trace queue full, span dropped")
            return
        try:
            self._batch.on_end(span)
        except Exception:
            self.release(1)
            _metrics.inc("trace_export_failures")

    def shutdown(self) -> None:
        self._batch.shutdown()  # type: ignore[no-untyped-call]

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._batch.force_flush(timeout_millis)


class TraceContextProcessor(SpanProcessor):
    """Copies the trace-level attributes (request id, hub id, user hash) onto every span.

    Langfuse reads user and trace metadata from each span, so they are set at span start from the
    current request's state rather than passed at every call site.
    """

    def on_start(self, span: Span, parent_context: Any = None) -> None:
        state = _STATE.get()
        if state is None:
            return
        try:
            span.set_attribute("kb.request_id", state.request_id)
            span.set_attribute("langfuse.trace.metadata.request_id", state.request_id)
            if state.hub_id:
                span.set_attribute("kb.hub_id", state.hub_id)
                span.set_attribute("langfuse.trace.metadata.hub_id", state.hub_id)
            if state.user_hash:
                span.set_attribute("user.id", state.user_hash)
        except Exception:
            _metrics.inc("trace_internal_errors")

    def on_end(self, span: ReadableSpan) -> None:
        return None

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


def parse_otlp_headers(raw: str) -> dict[str, str]:
    """Parse ``k=v,k2=v2`` (values may be percent-encoded, may contain spaces and '=')."""
    headers: dict[str, str] = {}
    for part in raw.split(","):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        if key.strip():
            headers[key.strip()] = unquote(value.strip())
    return headers


def otlp_traces_url(endpoint: str) -> str:
    """The OTLP/HTTP traces URL for a base endpoint (Langfuse: .../api/public/otel)."""
    base = endpoint.rstrip("/")
    return base if base.endswith("/v1/traces") else f"{base}/v1/traces"


class Telemetry:
    """The tracer provider, its processors, the salt and the pricing table for one app."""

    def __init__(
        self,
        *,
        enabled: bool,
        hash_salt: str,
        pricing: PricingTable,
        capture_context_text: bool = False,
        extra_processors: tuple[SpanProcessor, ...] = (),
        exporter: SpanExporter | None = None,
        settings: Settings | None = None,
        sync_export: bool = False,
    ) -> None:
        self.enabled = enabled
        self._salt = hash_salt.encode("utf-8")
        self.pricing = pricing
        self.capture_context_text = capture_context_text
        self.config_hash: str | None = None
        self.counts = _Counts()
        self.provider = TracerProvider(
            resource=Resource.create(
                {"service.name": settings.OTEL_SERVICE_NAME if settings else "knowledgehubris"}
            )
        )
        self.provider.add_span_processor(TraceContextProcessor())
        for processor in extra_processors:
            self.provider.add_span_processor(processor)
        self._export_queue: ExportQueue | None = None
        if exporter is not None:
            if sync_export:
                self.provider.add_span_processor(SimpleSpanProcessor(exporter))
            else:
                self._export_queue = ExportQueue(
                    exporter,
                    settings.TRACE_QUEUE_MAX if settings else 1000,
                    settings.TRACE_EXPORT_TIMEOUT_SECONDS if settings else 5.0,
                )
                self.provider.add_span_processor(self._export_queue)
        self.tracer = self.provider.get_tracer("kb")

    @classmethod
    def from_settings(cls, settings: Settings, pricing: PricingTable) -> "Telemetry":
        """Build from Settings; the OTLP exporter exists only when TRACE_EXPORT=otlp."""
        exporter: SpanExporter | None = None
        if settings.TRACING_ENABLED and settings.TRACE_EXPORT == "otlp":
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            exporter = OTLPSpanExporter(
                endpoint=otlp_traces_url(settings.OTEL_EXPORTER_OTLP_ENDPOINT),
                headers=parse_otlp_headers(settings.OTEL_EXPORTER_OTLP_HEADERS),
                timeout=int(settings.TRACE_EXPORT_TIMEOUT_SECONDS),
            )
        return cls(
            enabled=settings.TRACING_ENABLED,
            hash_salt=settings.TRACE_HASH_SALT or "local-dev-salt",
            pricing=pricing,
            capture_context_text=settings.TRACE_CAPTURE_CONTEXT_TEXT,
            exporter=exporter,
            settings=settings,
        )

    def user_hash(self, user_id: str) -> str:
        """HMAC-SHA256(salt, user_id) cut to 16 hex characters; raw IDs never reach a span."""
        return hmac.new(self._salt, user_id.encode("utf-8"), hashlib.sha256).hexdigest()[:16]

    def force_flush(self, timeout_ms: int = 5000) -> None:
        try:
            self.provider.force_flush(timeout_ms)
        except Exception:
            logger.warning("trace flush failed")

    def shutdown(self) -> None:
        try:
            self.provider.shutdown()
        except Exception:
            logger.warning("trace shutdown failed")


_runtime: Telemetry | None = None


def install(runtime: Telemetry | None) -> None:
    """Make ``runtime`` the process's telemetry (None switches tracing off)."""
    global _runtime
    _runtime = runtime


def runtime() -> Telemetry | None:
    """The installed telemetry, or None."""
    return _runtime


def trace_id_for(request_id: str) -> int:
    """A 128-bit OTel trace ID: the UUID itself for a server-made request ID, else a hash."""
    try:
        return UUID(request_id).int or 1
    except ValueError:
        return int.from_bytes(hashlib.sha256(request_id.encode("utf-8")).digest()[:16], "big") or 1


# ---------------------------------------------------------------------------------------------
# Per-request state
# ---------------------------------------------------------------------------------------------


@dataclass
class TraceState:
    """What one request has learned so far; copied onto the root span when it ends."""

    request_id: str
    route: str
    method: str
    hub_id: str
    user_hash: str
    started: float = field(default_factory=time.perf_counter)
    root: Any = None
    root_ctx: Any = None
    outcome: str | None = None
    status_code: int | None = None
    refusal_reason: str | None = None
    guardrail_action: str | None = None
    error_code: str | None = None
    conversation_id: str | None = None
    message_id: str | None = None
    stream_mode: str | None = None
    cache_hit: bool | None = None
    query_redacted: str | None = None
    standalone_query_redacted: str | None = None
    config_hash: str | None = None
    prompts: dict[str, str] = field(default_factory=dict)
    prompt_hashes: dict[str, str] = field(default_factory=dict)
    models: dict[str, str] = field(default_factory=dict)
    tokens_in: int = 0
    tokens_out: int = 0
    cost: Decimal = Decimal(0)
    unpriced: bool = False
    pricing_version: str | None = None
    stage_ms: dict[str, float] = field(default_factory=dict)
    ttft_ms: float | None = None
    retrieval: str | None = None
    guard: list[dict[str, Any]] = field(default_factory=list)
    deferred: bool = False
    finished: bool = False


_STATE: contextvars.ContextVar[TraceState | None] = contextvars.ContextVar(
    "kb_trace_state", default=None
)
_PARENT: contextvars.ContextVar[Any] = contextvars.ContextVar("kb_trace_parent", default=None)

_NOTE_FIELDS = frozenset(
    (
        "outcome",
        "status_code",
        "refusal_reason",
        "guardrail_action",
        "error_code",
        "conversation_id",
        "message_id",
        "stream_mode",
        "cache_hit",
        "query_redacted",
        "standalone_query_redacted",
        "config_hash",
    )
)


def current_state() -> TraceState | None:
    """The current request's state, or None outside a traced request."""
    return _STATE.get()


def note(**fields: object) -> None:
    """Record request-level facts (outcome, refusal reason, redacted queries, IDs) on the state."""
    state = _STATE.get()
    if state is None or _runtime is None:
        return
    try:
        for key, value in fields.items():
            if key not in _NOTE_FIELDS:
                _reject(key)
                continue
            if value is not None:
                setattr(state, key, _safe_value(key, value))
    except TraceAllowlistError:
        raise
    except Exception as exc:
        _internal_error("note", exc)


_CURRENT_PROMPT: contextvars.ContextVar[tuple[str, str, str] | None] = contextvars.ContextVar(
    "kb_current_prompt", default=None
)


def note_prompt(name: str, version: str, sha256: str = "") -> None:
    """Record that a prompt (name, version, file hash) was used by this request.

    The most recent prompt also labels the model call that follows (``llm.call`` carries its
    name, version and hash).
    """
    state = _STATE.get()
    if state is None or _runtime is None:
        return
    key = str(name)[:64]
    state.prompts[key] = str(version)[:32]
    state.prompt_hashes[key] = str(sha256)[:64]
    _CURRENT_PROMPT.set((key, str(version)[:32], str(sha256)[:64]))


def mark_first_token() -> None:
    """Record time to first token once (streaming)."""
    state = _STATE.get()
    if state is not None and state.ttft_ms is None:
        state.ttft_ms = (time.perf_counter() - state.started) * 1000.0


def _reject(key: str) -> None:
    _metrics.inc("trace_attr_dropped")
    if _strict:
        raise TraceAllowlistError(f"attribute or field {key!r} is not in the trace allowlist")


def _internal_error(where: str, exc: BaseException) -> None:
    _metrics.inc("trace_internal_errors")
    logger.warning("tracing helper %s failed: %s", where, type(exc).__name__)


def _safe_value(key: str, value: object) -> Any:
    spec = ATTRIBUTES.get(key)
    if isinstance(value, str):
        cap = spec.cap if spec and spec.cap else 2000
        return _SENSITIVE_RE.sub("[redacted]", value)[:cap]
    return value


def _coerce(spec: AttrSpec, value: object) -> Any:
    if spec.kind == _STR:
        return _SENSITIVE_RE.sub("[redacted]", str(value))[: spec.cap or 2000]
    if spec.kind == _INT:
        return int(value)  # type: ignore[call-overload]
    if spec.kind == _FLOAT:
        return float(value)  # type: ignore[arg-type]
    if spec.kind == _BOOL:
        return bool(value)
    if spec.kind == _JSON:
        text = json.dumps(value, separators=(",", ":"), default=str)
        text = _SENSITIVE_RE.sub("[redacted]", text)
        if spec.cap and len(text) > spec.cap:
            return json.dumps({"truncated": True, "bytes": len(text)})
        return text
    raise TypeError(spec.kind)


class SpanHandle:
    """What ``span()`` yields: set allowed attributes, or mark the span as failed."""

    __slots__ = ("_span", "name")

    def __init__(self, otel_span: Any, name: str) -> None:
        self._span = otel_span
        self.name = name

    def set(self, **attrs: object) -> None:
        """Set allowlisted attributes; unknown keys are dropped, counted and (strict) raise."""
        if self._span is None:
            return
        for key, value in attrs.items():
            spec = ATTRIBUTES.get(key)
            if spec is None or (key == "context_text" and not _capture_context_text()):
                _reject(key)
                continue
            if value is None:
                continue
            try:
                self._span.set_attribute(spec.key, _coerce(spec, value))
            except Exception as exc:
                _internal_error("set", exc)


_NOOP = SpanHandle(None, "")


def _capture_context_text() -> bool:
    return bool(_runtime and _runtime.capture_context_text)


def set_attrs(**attrs: object) -> None:
    """Set allowlisted attributes on the innermost open span of this request."""
    handle = _CURRENT_HANDLE.get()
    if handle is not None:
        handle.set(**attrs)


_CHILD_MS: contextvars.ContextVar[list[float] | None] = contextvars.ContextVar(
    "kb_trace_child_ms", default=None
)
_CURRENT_HANDLE: contextvars.ContextVar[SpanHandle | None] = contextvars.ContextVar(
    "kb_trace_handle", default=None
)


@contextmanager
def span(name: str, **attrs: object) -> Iterator[SpanHandle]:
    """Open a child span of the current request; a no-op when tracing is off or unknown.

    Stage spans (``STAGES``) also feed the per-request stage timings and the stage histogram.
    Exceptions pass through untouched after the span is marked failed (type name only).
    """
    rt = _runtime
    state = _STATE.get()
    if rt is None or not rt.enabled or state is None or state.root_ctx is None:
        yield _NOOP
        return
    if name not in SPAN_NAMES:
        _reject(name)
        yield _NOOP
        return
    try:
        parent = _PARENT.get() or state.root_ctx
        otel_span = rt.tracer.start_span(name, context=parent)
        handle = SpanHandle(otel_span, name)
        ctx = otel_trace.set_span_in_context(otel_span)
        parent_token = _PARENT.set(ctx)
        handle_token = _CURRENT_HANDLE.set(handle)
        if name in STAGES:
            handle.set(stage=name)
        handle.set(**attrs)
    except TraceAllowlistError:
        raise
    except Exception as exc:
        _internal_error("span", exc)
        yield _NOOP
        return
    started = time.perf_counter()
    # A stage's time excludes the stages nested inside it, so the stage timings add up to
    # (at most) the request's total.
    children: list[float] | None = None
    parent_children = _CHILD_MS.get()
    child_token = None
    if name in STAGES:
        children = [0.0]
        child_token = _CHILD_MS.set(children)
    try:
        yield handle
    except BaseException as exc:
        try:
            otel_span.set_status(Status(StatusCode.ERROR))
            otel_span.set_attribute("kb.error_code", type(exc).__name__[:64])
        except Exception as inner:
            _internal_error("span-error", inner)
        raise
    finally:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        try:
            if children is not None:
                own_ms = max(0.0, elapsed_ms - children[0])
                state.stage_ms[name] = state.stage_ms.get(name, 0.0) + own_ms
                _metrics.observe_stage(name, own_ms / 1000.0)
                if parent_children is not None:
                    parent_children[0] += elapsed_ms
            otel_span.end()
        except Exception as inner:
            _internal_error("span-end", inner)
        resets: list[tuple[contextvars.ContextVar[Any], Any]] = [
            (_PARENT, parent_token),
            (_CURRENT_HANDLE, handle_token),
        ]
        if child_token is not None:
            resets.append((_CHILD_MS, child_token))
        for var, token in resets:
            try:
                var.reset(token)
            except ValueError:
                pass  # resumed in another context (async generator); the value is simply stale


# ---------------------------------------------------------------------------------------------
# Model calls (used by llm/client.py and the embedder/reranker decorators only)
# ---------------------------------------------------------------------------------------------


class CallRecorder:
    """Handed to the code inside a model-call span; ``finish`` records tokens and cost."""

    def __init__(self, handle: SpanHandle, purpose: str, model: str, kind: str) -> None:
        self._handle = handle
        self.purpose = purpose
        self.model = model
        self.kind = kind
        self.started = time.perf_counter()
        self.ttft_ms: float | None = None
        self.done = False
        self.retries = 0
        self.fallback = False

    def served_by(self, model: str, *, fallback: bool, retries: int) -> None:
        """Record which model actually answered, whether it was the fallback, and the retries.

        Called by the resilient client before ``finish``; the span's model, the cost and the
        call counters then describe the model that really ran (D-149).
        """
        self.model = model
        self.fallback = fallback
        self.retries = retries
        self._handle.set(model=model)

    def first_token(self) -> None:
        """Record time to first token once."""
        if self.ttft_ms is None:
            self.ttft_ms = (time.perf_counter() - self.started) * 1000.0
            self._handle.set(ttft_ms=self.ttft_ms)

    def finish(self, *, tokens_in: int, tokens_out: int, estimated: bool = False) -> None:
        """Record usage, cost and the call counters. Call once, after the call succeeded."""
        if self.done:
            return
        self.done = True
        rt = _runtime
        try:
            cost: Decimal | None = None
            priced = False
            if self.kind != "rerank" and rt is not None:
                cost = rt.pricing.cost(self.model, self.kind, tokens_in, tokens_out)
                priced = cost is not None
                if not priced:
                    rt.pricing.note_unpriced(self.model)
            self._handle.set(
                input_tokens=tokens_in,
                output_tokens=tokens_out,
                tokens_estimated=estimated or None,
                retry_count=self.retries,
                fallback=True if self.fallback else None,
            )
            if self.kind != "rerank":
                self._handle.set(priced=priced)
                self._handle.set(cost_usd=None if cost is None else float(cost))
            _metrics.record_call(
                self.purpose,
                self.model,
                "ok",
                tokens_in,
                tokens_out,
                cost,
                unpriced=(not priced and self.kind != "rerank"),
            )
            state = _STATE.get()
            if state is not None and self.purpose in REQUEST_PURPOSES:
                state.tokens_in += tokens_in
                state.tokens_out += tokens_out
                state.models.setdefault(self.purpose, self.model[:128])
                if self.kind != "rerank":
                    if cost is None:
                        state.unpriced = True
                    else:
                        state.cost += cost
                    if rt is not None:
                        state.pricing_version = rt.pricing.version
        except Exception as exc:
            _internal_error("call-finish", exc)


@contextmanager
def model_call(
    kind: Literal["llm", "embed", "rerank"], purpose: str, model: str, **attrs: object
) -> Iterator[CallRecorder]:
    """One ``llm.call`` / ``embed.call`` / ``rerank.call`` span with metrics and counters."""
    rt = _runtime
    name = f"{kind}.call"
    pricing_kind = "embedding" if kind == "embed" else kind
    with span(name, purpose=purpose, model=model, **attrs) as handle:
        recorder = CallRecorder(handle, purpose, model, pricing_kind)
        current = _CURRENT_PROMPT.get()
        if kind == "llm" and current is not None:
            handle.set(prompt_name=current[0], prompt_version=current[1], prompt_sha256=current[2])
        if rt is not None:
            if kind == "llm":
                rt.counts.llm += 1
            elif kind == "embed":
                rt.counts.embed += 1
            else:
                rt.counts.rerank += 1
        try:
            yield recorder
        except BaseException as exc:
            outcome = (
                "cancelled" if isinstance(exc, (GeneratorExit, KeyboardInterrupt)) else "error"
            )
            if exc.__class__.__name__ == "CancelledError":
                outcome = "cancelled"
            if not recorder.done:
                _metrics.record_call(purpose, model, outcome, 0, 0, None, unpriced=False)
                recorder.done = True
            raise
        finally:
            if not recorder.done:
                _metrics.record_call(purpose, model, "error", 0, 0, None, unpriced=False)
                recorder.done = True


# ---------------------------------------------------------------------------------------------
# Guard decisions and retrieval tables
# ---------------------------------------------------------------------------------------------


def record_guard(
    stage: str,
    action: str,
    *,
    reason_codes: tuple[str, ...] | list[str] = (),
    rule_ids: tuple[str, ...] | list[str] = (),
    latency_ms: float = 0.0,
    entities: int = 0,
) -> None:
    """Record one guard decision: reason codes and rule IDs for operators, never text."""
    state = _STATE.get()
    _metrics.guard_decision(stage, action)
    if state is None or _runtime is None:
        return
    try:
        state.guard.append(
            {
                "stage": stage[:32],
                "action": action[:32],
                "reason_codes": [str(c)[:64] for c in reason_codes][:20],
                "rule_ids": [str(r)[:32] for r in rule_ids][:20],
                "latency_ms": round(float(latency_ms), 2),
                "entities": int(entities),
            }
        )
        set_attrs(
            guard_action=action,
            guard_reason_codes=list(reason_codes)[:20],
            guard_rule_ids=list(rule_ids)[:20],
            entities=entities,
        )
    except TraceAllowlistError:
        raise
    except Exception as exc:
        _internal_error("record_guard", exc)


def record_guard_error(stage: str) -> None:
    """Count a guard stage that raised (the request fails closed elsewhere)."""
    _metrics.guard_error(stage)


def record_retrieval(
    candidates: list[Any], context_ids: set[str], dropped: list[dict[str, Any]]
) -> None:
    """Store the per-candidate table: IDs, ranks, scores and whether each entered the context."""
    state = _STATE.get()
    if state is None or _runtime is None:
        return
    try:
        reasons = {str(d.get("chunk_id")): str(d.get("reason", ""))[:32] for d in dropped}
        rows = []
        for c in candidates:
            cid = str(c.chunk_id)
            rows.append(
                {
                    "chunk_id": cid,
                    "document_id": str(c.document_id),
                    "vector_rank": getattr(c, "vector_rank", None),
                    "fts_rank": getattr(c, "fts_rank", None),
                    "fused_score": _num(getattr(c, "fused_score", None)),
                    "rerank_score": _num(getattr(c, "rerank_score", None)),
                    "final_score": _num(getattr(c, "final_score", None)),
                    "in_context": cid in context_ids,
                    "dropped_reason": reasons.get(cid),
                }
            )
        spec = ATTRIBUTES["retrieval"]
        text = json.dumps(rows, separators=(",", ":"))
        if len(text) > spec.cap:
            rows = rows[:50]
        state.retrieval = json.dumps(rows, separators=(",", ":"))
    except Exception as exc:
        _internal_error("record_retrieval", exc)


def _num(value: object) -> float | None:
    return None if value is None else round(float(value), 6)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------------------------
# The request root
# ---------------------------------------------------------------------------------------------


class RequestTrace:
    """The root ``kb.request`` span of one request. Start it, then ``finish`` it exactly once."""

    def __init__(self, state: TraceState | None) -> None:
        self.state = state
        self._token: contextvars.Token[TraceState | None] | None = None

    @classmethod
    def start(
        cls,
        *,
        request_id: str,
        route: str,
        method: str,
        hub_id: str,
        user_id: str,
        stream_mode: str | None = None,
    ) -> "RequestTrace":
        """Open the root span and make this request's state current. Never raises."""
        rt = _runtime
        if rt is None or not rt.enabled:
            return cls(None)
        try:
            state = TraceState(
                request_id=request_id[:64],
                route=route[:128],
                method=method[:16],
                hub_id=hub_id[:64],
                user_hash=rt.user_hash(user_id),
                stream_mode=stream_mode,
                config_hash=rt.config_hash,
            )
            context = otel_trace.set_span_in_context(
                otel_trace.NonRecordingSpan(
                    otel_trace.SpanContext(
                        trace_id=trace_id_for(request_id),
                        span_id=0x1,
                        is_remote=True,
                        trace_flags=otel_trace.TraceFlags(otel_trace.TraceFlags.SAMPLED),
                    )
                )
            )
            token = _STATE.set(state)
            inst = cls(state)
            inst._token = token
            root = rt.tracer.start_span(ROOT_SPAN, context=context)
            state.root = root
            state.root_ctx = otel_trace.set_span_in_context(root)
            return inst
        except Exception as exc:
            _internal_error("request-start", exc)
            return cls(None)

    def activate(self) -> None:
        """Make this request's state current in the calling context (a stream generator)."""
        if self.state is not None:
            _STATE.set(self.state)

    def finish(self, *, exc: BaseException | None = None, status_code: int | None = None) -> None:
        """Classify the outcome, copy the state onto the root span and end it. Never raises."""
        state = self.state
        if state is None or state.finished:
            return
        state.finished = True
        try:
            _finalize(state, exc, status_code)
        except Exception as inner:
            _internal_error("request-finish", inner)
        finally:
            if self._token is not None:
                try:
                    _STATE.reset(self._token)
                except ValueError:
                    pass


def _classify(state: TraceState, exc: BaseException | None) -> str:
    if state.outcome:
        return state.outcome
    if exc is not None:
        if (
            isinstance(exc, (GeneratorExit, KeyboardInterrupt))
            or exc.__class__.__name__ == "CancelledError"
        ):
            return "cancelled"
        return "error"
    return "answered"


def _finalize(state: TraceState, exc: BaseException | None, status_code: int | None) -> None:
    outcome = _classify(state, exc)
    state.outcome = outcome
    status_code = (
        state.status_code
        or status_code
        or getattr(exc, "status_code", None)
        or (500 if exc else 200)
    )
    state.status_code = status_code
    if exc is not None and state.error_code is None and outcome == "error":
        code = getattr(exc, "code", None)
        state.error_code = str(getattr(code, "value", code) or type(exc).__name__)[:64]
    latency_ms = (time.perf_counter() - state.started) * 1000.0
    root = state.root
    handle = SpanHandle(root, ROOT_SPAN)
    handle.set(
        route=state.route,
        method=state.method,
        outcome=outcome,
        status_code=state.status_code,
        refusal_reason=state.refusal_reason,
        guardrail_action=state.guardrail_action,
        error_code=state.error_code,
        conversation_id=state.conversation_id,
        message_id=state.message_id,
        stream_mode=state.stream_mode,
        cache_hit=state.cache_hit,
        query_redacted=state.query_redacted,
        standalone_query_redacted=state.standalone_query_redacted,
        config_hash=state.config_hash,
        prompts_used=[
            {"name": n, "version": v, "sha256": state.prompt_hashes.get(n, "")}
            for n, v in sorted(state.prompts.items())
        ]
        or None,
        models=state.models or None,
        tokens_in=state.tokens_in,
        tokens_out=state.tokens_out,
        cost_usd=None if state.unpriced else float(state.cost),
        pricing_version=state.pricing_version,
        latency_ms=round(latency_ms, 2),
        ttft_ms=None if state.ttft_ms is None else round(state.ttft_ms, 2),
        stage_ms={k: round(v, 2) for k, v in state.stage_ms.items()} or None,
        retrieval=json.loads(state.retrieval) if state.retrieval else None,
        guard=state.guard or None,
    )
    if outcome == "error":
        root.set_status(Status(StatusCode.ERROR))
    root.end()
    _metrics.request_finished(
        state.route,
        outcome,
        state.refusal_reason,
        state.prompts.get("answer"),
        prompt_name="answer",
    )
    if state.ttft_ms is not None:
        _metrics.observe_ttft(state.stream_mode or "none", state.ttft_ms / 1000.0)
