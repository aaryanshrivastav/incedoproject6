"""Fault-injection doubles for resilience tests (7.2, D-151). Active only when APP_ENV=test.

``FaultyLLM``, ``FaultyEmbedder`` and ``FaultyReranker`` wrap a real or fake model and fail on a
schedule. The schedule is deterministic: a fixed ``script`` of faults consumed one per call, then a
``default``, and optionally seeded random ``rates``. They exist so every fault class can be tried
on every purpose without a flaky network, and so the retry, fallback, breaker and 503 paths can be
watched in the logs and ``/metrics`` of a running test-mode app (``FAULT_INJECTION``).

The app factory wraps its models only when ``FAULT_INJECTION`` is set, and settings refuse that
variable unless ``APP_ENV`` is ``test``, so a production process cannot inject faults.
"""

import asyncio
import json
import random
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from kb.domain.protocols import (
    EmbedderProtocol,
    LLMOverloadedError,
    LLMProtocol,
    LLMRejectedError,
    LLMResponse,
    LLMTimeoutError,
    LLMUnavailableError,
    RerankerProtocol,
    ScoredCandidate,
    TokenUsage,
)

# ok: pass through. latency: wait, then pass through. hang: never answers (a limit must end it).
# timeout, connection, overloaded, server_error, rejected: raise that failure.
# malformed: an LLM answers with text that is not JSON.
# slow_stream: an LLM stream pauses between chunks. mid_stream: an LLM stream fails after one chunk.
FAULTS = (
    "ok",
    "latency",
    "hang",
    "timeout",
    "connection",
    "overloaded",
    "server_error",
    "rejected",
    "malformed",
    "slow_stream",
    "mid_stream",
)
MALFORMED_TEXT = "this is not json {"

Sleep = Callable[[float], Awaitable[None]]


@dataclass
class FaultPlan:
    """When and how a wrapped model fails.

    Attributes:
        script: Faults consumed one per call, in order.
        default: The fault once the script is used up.
        rates: Optional ``{fault: probability}`` drawn from a ``seed``-ed generator after the
            script; the first fault whose cumulative probability covers the draw wins.
        latency_seconds: How long ``latency`` waits and how long ``slow_stream`` pauses per chunk.
        mid_stream_after: How many text chunks a ``mid_stream`` stream yields before it fails.
        seed: Seed of the random generator (same seed, same sequence).
    """

    script: list[str] = field(default_factory=list)
    default: str = "ok"
    rates: dict[str, float] = field(default_factory=dict)
    latency_seconds: float = 0.0
    mid_stream_after: int = 1
    seed: int = 0

    def __post_init__(self) -> None:
        for fault in [*self.script, self.default, *self.rates]:
            if fault not in FAULTS:
                raise ValueError(f"unknown fault {fault!r}; use one of {', '.join(FAULTS)}")


class _Schedule:
    def __init__(self, plan: FaultPlan, sleep: Sleep) -> None:
        self.plan = plan
        self.sleep = sleep
        self.calls = 0
        self._rng = random.Random(plan.seed)
        self._script = list(plan.script)

    def next_fault(self) -> str:
        self.calls += 1
        if self._script:
            return self._script.pop(0)
        if self.plan.rates:
            draw = self._rng.random()
            total = 0.0
            for fault, probability in self.plan.rates.items():
                total += probability
                if draw < total:
                    return fault
        return self.plan.default

    async def before(self, fault: str) -> None:
        """Wait or raise for the faults that act before the wrapped call."""
        if fault == "latency":
            await self.sleep(self.plan.latency_seconds)
        elif fault == "hang":
            await self.sleep(3600.0)
        elif fault == "timeout":
            raise LLMTimeoutError("injected timeout")
        elif fault == "connection":
            raise LLMUnavailableError("injected connection error")
        elif fault == "overloaded":
            raise LLMOverloadedError("injected HTTP 429")
        elif fault == "server_error":
            raise LLMUnavailableError("injected HTTP 500")
        elif fault == "rejected":
            raise LLMRejectedError("injected HTTP 400")


class FaultyLLM:
    """An ``LLMProtocol`` that fails on a schedule and otherwise forwards to ``inner``."""

    def __init__(
        self, inner: LLMProtocol, plan: FaultPlan, *, sleep: Sleep = asyncio.sleep
    ) -> None:
        self._inner = inner
        self._schedule = _Schedule(plan, sleep)

    @property
    def calls(self) -> int:
        """How many calls (``generate`` and ``stream``) were made."""
        return self._schedule.calls

    @property
    def model_name(self) -> str:
        """The wrapped model's name."""
        return str(getattr(self._inner, "model_name", "unknown"))

    async def health_check(self) -> bool:
        """The wrapped model's health; an adapter without one counts as healthy."""
        probe = getattr(self._inner, "health_check", None)
        return True if probe is None else bool(await probe())

    async def generate(self, prompt: str, **kwargs: Any) -> LLMResponse:
        """Fail, wait or forward according to the schedule."""
        fault = self._schedule.next_fault()
        await self._schedule.before(fault)
        if fault == "malformed":
            return LLMResponse(content=MALFORMED_TEXT, usage=TokenUsage(), model=self.model_name)
        return await self._inner.generate(prompt, **kwargs)

    async def stream(self, prompt: str, **kwargs: Any) -> AsyncIterator[str | TokenUsage]:
        """Stream with the scheduled fault: fail first, pause between chunks, or die mid-way."""
        fault = self._schedule.next_fault()
        await self._schedule.before(fault)
        if fault == "malformed":
            yield MALFORMED_TEXT
            return
        count = 0
        async for chunk in self._inner.stream(prompt, **kwargs):
            if fault == "slow_stream" and isinstance(chunk, str):
                await self._schedule.sleep(self._schedule.plan.latency_seconds)
            yield chunk
            if isinstance(chunk, str):
                count += 1
            if fault == "mid_stream" and count >= self._schedule.plan.mid_stream_after:
                raise LLMUnavailableError("injected mid-stream failure")


class FaultyEmbedder:
    """An ``EmbedderProtocol`` that fails on a schedule (``embed_query`` and ``embed``)."""

    def __init__(
        self, inner: EmbedderProtocol, plan: FaultPlan, *, sleep: Sleep = asyncio.sleep
    ) -> None:
        self._inner = inner
        self._schedule = _Schedule(plan, sleep)

    @property
    def calls(self) -> int:
        """How many embedding calls were made."""
        return self._schedule.calls

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    @property
    def dimension(self) -> int:
        """The wrapped embedder's vector size."""
        return self._inner.dimension

    @property
    def model_name(self) -> str:
        """The wrapped embedder's name."""
        return str(getattr(self._inner, "model_name", "unknown"))

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Fail, wait or forward according to the schedule."""
        await self._schedule.before(self._schedule.next_fault())
        return await self._inner.embed(texts)

    async def embed_query(self, text: str) -> list[float]:
        """Fail, wait or forward according to the schedule."""
        await self._schedule.before(self._schedule.next_fault())
        return await self._inner.embed_query(text)


class FaultyReranker:
    """A ``RerankerProtocol`` that fails on a schedule."""

    def __init__(
        self, inner: RerankerProtocol, plan: FaultPlan, *, sleep: Sleep = asyncio.sleep
    ) -> None:
        self._inner = inner
        self._schedule = _Schedule(plan, sleep)

    @property
    def calls(self) -> int:
        """How many rerank calls were made."""
        return self._schedule.calls

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    @property
    def model_name(self) -> str:
        """The wrapped reranker's name."""
        return str(getattr(self._inner, "model_name", "unknown"))

    async def rerank(self, query: str, candidates: list[str]) -> list[ScoredCandidate]:
        """Fail, wait or forward according to the schedule."""
        await self._schedule.before(self._schedule.next_fault())
        return await self._inner.rerank(query, candidates)


def parse_plans(raw: str) -> dict[str, FaultPlan]:
    """Parse ``FAULT_INJECTION``: JSON like ``{"llm": {"script": ["timeout", "ok"]}}``.

    Keys are ``llm``, ``fallback`` (the fallback model), ``embedder`` and ``reranker``; each value
    holds the ``FaultPlan`` fields.

    Raises:
        ValueError: The text is not valid JSON or names an unknown target or fault.
    """
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("FAULT_INJECTION is not valid JSON") from exc
    if not isinstance(data, dict):
        raise ValueError("FAULT_INJECTION must be a JSON object")
    plans: dict[str, FaultPlan] = {}
    for target, spec in data.items():
        if target not in ("llm", "fallback", "embedder", "reranker"):
            raise ValueError(f"FAULT_INJECTION: unknown target {target!r}")
        if not isinstance(spec, dict):
            raise ValueError(f"FAULT_INJECTION: {target!r} must be an object")
        plans[target] = FaultPlan(**spec)
    return plans
