"""Retries, request deadline, circuit breaker, fallback and a priority gate for model calls.

Phase 7.2 (D-148 to D-151). Used only by ``llm/client.py`` (I7), so every model call gets the same
treatment and nothing else imports this module.

What it does, in the order a call meets it:

1. **Gate.** At most ``LLM_MAX_CONCURRENCY`` model calls run at once in this process. Live answer
   and rewrite calls are served before guard calls, and guard calls before judge calls. A call that
   would wait behind too many others, or for too long, fails with ``ServiceBusyError`` (the API
   returns 503) instead of queueing until its own budget runs out.
2. **Breaker.** One per model and purpose. After ``LLM_BREAKER_FAILURE_THRESHOLD`` retryable
   failures inside ``LLM_BREAKER_WINDOW_SECONDS`` it opens and calls fail fast for
   ``LLM_BREAKER_COOLDOWN_SECONDS``; then a few probe calls decide whether it closes again. The
   state is per process (D-150).
3. **Attempt.** One try with the purpose's time limit, capped by the request deadline.
4. **Retry.** Only for failures a retry can fix (timeouts, overload, connection failures). Never for
   a refused request (4xx), a busy gate, or a cancellation. Full-jitter backoff, never past the
   request deadline.
5. **Fallback.** For answer and rewrite only, once the primary is out of attempts or its breaker is
   open. Guard and judge calls never fall back to a different model (D-149): a guard failure after
   its retries still blocks the request, so no retry or fallback can weaken a guard.

Streams retry only while no text has reached the caller. With ``buffer_streams`` (validated stream
mode) each attempt is collected first and released only once it has finished, so a failed attempt
never emits text and any failure can be retried.
"""

import asyncio
import heapq
import itertools
import logging
import random
import time
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Iterator, Sequence
from contextlib import AbstractAsyncContextManager, aclosing, asynccontextmanager, contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from kb.domain import degradation
from kb.domain.protocols import (
    CircuitOpenError,
    LLMError,
    LLMOverloadedError,
    LLMRejectedError,
    LLMTimeoutError,
    LLMUnavailableError,
    ServiceBusyError,
)
from kb.observability import metrics as obs_metrics

if TYPE_CHECKING:
    from kb.config import Settings

logger = logging.getLogger(__name__)

# Lower number = served first. A purpose not listed here is treated as a guard call.
PRIORITY: dict[str, int] = {"answer": 0, "rewrite": 0, "guard": 1, "judge": 2}
LIVE_PRIORITY_MAX = 1
JUDGE_PRIORITY = 2
# Only these purposes may use the fallback model (D-149).
FALLBACK_PURPOSES: frozenset[str] = frozenset(("answer", "rewrite"))

Clock = Callable[[], float]
Sleep = Callable[[float], Awaitable[None]]


# ---------------------------------------------------------------------------------------------
# Which failures are worth a retry
# ---------------------------------------------------------------------------------------------


def retry_reason(exc: BaseException) -> str | None:
    """Why a failed call may be retried (``timeout``, ``overloaded``, ``unavailable``), else None.

    None means retrying the same call cannot help: the provider refused the request (4xx), this
    service's own gate was busy, or the error is not a model failure at all.
    """
    if isinstance(exc, (LLMRejectedError, ServiceBusyError)):
        return None
    if isinstance(exc, LLMTimeoutError | TimeoutError):
        return "timeout"
    if isinstance(exc, LLMOverloadedError):
        return "overloaded"
    if isinstance(exc, LLMUnavailableError | ConnectionError):
        return "unavailable"
    return None


def backoff_delay(attempt: int, base: float, cap: float, rng: random.Random) -> float:
    """Full-jitter backoff: a random wait in [0, min(cap, base * 2 ** attempt)] (attempt from 0)."""
    return rng.uniform(0.0, min(cap, base * (2**attempt)))


# ---------------------------------------------------------------------------------------------
# Request deadline
# ---------------------------------------------------------------------------------------------

_DEADLINE: ContextVar[float | None] = ContextVar("kb_request_deadline", default=None)


@contextmanager
def request_deadline(seconds: float, clock: Clock = time.monotonic) -> Iterator[None]:
    """Bound every model call made inside the block to ``seconds`` from now in total.

    Nested use keeps the earlier of the two deadlines. A client that cancels the request cancels the
    task, which stops the attempts and backoff sleeps like any other cancellation.
    """
    new = clock() + seconds
    current = _DEADLINE.get()
    token = _DEADLINE.set(new if current is None else min(current, new))
    try:
        yield
    finally:
        _DEADLINE.reset(token)


def set_request_deadline(seconds: float, clock: Clock = time.monotonic) -> Token[float | None]:
    """Like ``request_deadline`` without a ``with`` block: returns the token to reset with.

    For a request handler whose body is already a ``try``/``finally``. Pass the token to
    ``reset_request_deadline`` in the ``finally``.
    """
    new = clock() + seconds
    current = _DEADLINE.get()
    return _DEADLINE.set(new if current is None else min(current, new))


def reset_request_deadline(token: Token[float | None]) -> None:
    """Undo ``set_request_deadline``."""
    _DEADLINE.reset(token)


def deadline_remaining(clock: Clock = time.monotonic) -> float | None:
    """Seconds left of the request deadline, or None when no deadline is set."""
    deadline = _DEADLINE.get()
    return None if deadline is None else deadline - clock()


# ---------------------------------------------------------------------------------------------
# Circuit breaker
# ---------------------------------------------------------------------------------------------


class CircuitBreaker:
    """Closed, open or half-open, for one model and purpose (per process).

    Closed: calls pass; failures inside ``window`` are counted and ``threshold`` of them open it.
    Open: ``allow`` is False until ``cooldown`` has passed. Half-open: at most ``probes`` calls are
    let through at a time; one success closes the breaker, one failure opens it again.
    """

    def __init__(
        self,
        name: str,
        *,
        threshold: int,
        window: float,
        cooldown: float,
        probes: int,
        clock: Clock = time.monotonic,
        on_state: Callable[[str], None] | None = None,
    ) -> None:
        self.name = name
        self._threshold = threshold
        self._window = window
        self._cooldown = cooldown
        self._probes = probes
        self._clock = clock
        self._on_state = on_state
        self._state = "closed"
        self._failures: deque[float] = deque()
        self._opened_at = 0.0
        self._probing = 0

    @property
    def state(self) -> str:
        """The current state; an open breaker whose cooldown has passed reads as half-open."""
        if self._state == "open" and self._clock() - self._opened_at >= self._cooldown:
            self._set("half_open")
            self._probing = 0
        return self._state

    def _set(self, state: str) -> None:
        if state == self._state:
            return
        logger.warning("circuit breaker %s: %s -> %s", self.name, self._state, state)
        self._state = state
        if self._on_state is not None:
            self._on_state(state)

    def allow(self) -> bool:
        """Whether a call may go ahead. In half-open state this reserves one probe slot."""
        state = self.state
        if state == "closed":
            return True
        if state == "half_open" and self._probing < self._probes:
            self._probing += 1
            return True
        return False

    def success(self) -> None:
        """A call succeeded: a half-open breaker closes, a closed one forgets its failures."""
        if self._state == "half_open":
            self._probing = max(0, self._probing - 1)
            self._failures.clear()
            self._set("closed")
        elif self._state == "closed":
            self._failures.clear()

    def failure(self) -> None:
        """A retryable failure: count it, and open the breaker at the threshold."""
        now = self._clock()
        if self._state == "half_open":
            self._probing = max(0, self._probing - 1)
            self._open(now)
            return
        if self._state != "closed":
            return
        self._failures.append(now)
        while self._failures and now - self._failures[0] > self._window:
            self._failures.popleft()
        if len(self._failures) >= self._threshold:
            self._open(now)

    def cancel(self) -> None:
        """A call ended with neither success nor a counted failure (cancelled, refused request)."""
        if self._state == "half_open":
            self._probing = max(0, self._probing - 1)

    def _open(self, now: float) -> None:
        self._opened_at = now
        self._failures.clear()
        self._set("open")


# ---------------------------------------------------------------------------------------------
# Priority gate
# ---------------------------------------------------------------------------------------------


class PriorityGate:
    """At most ``concurrency`` model calls run at once; waiting calls are served by priority.

    The wait queue is bounded in depth and in time, except for judge calls, which wait for an idle
    moment as long as they must (the online evaluator times them itself and yields to live work).
    """

    def __init__(self, *, concurrency: int, max_depth: int, max_wait: float) -> None:
        self._concurrency = concurrency
        self._max_depth = max_depth
        self._max_wait = max_wait
        self._active: dict[int, int] = {}
        self._waiters: list[tuple[int, int, asyncio.Future[None]]] = []
        self._waiting = 0
        self._seq = itertools.count()

    @property
    def active(self) -> int:
        """Calls running now."""
        return sum(self._active.values())

    @property
    def waiting(self) -> int:
        """Calls queued for a slot."""
        return self._waiting

    def live_pending(self) -> bool:
        """True while any answer, rewrite or guard call is running or queued.

        The online judge reads this together with the API's answer-slot counter, so it never takes
        the CPU from live traffic (D-138, D-151).
        """
        running = any(n for p, n in self._active.items() if p <= LIVE_PRIORITY_MAX)
        queued = any(p <= LIVE_PRIORITY_MAX for p, _, f in self._waiters if not f.done())
        return running or queued

    def _admit(self, priority: int) -> None:
        self._active[priority] = self._active.get(priority, 0) + 1

    async def acquire(self, priority: int, *, purpose: str, max_wait: float | None = None) -> None:
        """Take a slot, waiting by priority. Raises ``ServiceBusyError`` when full or too slow."""
        if self.active < self._concurrency and not self._waiting:
            self._admit(priority)
            return
        limited = priority < JUDGE_PRIORITY
        if limited and self._waiting >= self._max_depth:
            obs_metrics.queue_rejected(purpose, "full")
            raise ServiceBusyError("the model queue is full")
        loop = asyncio.get_running_loop()
        future: asyncio.Future[None] = loop.create_future()
        entry = (priority, next(self._seq), future)
        heapq.heappush(self._waiters, entry)
        self._waiting += 1
        timeout = None
        if limited:
            timeout = self._max_wait if max_wait is None else min(self._max_wait, max_wait)
        try:
            await asyncio.wait_for(future, timeout)
        except BaseException as exc:
            if future.done() and not future.cancelled():
                # The slot was handed over just as we gave up (``_release`` already left the
                # queue count): give it back.
                self._release(priority)
            else:
                self._waiting -= 1
                future.cancel()
            if isinstance(exc, TimeoutError):
                obs_metrics.queue_rejected(purpose, "timeout")
                raise ServiceBusyError("waited too long for a model slot") from exc
            raise

    def _release(self, priority: int) -> None:
        self._active[priority] = max(0, self._active.get(priority, 0) - 1)
        while self._waiters and self.active < self._concurrency:
            next_priority, _, future = heapq.heappop(self._waiters)
            if future.done():
                continue
            self._waiting -= 1
            self._admit(next_priority)
            future.set_result(None)

    @asynccontextmanager
    async def slot(self, purpose: str, *, max_wait: float | None = None) -> AsyncIterator[None]:
        """Hold a slot for the block; always released, also on error or cancellation."""
        priority = PRIORITY.get(purpose, 1)
        await self.acquire(priority, purpose=purpose, max_wait=max_wait)
        try:
            yield
        finally:
            self._release(priority)


# ---------------------------------------------------------------------------------------------
# The resilient call
# ---------------------------------------------------------------------------------------------


@asynccontextmanager
async def nullcontext_async() -> AsyncIterator[None]:
    """An async context manager that does nothing (a call that skips the gate)."""
    yield


@dataclass(frozen=True)
class ResilienceConfig:
    """The tunables of one process, read once from ``Settings``."""

    attempts: int = 2
    backoff_base: float = 0.5
    backoff_cap: float = 5.0
    breaker_threshold: int = 5
    breaker_window: float = 60.0
    breaker_cooldown: float = 30.0
    breaker_probes: int = 1
    concurrency: int = 2
    queue_depth: int = 8
    queue_wait: float = 30.0
    buffer_streams: bool = True
    timeouts: dict[str, float] = field(default_factory=dict)
    default_timeout: float = 120.0

    @classmethod
    def from_settings(cls, s: "Settings") -> "ResilienceConfig":
        """Build the configuration from the application settings."""
        return cls(
            attempts=s.LLM_RETRY_ATTEMPTS,
            backoff_base=s.LLM_BACKOFF_BASE_SECONDS,
            backoff_cap=s.LLM_BACKOFF_CAP_SECONDS,
            breaker_threshold=s.LLM_BREAKER_FAILURE_THRESHOLD,
            breaker_window=s.LLM_BREAKER_WINDOW_SECONDS,
            breaker_cooldown=s.LLM_BREAKER_COOLDOWN_SECONDS,
            breaker_probes=s.LLM_BREAKER_HALF_OPEN_PROBES,
            concurrency=s.LLM_MAX_CONCURRENCY,
            queue_depth=s.LLM_QUEUE_MAX_DEPTH,
            queue_wait=s.LLM_QUEUE_MAX_WAIT_SECONDS,
            buffer_streams=s.STREAM_MODE.strip().lower() == "validated",
            timeouts={
                "embed": s.EMBED_TIMEOUT_SECONDS,
                "rerank": s.RERANK_TIMEOUT_SECONDS,
                "answer": s.LLM_ANSWER_TIMEOUT_SECONDS,
                "rewrite": s.LLM_REWRITE_TIMEOUT_SECONDS,
                "guard": s.GUARD_LLM_TIMEOUT_SECONDS,
                "judge": s.ONLINE_EVAL_TIMEOUT_SECONDS,
            },
            default_timeout=s.LLM_ANSWER_TIMEOUT_SECONDS,
        )

    def timeout_for(self, purpose: str) -> float:
        """The time limit of one attempt for ``purpose``."""
        return self.timeouts.get(purpose, self.default_timeout)


@dataclass(frozen=True)
class Target:
    """One model a call may be sent to: the primary, or the fallback."""

    llm: Any  # an LLM, embedder or reranker; this module never calls it, only the caller's op does
    model: str
    fallback: bool = False


@dataclass
class CallInfo:
    """What happened during one logical call: retries made and who finally served it."""

    retries: int = 0
    model: str = ""
    fallback: bool = False


class _Exhausted(Exception):
    """A target ran out of attempts (or its breaker is open); the fallback may be tried."""

    def __init__(self, cause: LLMError) -> None:
        super().__init__(str(cause))
        self.cause = cause


class Resilience:
    """Gate, breakers and the retry/fallback loop shared by every ``LLMClient`` of one app."""

    def __init__(
        self,
        config: ResilienceConfig,
        *,
        rng: random.Random | None = None,
        clock: Clock = time.monotonic,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        self.config = config
        self._rng = rng if rng is not None else random.Random()
        self._clock = clock
        self._sleep = sleep
        self.gate = PriorityGate(
            concurrency=config.concurrency,
            max_depth=config.queue_depth,
            max_wait=config.queue_wait,
        )
        self._breakers: dict[tuple[str, str], CircuitBreaker] = {}

    def breaker(self, model: str, purpose: str) -> CircuitBreaker:
        """The breaker for one model and purpose, created on first use."""
        key = (model, purpose)
        found = self._breakers.get(key)
        if found is None:
            cfg = self.config
            found = CircuitBreaker(
                f"{model}/{purpose}",
                threshold=cfg.breaker_threshold,
                window=cfg.breaker_window,
                cooldown=cfg.breaker_cooldown,
                probes=cfg.breaker_probes,
                clock=self._clock,
                on_state=self._state_reporter(model, purpose),
            )
            self._breakers[key] = found
        return found

    @staticmethod
    def _state_reporter(model: str, purpose: str) -> Callable[[str], None]:
        def report(state: str) -> None:
            obs_metrics.circuit_state(model, purpose, state)

        return report

    def breaker_states(self) -> dict[tuple[str, str], str]:
        """The state of every breaker created so far, keyed by (model, purpose)."""
        return {key: breaker.state for key, breaker in self._breakers.items()}

    def live_pending(self) -> bool:
        """True while live model work runs or waits (the judge yields to it)."""
        return self.gate.live_pending()

    # -- shared steps ------------------------------------------------------------------------

    def _slot(
        self, purpose: str, remaining: float | None, gated: bool
    ) -> AbstractAsyncContextManager[None]:
        """The gate slot for a model call; embedder and reranker calls do not use the gate."""
        if not gated:
            return nullcontext_async()
        return self.gate.slot(purpose, max_wait=remaining)

    def _attempt_budget(self, purpose: str) -> tuple[float, float | None]:
        """The time limit of the next attempt and the request time left (None: no deadline).

        Raises:
            LLMTimeoutError: The request deadline has already passed.
        """
        remaining = deadline_remaining(self._clock)
        if remaining is not None and remaining <= 0:
            raise LLMTimeoutError("the request deadline passed before the model call")
        limit = self.config.timeout_for(purpose)
        return (limit if remaining is None else min(limit, remaining)), remaining

    async def _wait_to_retry(self, attempt: int, remaining: float | None) -> bool:
        """Sleep the backoff before the next attempt; False if it would not fit in the deadline."""
        cfg = self.config
        delay = backoff_delay(attempt, cfg.backoff_base, cfg.backoff_cap, self._rng)
        if remaining is not None and delay >= remaining:
            return False
        await self._sleep(delay)
        return True

    def _note_failure(self, purpose: str, target: Target, exc: BaseException) -> str | None:
        """Count a failed attempt against the breaker; return its retry reason (None: no retry)."""
        breaker = self.breaker(target.model, purpose)
        reason = retry_reason(exc)
        if reason is None:
            breaker.cancel()
        else:
            breaker.failure()
        return reason

    @staticmethod
    def _as_llm_error(exc: BaseException) -> LLMError:
        if isinstance(exc, LLMError):
            return exc
        if isinstance(exc, TimeoutError):
            return LLMTimeoutError("the model call timed out")
        return LLMUnavailableError(f"{type(exc).__name__} while calling the model")

    # -- non-streaming -----------------------------------------------------------------------

    async def call[T](
        self,
        purpose: str,
        targets: Sequence[Target],
        op: Callable[[Target], Awaitable[T]],
        *,
        gated: bool = True,
        attempts: int | None = None,
    ) -> tuple[T, CallInfo]:
        """Run ``op`` against the first target, with retries; then the fallback if allowed.

        ``targets`` is the primary, then the fallback; the client passes the fallback only for
        purposes allowed to use it. Returns the result and what happened.

        Raises:
            ServiceBusyError: The gate refused the call (no retry, no fallback).
            LLMRejectedError: The provider refused the request itself (no retry, no fallback).
            LLMTimeoutError: The request deadline ran out.
            LLMError: Every target failed; the last failure is re-raised.
        """
        info = CallInfo(model=targets[0].model)
        last: LLMError | None = None
        for target in targets:
            try:
                result = await self._run_target(
                    purpose, target, op, info, gated=gated, attempts=attempts
                )
            except _Exhausted as exhausted:
                last = exhausted.cause
                continue
            info.model, info.fallback = target.model, target.fallback
            if target.fallback:
                obs_metrics.llm_fallback(purpose)
                degradation.mark("fallback")
            return result, info
        assert last is not None
        raise last

    async def _run_target[T](
        self,
        purpose: str,
        target: Target,
        op: Callable[[Target], Awaitable[T]],
        info: CallInfo,
        *,
        gated: bool,
        attempts: int | None,
    ) -> T:
        cause: LLMError | None = None
        breaker = self.breaker(target.model, purpose)
        total = self.config.attempts if attempts is None else attempts
        for attempt in range(total):
            if not breaker.allow():
                raise _Exhausted(cause or CircuitOpenError(f"circuit open for {target.model}"))
            try:
                limit, remaining = self._attempt_budget(purpose)
            except LLMTimeoutError:
                breaker.cancel()
                raise
            try:
                async with self._slot(purpose, remaining, gated):
                    result = await asyncio.wait_for(op(target), limit)
            except asyncio.CancelledError:
                breaker.cancel()
                raise
            except Exception as exc:
                reason = self._note_failure(purpose, target, exc)
                if reason is None:
                    raise
                cause = self._as_llm_error(exc)
                logger.warning(
                    "model call failed (purpose=%s model=%s attempt=%d reason=%s)",
                    purpose,
                    target.model,
                    attempt + 1,
                    reason,
                )
                if attempt + 1 >= total:
                    break
                if not await self._wait_to_retry(attempt, deadline_remaining(self._clock)):
                    break
                info.retries += 1
                obs_metrics.llm_retry(purpose, reason)
                continue
            breaker.success()
            return result
        raise _Exhausted(cause or LLMUnavailableError("the model call failed"))

    # -- streaming ---------------------------------------------------------------------------

    async def stream(
        self,
        purpose: str,
        targets: Sequence[Target],
        open_stream: Callable[[Target], AsyncIterator[Any]],
        info: CallInfo,
    ) -> AsyncIterator[Any]:
        """Stream from the first target, retrying while nothing has reached the caller.

        With ``buffer_streams`` an attempt's items are collected and released only after it ends,
        so a failure at any point is retryable and no text from a failed attempt is ever emitted.
        Without it (provisional stream mode, local and test only) items are passed on as they come
        and a failure after the first text item is raised, not retried, and never sent to the
        fallback (D-149). ``info`` is filled in as the stream goes.
        """
        last: LLMError | None = None
        for target in targets:
            try:
                async with aclosing(self._stream_target(purpose, target, open_stream, info)) as it:
                    async for item in it:
                        yield item
            except _Exhausted as exhausted:
                last = exhausted.cause
                continue
            info.model, info.fallback = target.model, target.fallback
            if target.fallback:
                obs_metrics.llm_fallback(purpose)
                degradation.mark("fallback")
            return
        assert last is not None
        raise last

    async def _stream_target(
        self,
        purpose: str,
        target: Target,
        open_stream: Callable[[Target], AsyncIterator[Any]],
        info: CallInfo,
    ) -> AsyncGenerator[Any, None]:
        cfg = self.config
        cause: LLMError | None = None
        breaker = self.breaker(target.model, purpose)
        for attempt in range(cfg.attempts):
            if not breaker.allow():
                raise _Exhausted(cause or CircuitOpenError(f"circuit open for {target.model}"))
            try:
                limit, remaining = self._attempt_budget(purpose)
            except LLMTimeoutError:
                breaker.cancel()
                raise
            attempt_ends = self._clock() + limit
            sent_text = False
            buffered: list[Any] = []
            try:
                async with self.gate.slot(purpose, max_wait=remaining):
                    source = open_stream(target)
                    try:
                        while True:
                            wait = attempt_ends - self._clock()
                            if wait <= 0:
                                raise LLMTimeoutError("the model stream timed out")
                            try:
                                item = await asyncio.wait_for(source.__anext__(), wait)
                            except StopAsyncIteration:
                                break
                            if cfg.buffer_streams:
                                buffered.append(item)
                            else:
                                if isinstance(item, str):
                                    sent_text = True
                                yield item
                    finally:
                        aclose = getattr(source, "aclose", None)
                        if aclose is not None:
                            await aclose()
            except asyncio.CancelledError:
                breaker.cancel()
                raise
            except GeneratorExit:
                breaker.cancel()
                raise
            except Exception as exc:
                reason = self._note_failure(purpose, target, exc)
                if reason is None or sent_text:
                    if reason is not None:
                        logger.warning(
                            "model stream failed after text was sent (purpose=%s model=%s); "
                            "not retried",
                            purpose,
                            target.model,
                        )
                    raise
                cause = self._as_llm_error(exc)
                logger.warning(
                    "model stream failed (purpose=%s model=%s attempt=%d reason=%s)",
                    purpose,
                    target.model,
                    attempt + 1,
                    reason,
                )
                if attempt + 1 >= cfg.attempts:
                    break
                if not await self._wait_to_retry(attempt, deadline_remaining(self._clock)):
                    break
                info.retries += 1
                obs_metrics.llm_retry(purpose, reason)
                continue
            breaker.success()
            for item in buffered:
                yield item
            return
        raise _Exhausted(cause or LLMUnavailableError("the model stream failed"))
