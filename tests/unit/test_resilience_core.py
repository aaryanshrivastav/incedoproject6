"""Retry classification, backoff, circuit breaker, priority gate and the resilient call (7.2).

Pure logic with a fake clock and fake sleep, so nothing here waits for real time except the few
tests that need a real ``asyncio.wait_for`` (they use millisecond limits).
"""

import asyncio
import random
from collections.abc import AsyncIterator
from typing import Any

import pytest

from kb.domain.protocols import (
    CircuitOpenError,
    LLMOverloadedError,
    LLMRejectedError,
    LLMTimeoutError,
    LLMUnavailableError,
    ServiceBusyError,
)
from kb.llm.resilience import (
    CircuitBreaker,
    PriorityGate,
    Resilience,
    ResilienceConfig,
    Target,
    backoff_delay,
    deadline_remaining,
    request_deadline,
    retry_reason,
)


class FakeClock:
    """A clock the tests move by hand; ``sleep`` advances it and records each wait."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds
        await asyncio.sleep(0)


def make(clock: FakeClock | None = None, **overrides: Any) -> tuple[Resilience, FakeClock]:
    clock = clock or FakeClock()
    base: dict[str, Any] = {
        "attempts": 3,
        "backoff_base": 0.5,
        "backoff_cap": 2.0,
        "breaker_threshold": 3,
        "breaker_window": 60.0,
        "breaker_cooldown": 30.0,
        "breaker_probes": 1,
        "concurrency": 2,
        "queue_depth": 4,
        "queue_wait": 1.0,
        "timeouts": {"answer": 5.0, "guard": 5.0, "judge": 5.0, "rewrite": 5.0},
    }
    base.update(overrides)
    res = Resilience(ResilienceConfig(**base), rng=random.Random(7), clock=clock, sleep=clock.sleep)
    return res, clock


class Flaky:
    """An op that raises the queued failures one per call, then returns ``value``."""

    def __init__(self, failures: list[BaseException], value: str = "ok") -> None:
        self.failures = list(failures)
        self.value = value
        self.calls = 0

    async def __call__(self, _target: Target) -> str:
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        return self.value


PRIMARY = Target(llm=object(), model="primary")
FALLBACK = Target(llm=object(), model="fallback", fallback=True)


# -- which failures are retried ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (LLMTimeoutError("t"), "timeout"),
        (TimeoutError(), "timeout"),
        (LLMOverloadedError("429"), "overloaded"),
        (LLMUnavailableError("down"), "unavailable"),
        (ConnectionError("reset"), "unavailable"),
        (LLMRejectedError("400"), None),
        (ServiceBusyError("full"), None),
        (ValueError("bug"), None),
        (KeyError("bug"), None),
    ],
)
def test_only_failures_a_retry_can_fix_are_retryable(
    exc: BaseException, expected: str | None
) -> None:
    assert retry_reason(exc) == expected


def test_an_open_circuit_is_unavailable_but_is_not_retried_inside_one_target() -> None:
    assert retry_reason(CircuitOpenError("open")) == "unavailable"


# -- backoff ---------------------------------------------------------------------------------


def test_backoff_is_full_jitter_between_zero_and_the_capped_exponential() -> None:
    rng = random.Random(1)
    for attempt in range(8):
        ceiling = min(2.0, 0.5 * 2**attempt)
        for _ in range(50):
            delay = backoff_delay(attempt, 0.5, 2.0, rng)
            assert 0.0 <= delay <= ceiling


def test_backoff_is_deterministic_for_a_seed() -> None:
    a = [backoff_delay(n, 0.5, 5.0, random.Random(3)) for n in range(4)]
    b = [backoff_delay(n, 0.5, 5.0, random.Random(3)) for n in range(4)]
    assert a == b


# -- circuit breaker --------------------------------------------------------------------------


def breaker(clock: FakeClock, **kw: Any) -> CircuitBreaker:
    args: dict[str, Any] = {"threshold": 3, "window": 10.0, "cooldown": 5.0, "probes": 1}
    args.update(kw)
    return CircuitBreaker("m/answer", clock=clock, **args)


def test_the_breaker_opens_after_the_threshold_and_then_fails_fast() -> None:
    clock = FakeClock()
    b = breaker(clock)
    for _ in range(2):
        assert b.allow()
        b.failure()
    assert b.state == "closed"
    b.failure()
    assert b.state == "open"
    assert not b.allow()


def test_failures_outside_the_window_do_not_count() -> None:
    clock = FakeClock()
    b = breaker(clock)
    b.failure()
    b.failure()
    clock.now += 11.0  # the first two fall out of the 10 s window
    b.failure()
    assert b.state == "closed"


def test_a_success_forgets_earlier_failures() -> None:
    b = breaker(FakeClock())
    b.failure()
    b.failure()
    b.success()
    b.failure()
    b.failure()
    assert b.state == "closed"


def test_after_the_cooldown_the_breaker_lets_one_probe_through_and_closes_on_success() -> None:
    clock = FakeClock()
    b = breaker(clock)
    for _ in range(3):
        b.failure()
    clock.now += 5.0
    assert b.state == "half_open"
    assert b.allow()  # the probe
    assert not b.allow()  # only one at a time
    b.success()
    assert b.state == "closed"
    assert b.allow()


def test_a_failed_probe_reopens_the_breaker_and_restarts_the_cooldown() -> None:
    clock = FakeClock()
    b = breaker(clock)
    for _ in range(3):
        b.failure()
    clock.now += 5.0
    assert b.allow()
    b.failure()
    assert b.state == "open"
    clock.now += 4.0
    assert b.state == "open"  # the cooldown began again at the failed probe
    clock.now += 1.0
    assert b.state == "half_open"


def test_a_cancelled_probe_gives_its_slot_back() -> None:
    clock = FakeClock()
    b = breaker(clock)
    for _ in range(3):
        b.failure()
    clock.now += 5.0
    assert b.allow()
    b.cancel()
    assert b.allow()


def test_breaker_transitions_are_reported() -> None:
    clock = FakeClock()
    seen: list[str] = []
    b = breaker(clock, on_state=seen.append)
    for _ in range(3):
        b.failure()
    clock.now += 5.0
    assert b.state == "half_open"
    b.allow()
    b.success()
    assert seen == ["open", "half_open", "closed"]


# -- priority gate ----------------------------------------------------------------------------


async def test_calls_above_the_limit_wait_and_run_in_priority_order() -> None:
    gate = PriorityGate(concurrency=1, max_depth=10, max_wait=5.0)
    order: list[str] = []
    release_first = asyncio.Event()

    async def hold() -> None:
        async with gate.slot("answer"):
            await release_first.wait()

    async def run(purpose: str) -> None:
        async with gate.slot(purpose):
            order.append(purpose)

    holder = asyncio.create_task(hold())
    await asyncio.sleep(0)
    waiting = [asyncio.create_task(run(p)) for p in ("judge", "guard", "answer")]
    await asyncio.sleep(0.01)
    assert gate.waiting == 3
    release_first.set()
    await asyncio.gather(holder, *waiting)

    assert order == ["answer", "guard", "judge"]
    assert gate.active == 0 and gate.waiting == 0


async def test_a_full_queue_is_refused_at_once() -> None:
    gate = PriorityGate(concurrency=1, max_depth=1, max_wait=5.0)
    release = asyncio.Event()

    async def hold() -> None:
        async with gate.slot("answer"):
            await release.wait()

    async def wait_in_line() -> None:
        async with gate.slot("answer"):
            return None

    holder = asyncio.create_task(hold())
    await asyncio.sleep(0)
    queued = asyncio.create_task(wait_in_line())
    await asyncio.sleep(0)
    with pytest.raises(ServiceBusyError):
        async with gate.slot("answer"):
            pytest.fail("a full queue must not admit the call")
    release.set()
    await asyncio.gather(holder, queued)


async def test_a_call_that_waits_too_long_is_refused_and_leaves_the_queue() -> None:
    gate = PriorityGate(concurrency=1, max_depth=5, max_wait=0.02)
    release = asyncio.Event()

    async def hold() -> None:
        async with gate.slot("answer"):
            await release.wait()

    holder = asyncio.create_task(hold())
    await asyncio.sleep(0)
    with pytest.raises(ServiceBusyError):
        async with gate.slot("guard"):
            pytest.fail("must time out in the queue")
    assert gate.waiting == 0
    release.set()
    await holder
    assert gate.active == 0


async def test_capacity_recovers_after_a_refusal() -> None:
    gate = PriorityGate(concurrency=1, max_depth=0, max_wait=1.0)
    release = asyncio.Event()

    async def hold() -> None:
        async with gate.slot("answer"):
            await release.wait()

    holder = asyncio.create_task(hold())
    await asyncio.sleep(0)
    with pytest.raises(ServiceBusyError):
        async with gate.slot("answer"):
            pytest.fail("no waiting allowed")
    release.set()
    await holder
    async with gate.slot("answer"):
        assert gate.active == 1


async def test_a_cancelled_waiter_leaves_the_queue_and_frees_nothing_it_did_not_hold() -> None:
    gate = PriorityGate(concurrency=1, max_depth=5, max_wait=5.0)
    release = asyncio.Event()

    async def hold() -> None:
        async with gate.slot("answer"):
            await release.wait()

    async def wait_in_line() -> None:
        async with gate.slot("answer"):
            return None

    holder = asyncio.create_task(hold())
    await asyncio.sleep(0)
    waiter = asyncio.create_task(wait_in_line())
    await asyncio.sleep(0)
    waiter.cancel()
    await asyncio.gather(waiter, return_exceptions=True)
    assert gate.waiting == 0
    assert gate.active == 1
    release.set()
    await holder
    assert gate.active == 0


async def test_judge_calls_are_not_limited_by_queue_depth_or_wait() -> None:
    gate = PriorityGate(concurrency=1, max_depth=0, max_wait=0.01)
    release = asyncio.Event()

    async def hold() -> None:
        async with gate.slot("answer"):
            await release.wait()

    async def judge() -> str:
        async with gate.slot("judge"):
            return "judged"

    holder = asyncio.create_task(hold())
    await asyncio.sleep(0)
    pending = asyncio.create_task(judge())
    await asyncio.sleep(0.05)  # far longer than max_wait, and max_depth is 0
    assert not pending.done()
    release.set()
    assert await pending == "judged"
    await holder


async def test_live_pending_is_true_while_live_work_runs_or_waits_but_not_for_the_judge() -> None:
    gate = PriorityGate(concurrency=1, max_depth=5, max_wait=5.0)
    assert not gate.live_pending()
    async with gate.slot("judge"):
        assert not gate.live_pending()
    release = asyncio.Event()

    async def hold() -> None:
        async with gate.slot("rewrite"):
            await release.wait()

    holder = asyncio.create_task(hold())
    await asyncio.sleep(0)
    assert gate.live_pending()
    release.set()
    await holder
    assert not gate.live_pending()


# -- the resilient call ----------------------------------------------------------------------


async def test_a_call_that_works_is_made_once_with_no_retries() -> None:
    res, clock = make()
    op = Flaky([])
    result, info = await res.call("answer", [PRIMARY], op)
    assert (result, op.calls, info.retries, info.fallback) == ("ok", 1, 0, False)
    assert clock.sleeps == []


@pytest.mark.parametrize(
    "failure",
    [
        LLMTimeoutError("t"),
        LLMOverloadedError("429"),
        LLMUnavailableError("down"),
        ConnectionError(),
    ],
)
async def test_a_retryable_failure_is_retried_after_a_backoff_within_limits(
    failure: BaseException,
) -> None:
    res, clock = make()
    op = Flaky([failure])
    result, info = await res.call("answer", [PRIMARY], op)
    assert result == "ok" and op.calls == 2 and info.retries == 1
    assert len(clock.sleeps) == 1 and 0.0 <= clock.sleeps[0] <= 0.5


@pytest.mark.parametrize(
    "failure",
    [LLMRejectedError("400"), ServiceBusyError("full"), ValueError("bug")],
)
async def test_a_failure_a_retry_cannot_fix_is_raised_at_once(failure: BaseException) -> None:
    res, clock = make()
    op = Flaky([failure, failure])
    with pytest.raises(type(failure)):
        await res.call("answer", [PRIMARY, FALLBACK], op)
    assert op.calls == 1  # no retry and no fallback
    assert clock.sleeps == []


async def test_attempts_are_bounded_and_every_backoff_stays_under_the_cap() -> None:
    res, clock = make(attempts=4, backoff_cap=1.0, breaker_threshold=99)
    op = Flaky([LLMUnavailableError("down")] * 10)
    with pytest.raises(LLMUnavailableError):
        await res.call("answer", [PRIMARY], op)
    assert op.calls == 4
    assert len(clock.sleeps) == 3
    assert all(0.0 <= s <= 1.0 for s in clock.sleeps)


async def test_one_attempt_means_no_retry() -> None:
    res, _ = make(attempts=1)
    op = Flaky([LLMTimeoutError("t")])
    with pytest.raises(LLMTimeoutError):
        await res.call("answer", [PRIMARY], op)
    assert op.calls == 1


async def test_a_slow_attempt_hits_the_purpose_time_limit_and_is_retried() -> None:
    res, _ = make(timeouts={"answer": 0.02})
    calls = 0

    async def op(_t: Target) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            await asyncio.sleep(5)
        return "ok"

    result, info = await res.call("answer", [PRIMARY], op)
    assert (result, calls, info.retries) == ("ok", 2, 1)


async def test_the_request_deadline_bounds_every_attempt_and_stops_the_retries() -> None:
    res, clock = make(attempts=5, backoff_base=10.0, backoff_cap=10.0)
    op = Flaky([LLMUnavailableError("down")] * 5)
    with request_deadline(1.0, clock):
        with pytest.raises(LLMUnavailableError):
            await res.call("answer", [PRIMARY], op)
    assert op.calls == 1  # the first backoff (up to 10 s) cannot fit in the remaining 1 s
    assert clock.sleeps == []


async def test_a_passed_deadline_raises_a_timeout_without_calling_the_model() -> None:
    res, clock = make()
    op = Flaky([])
    with request_deadline(1.0, clock):
        clock.now += 2.0
        with pytest.raises(LLMTimeoutError):
            await res.call("answer", [PRIMARY, FALLBACK], op)
    assert op.calls == 0


def test_no_deadline_means_none_left() -> None:
    assert deadline_remaining() is None


async def test_the_per_attempt_limit_is_cut_down_to_the_time_left() -> None:
    res, clock = make(timeouts={"answer": 100.0})

    async def op(_t: Target) -> str:
        await asyncio.sleep(5)
        return "late"

    with request_deadline(0.03, clock):
        clock.now += 0.0
        # the clock is fake, so the deadline arithmetic says 0.03 s are left: the attempt is
        # limited to that, not to 100 s
        with pytest.raises(LLMTimeoutError):
            await res.call("answer", [PRIMARY], op)


async def test_cancelling_during_a_backoff_stops_the_retries() -> None:
    sleeping = asyncio.Event()
    calls = 0

    async def slow_sleep(_seconds: float) -> None:
        sleeping.set()
        await asyncio.sleep(60)

    res, _ = make()
    res._sleep = slow_sleep

    async def op(_t: Target) -> str:
        nonlocal calls
        calls += 1
        raise LLMUnavailableError("down")

    task = asyncio.create_task(res.call("answer", [PRIMARY], op))
    await sleeping.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert calls == 1


async def test_cancelling_during_a_call_propagates_and_makes_no_new_attempt() -> None:
    started = asyncio.Event()
    calls = 0

    async def op(_t: Target) -> str:
        nonlocal calls
        calls += 1
        started.set()
        await asyncio.sleep(60)
        return "never"

    res, _ = make()
    task = asyncio.create_task(res.call("answer", [PRIMARY], op))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert calls == 1
    assert res.gate.active == 0  # the slot was released


async def test_exhausted_retries_use_the_fallback() -> None:
    res, _ = make(attempts=2)

    async def op(target: Target) -> str:
        if target.fallback:
            return "from fallback"
        raise LLMUnavailableError("down")

    result, info = await res.call("answer", [PRIMARY, FALLBACK], op)
    assert result == "from fallback"
    assert info.fallback is True and info.model == "fallback" and info.retries == 1


async def test_with_no_fallback_the_last_failure_is_raised() -> None:
    res, _ = make(attempts=2)
    op = Flaky([LLMUnavailableError("a"), LLMTimeoutError("b")])
    with pytest.raises(LLMTimeoutError):
        await res.call("answer", [PRIMARY], op)


async def test_when_the_fallback_fails_too_its_failure_is_raised() -> None:
    res, _ = make(attempts=1)

    async def op(target: Target) -> str:
        raise LLMUnavailableError("fallback down" if target.fallback else "primary down")

    with pytest.raises(LLMUnavailableError, match="fallback down"):
        await res.call("answer", [PRIMARY, FALLBACK], op)


async def test_breaker_opens_at_threshold_fails_fast_and_recovers_via_half_open() -> None:
    res, clock = make(attempts=1, breaker_threshold=3, breaker_cooldown=30.0)
    fail = Flaky([LLMUnavailableError("down")] * 3)
    for _ in range(3):
        with pytest.raises(LLMUnavailableError):
            await res.call("answer", [PRIMARY], fail)
    assert res.breaker("primary", "answer").state == "open"

    # open: the model is not called at all
    untouched = Flaky([])
    with pytest.raises(CircuitOpenError):
        await res.call("answer", [PRIMARY], untouched)
    assert untouched.calls == 0

    # open breaker + fallback: straight to the fallback
    async def op(target: Target) -> str:
        return "fallback" if target.fallback else "primary"

    result, info = await res.call("answer", [PRIMARY, FALLBACK], op)
    assert result == "fallback" and info.fallback

    # after the cooldown one probe goes through; success closes the breaker
    clock.now += 30.0
    result, info = await res.call("answer", [PRIMARY], op)
    assert result == "primary" and not info.fallback
    assert res.breaker("primary", "answer").state == "closed"


async def test_a_refused_request_does_not_count_against_the_breaker() -> None:
    res, _ = make(attempts=1, breaker_threshold=2)
    for _ in range(5):
        with pytest.raises(LLMRejectedError):
            await res.call("answer", [PRIMARY], Flaky([LLMRejectedError("400")]))
    assert res.breaker("primary", "answer").state == "closed"


async def test_breakers_are_per_model_and_per_purpose() -> None:
    res, _ = make(attempts=1, breaker_threshold=1)
    with pytest.raises(LLMUnavailableError):
        await res.call("answer", [PRIMARY], Flaky([LLMUnavailableError("x")]))
    assert res.breaker("primary", "answer").state == "open"
    assert res.breaker("primary", "guard").state == "closed"
    assert res.breaker("fallback", "answer").state == "closed"


async def test_a_busy_gate_refuses_without_calling_the_model_or_retrying() -> None:
    res, _ = make(concurrency=1, queue_depth=0)
    release = asyncio.Event()
    started = asyncio.Event()

    async def hold(_t: Target) -> str:
        started.set()
        await release.wait()
        return "held"

    holder = asyncio.create_task(res.call("answer", [PRIMARY], hold))
    await started.wait()
    untouched = Flaky([])
    with pytest.raises(ServiceBusyError):
        await res.call("answer", [PRIMARY, FALLBACK], untouched)
    assert untouched.calls == 0
    release.set()
    await holder


async def test_ungated_calls_skip_the_gate() -> None:
    res, _ = make(concurrency=1, queue_depth=0)
    release = asyncio.Event()
    started = asyncio.Event()

    async def hold(_t: Target) -> str:
        started.set()
        await release.wait()
        return "held"

    holder = asyncio.create_task(res.call("answer", [PRIMARY], hold))
    await started.wait()
    result, _ = await res.call("embed", [PRIMARY], Flaky([]), gated=False)
    assert result == "ok"
    release.set()
    await holder


async def test_an_attempts_override_limits_a_single_call() -> None:
    res, _ = make(attempts=4)
    op = Flaky([LLMUnavailableError("x")] * 4)
    with pytest.raises(LLMUnavailableError):
        await res.call("rerank", [PRIMARY], op, gated=False, attempts=1)
    assert op.calls == 1


# -- streams ---------------------------------------------------------------------------------


class ScriptedStream:
    """Opens streams that yield ``items`` and then raise ``error`` (or end), one script per open."""

    def __init__(self, scripts: list[tuple[list[Any], BaseException | None]]) -> None:
        self.scripts = list(scripts)
        self.opened = 0

    def __call__(self, _target: Target) -> AsyncIterator[Any]:
        self.opened += 1
        items, error = self.scripts.pop(0)

        async def gen() -> AsyncIterator[Any]:
            for item in items:
                yield item
            if error is not None:
                raise error

        return gen()


async def collect(res: Resilience, source: ScriptedStream, targets: list[Target]) -> list[Any]:
    from kb.llm.resilience import CallInfo

    return [item async for item in res.stream("answer", targets, source, CallInfo())]


async def test_a_stream_that_fails_before_any_text_is_retried() -> None:
    res, _ = make(buffer_streams=False)
    source = ScriptedStream([([], LLMUnavailableError("down")), (["a", "b"], None)])
    assert await collect(res, source, [PRIMARY]) == ["a", "b"]
    assert source.opened == 2


async def test_provisional_stream_that_fails_after_text_is_not_retried() -> None:
    res, _ = make(buffer_streams=False)
    source = ScriptedStream([(["a"], LLMUnavailableError("cut")), (["a", "b"], None)])
    seen: list[Any] = []
    with pytest.raises(LLMUnavailableError):
        from kb.llm.resilience import CallInfo

        async for item in res.stream("answer", [PRIMARY, FALLBACK], source, CallInfo()):
            seen.append(item)
    assert seen == ["a"]  # what had been sent stays sent
    assert source.opened == 1  # no retry and no fallback


async def test_validated_stream_never_emits_text_from_a_failed_attempt() -> None:
    res, _ = make(buffer_streams=True)
    source = ScriptedStream([(["x", "y"], LLMUnavailableError("cut")), (["a", "b"], None)])
    assert await collect(res, source, [PRIMARY]) == ["a", "b"]
    assert source.opened == 2


async def test_validated_stream_with_no_success_emits_nothing_and_raises() -> None:
    res, _ = make(buffer_streams=True, attempts=2)
    source = ScriptedStream(
        [(["x"], LLMUnavailableError("cut")), (["y"], LLMUnavailableError("cut again"))]
    )
    seen: list[Any] = []
    with pytest.raises(LLMUnavailableError):
        from kb.llm.resilience import CallInfo

        async for item in res.stream("answer", [PRIMARY], source, CallInfo()):
            seen.append(item)
    assert seen == []


async def test_a_stream_falls_back_when_retries_are_exhausted_before_text() -> None:
    res, _ = make(buffer_streams=False, attempts=2)

    def opener(target: Target) -> AsyncIterator[Any]:
        async def gen() -> AsyncIterator[Any]:
            if target.fallback:
                yield "fallback text"
                return
            raise LLMUnavailableError("down")
            yield  # pragma: no cover

        return gen()

    from kb.llm.resilience import CallInfo

    info = CallInfo()
    out = [i async for i in res.stream("answer", [PRIMARY, FALLBACK], opener, info)]
    assert out == ["fallback text"]
    assert info.fallback is True and info.model == "fallback"


async def test_closing_a_stream_early_releases_the_gate_slot() -> None:
    res, _ = make(buffer_streams=False)

    def opener(_t: Target) -> AsyncIterator[Any]:
        async def gen() -> AsyncIterator[Any]:
            for i in range(100):
                yield f"t{i}"

        return gen()

    from kb.llm.resilience import CallInfo

    it = res.stream("answer", [PRIMARY], opener, CallInfo())
    assert await it.__anext__() == "t0"
    assert res.gate.active == 1
    await it.aclose()  # type: ignore[attr-defined]
    assert res.gate.active == 0
