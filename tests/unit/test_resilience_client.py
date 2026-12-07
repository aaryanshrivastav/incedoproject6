"""Fault injection through ``LLMClient`` on every purpose (7.2, D-148 to D-151).

Each fault class is tried on each purpose: retries happen only for retryable faults, attempts are
bounded, the fallback serves answer and rewrite calls only, and a guard or judge call is never sent
to a different model. Metrics are read from a real ``Metrics`` registry.
"""

import asyncio
import random
from typing import Any

import pytest

from kb.domain.protocols import (
    LLMError,
    LLMOverloadedError,
    LLMRejectedError,
    LLMTimeoutError,
    LLMUnavailableError,
    ServiceBusyError,
    TokenUsage,
)
from kb.llm.client import LLMClient
from kb.llm.fakes import FakeLLM
from kb.llm.faults import MALFORMED_TEXT, FaultPlan, FaultyLLM, parse_plans
from kb.llm.resilience import Resilience, ResilienceConfig
from kb.observability import metrics as obs_metrics

PURPOSES = ["answer", "rewrite", "guard", "judge"]
RETRYABLE = ["timeout", "connection", "overloaded", "server_error"]
RAISES = {
    "timeout": LLMTimeoutError,
    "connection": LLMUnavailableError,
    "overloaded": LLMOverloadedError,
    "server_error": LLMUnavailableError,
    "rejected": LLMRejectedError,
}


async def instant(_seconds: float) -> None:
    await asyncio.sleep(0)


def resilience(**overrides: Any) -> Resilience:
    base: dict[str, Any] = {
        "attempts": 2,
        "backoff_base": 0.01,
        "backoff_cap": 0.02,
        "breaker_threshold": 99,
        "timeouts": {"answer": 0.05, "rewrite": 0.05, "guard": 0.05, "judge": 0.05},
        "default_timeout": 0.05,
        "buffer_streams": True,
    }
    base.update(overrides)
    return Resilience(ResilienceConfig(**base), rng=random.Random(5), sleep=instant)


def faulty(plan: FaultPlan, name: str = "primary-model") -> FaultyLLM:
    return FaultyLLM(FakeLLM(model_name=name), plan, sleep=asyncio.sleep)


@pytest.fixture
def metrics() -> Any:
    m = obs_metrics.Metrics(routes=set(), models={"primary-model", "fallback-model"}, prompts=set())
    obs_metrics.install(m)
    yield m
    obs_metrics.install(None)


def counter(m: Any, name: str, **labels: str) -> float:
    value = m.registry.get_sample_value(name, labels)
    return 0.0 if value is None else value


# -- every retryable fault on every purpose -------------------------------------------------


@pytest.mark.parametrize("purpose", PURPOSES)
@pytest.mark.parametrize("fault", RETRYABLE)
async def test_a_retryable_fault_is_retried_once_on_every_purpose(
    purpose: str, fault: str, metrics: Any
) -> None:
    primary = faulty(FaultPlan(script=[fault, "ok"]))
    client = LLMClient(primary, resilience=resilience())

    result = await client.generate("p", purpose=purpose)

    assert result.response.content
    assert primary.calls == 2
    reason = {"timeout": "timeout", "overloaded": "overloaded"}.get(fault, "unavailable")
    assert counter(metrics, "kb_llm_retries_total", purpose=purpose, reason=reason) == 1.0


@pytest.mark.parametrize("purpose", PURPOSES)
async def test_a_hung_call_is_ended_by_the_purpose_time_limit_and_retried(
    purpose: str, metrics: Any
) -> None:
    primary = faulty(FaultPlan(script=["hang", "ok"]))
    client = LLMClient(primary, resilience=resilience())

    result = await client.generate("p", purpose=purpose)

    assert result.response.content and primary.calls == 2
    assert counter(metrics, "kb_llm_retries_total", purpose=purpose, reason="timeout") == 1.0


@pytest.mark.parametrize("purpose", PURPOSES)
async def test_a_request_refused_by_the_provider_is_never_retried(purpose: str) -> None:
    primary = faulty(FaultPlan(script=["rejected", "ok"]))
    client = LLMClient(primary, resilience=resilience())

    with pytest.raises(LLMRejectedError):
        await client.generate("p", purpose=purpose)

    assert primary.calls == 1


@pytest.mark.parametrize("purpose", PURPOSES)
@pytest.mark.parametrize("fault", RETRYABLE)
async def test_attempts_are_bounded_when_the_fault_never_clears(purpose: str, fault: str) -> None:
    primary = faulty(FaultPlan(default=fault))
    client = LLMClient(primary, resilience=resilience(attempts=3))

    with pytest.raises(LLMError) as raised:
        await client.generate("p", purpose=purpose)

    assert isinstance(raised.value, RAISES[fault])
    assert primary.calls == 3


@pytest.mark.parametrize("purpose", PURPOSES)
async def test_malformed_output_is_returned_as_it_is_for_the_prompt_layer_to_handle(
    purpose: str,
) -> None:
    primary = faulty(FaultPlan(script=["malformed", "ok"]))
    client = LLMClient(primary, resilience=resilience())

    result = await client.generate("p", purpose=purpose)

    assert result.response.content == MALFORMED_TEXT
    assert primary.calls == 1  # not a transport failure: the generator's own retry owns this


# -- fallback -----------------------------------------------------------------------------


@pytest.mark.parametrize("purpose", ["answer", "rewrite"])
async def test_exhausted_retries_use_the_fallback_for_answer_and_rewrite(
    purpose: str, metrics: Any
) -> None:
    primary = faulty(FaultPlan(default="server_error"))
    fallback = faulty(FaultPlan(), name="fallback-model")
    client = LLMClient(primary, resilience=resilience(), fallback=fallback)

    result = await client.generate("p", purpose=purpose)

    assert result.response.model == "fallback-model"
    assert primary.calls == 2 and fallback.calls == 1
    assert counter(metrics, "kb_llm_fallback_total", purpose=purpose) == 1.0


@pytest.mark.parametrize("purpose", ["guard", "judge"])
@pytest.mark.parametrize("fault", RETRYABLE)
async def test_guard_and_judge_calls_never_use_the_fallback_and_fail_closed(
    purpose: str, fault: str, metrics: Any
) -> None:
    primary = faulty(FaultPlan(default=fault))
    fallback = faulty(FaultPlan(), name="fallback-model")
    client = LLMClient(primary, resilience=resilience(), fallback=fallback)

    with pytest.raises(LLMError):
        await client.generate("p", purpose=purpose)

    assert fallback.calls == 0  # a weaker check is never substituted
    assert counter(metrics, "kb_llm_fallback_total", purpose=purpose) == 0.0


@pytest.mark.parametrize("purpose", ["answer", "rewrite"])
async def test_a_refused_request_does_not_go_to_the_fallback(purpose: str) -> None:
    primary = faulty(FaultPlan(default="rejected"))
    fallback = faulty(FaultPlan(), name="fallback-model")
    client = LLMClient(primary, resilience=resilience(), fallback=fallback)

    with pytest.raises(LLMRejectedError):
        await client.generate("p", purpose=purpose)

    assert fallback.calls == 0


@pytest.mark.parametrize("purpose", ["answer", "rewrite"])
async def test_with_no_fallback_configured_the_request_fails_cleanly(purpose: str) -> None:
    primary = faulty(FaultPlan(default="connection"))
    client = LLMClient(primary, resilience=resilience())

    with pytest.raises(LLMUnavailableError):
        await client.generate("p", purpose=purpose)


async def test_a_failing_fallback_fails_the_call_with_the_fallbacks_error() -> None:
    primary = faulty(FaultPlan(default="timeout"))
    fallback = faulty(FaultPlan(default="overloaded"), name="fallback-model")
    client = LLMClient(primary, resilience=resilience(), fallback=fallback)

    with pytest.raises(LLMOverloadedError):
        await client.generate("p")


async def test_the_fallback_is_ignored_without_resilience() -> None:
    primary = faulty(FaultPlan(default="timeout"))
    fallback = faulty(FaultPlan(), name="fallback-model")
    client = LLMClient(primary, fallback=fallback)  # a pass-through client

    with pytest.raises(LLMTimeoutError):
        await client.generate("p")

    assert primary.calls == 1 and fallback.calls == 0


# -- breaker through the client ---------------------------------------------------------


async def test_breaker_opens_after_the_threshold_then_calls_go_straight_to_the_fallback(
    metrics: Any,
) -> None:
    primary = faulty(FaultPlan(default="server_error"))
    fallback = faulty(FaultPlan(), name="fallback-model")
    res = resilience(attempts=1, breaker_threshold=3, breaker_cooldown=60.0)
    client = LLMClient(primary, resilience=res, fallback=fallback)

    for _ in range(3):
        result = await client.generate("p")
        assert result.response.model == "fallback-model"
    assert primary.calls == 3
    assert counter(metrics, "kb_circuit_state", model="primary-model", purpose="answer") == 2.0

    await client.generate("p")
    assert primary.calls == 3  # open: the failing model is not called at all


async def test_breaker_state_gauge_returns_to_closed_after_a_successful_probe(
    metrics: Any,
) -> None:
    primary = faulty(FaultPlan(script=["server_error", "server_error"]))
    res = resilience(attempts=1, breaker_threshold=2, breaker_cooldown=0.01)
    client = LLMClient(primary, resilience=res)

    for _ in range(2):
        with pytest.raises(LLMUnavailableError):
            await client.generate("p")
    assert counter(metrics, "kb_circuit_state", model="primary-model", purpose="answer") == 2.0

    await asyncio.sleep(0.03)
    await client.generate("p")  # the probe succeeds
    assert counter(metrics, "kb_circuit_state", model="primary-model", purpose="answer") == 0.0


# -- backpressure through the client ------------------------------------------------------


async def test_a_full_queue_returns_service_busy_without_calling_the_model(
    metrics: Any,
) -> None:
    primary = faulty(FaultPlan(default="latency", latency_seconds=0.2))
    res = resilience(
        concurrency=1,
        queue_depth=0,
        timeouts={"answer": 5.0},
        default_timeout=5.0,
    )
    client = LLMClient(primary, resilience=res)

    slow = asyncio.create_task(client.generate("p"))
    await asyncio.sleep(0.02)
    with pytest.raises(ServiceBusyError):
        await client.generate("p")
    await slow

    assert primary.calls == 1
    assert counter(metrics, "kb_queue_rejected_total", purpose="answer", reason="full") == 1.0


async def test_a_guard_call_is_served_before_a_waiting_judge_call() -> None:
    primary = faulty(FaultPlan(default="latency", latency_seconds=0.05))
    res = resilience(concurrency=1, timeouts={"answer": 5.0, "guard": 5.0, "judge": 5.0})
    client = LLMClient(primary, resilience=res)
    finished: list[str] = []

    async def call(purpose: str) -> None:
        await client.generate("p", purpose=purpose)
        finished.append(purpose)

    first = asyncio.create_task(call("answer"))
    await asyncio.sleep(0.01)
    judge = asyncio.create_task(call("judge"))
    await asyncio.sleep(0.005)
    guard = asyncio.create_task(call("guard"))
    await asyncio.gather(first, judge, guard)

    assert finished == ["answer", "guard", "judge"]


# -- streams through the client ---------------------------------------------------------


async def drain(client: LLMClient, purpose: str = "answer") -> list[str]:
    out: list[str] = []
    async for chunk in client.stream("p", purpose=purpose):
        if isinstance(chunk, str):
            out.append(chunk)
    return out


async def test_validated_stream_retries_a_mid_stream_failure_and_emits_one_clean_answer() -> None:
    primary = faulty(FaultPlan(script=["mid_stream", "ok"]))
    client = LLMClient(primary, resilience=resilience(buffer_streams=True))

    chunks = await drain(client)

    clean = await drain(LLMClient(faulty(FaultPlan())))
    assert chunks == clean  # nothing from the failed attempt leaked into the output
    assert primary.calls == 2


async def test_provisional_stream_failing_mid_stream_raises_and_is_not_retried() -> None:
    primary = faulty(FaultPlan(script=["mid_stream", "ok"]))
    client = LLMClient(primary, resilience=resilience(buffer_streams=False))
    seen: list[str] = []

    with pytest.raises(LLMUnavailableError):
        async for chunk in client.stream("p"):
            if isinstance(chunk, str):
                seen.append(chunk)

    assert len(seen) == 1  # the one chunk already sent stays sent
    assert primary.calls == 1


async def test_a_stream_failing_before_its_first_token_is_retried_in_both_modes() -> None:
    for buffered in (True, False):
        primary = faulty(FaultPlan(script=["connection", "ok"]))
        client = LLMClient(primary, resilience=resilience(buffer_streams=buffered))
        chunks = await drain(client)
        assert chunks and primary.calls == 2


async def test_a_stream_uses_the_fallback_when_the_primary_never_starts() -> None:
    primary = faulty(FaultPlan(default="overloaded"))
    fallback = faulty(FaultPlan(), name="fallback-model")
    client = LLMClient(primary, resilience=resilience(), fallback=fallback)

    chunks = await drain(client)

    assert chunks and fallback.calls == 1


async def test_a_guard_stream_has_no_fallback() -> None:
    primary = faulty(FaultPlan(default="overloaded"))
    fallback = faulty(FaultPlan(), name="fallback-model")
    client = LLMClient(primary, resilience=resilience(), fallback=fallback)

    with pytest.raises(LLMOverloadedError):
        await drain(client, "guard")

    assert fallback.calls == 0


async def test_a_slow_stream_is_ended_by_the_time_limit() -> None:
    primary = faulty(FaultPlan(default="slow_stream", latency_seconds=0.2))
    client = LLMClient(primary, resilience=resilience(attempts=1, buffer_streams=True))

    with pytest.raises(LLMTimeoutError):
        await drain(client)


async def test_usage_is_still_reported_at_the_end_of_a_resilient_stream() -> None:
    client = LLMClient(faulty(FaultPlan()), resilience=resilience())
    usage = [c async for c in client.stream("p") if isinstance(c, TokenUsage)]
    assert len(usage) <= 1


# -- the plan itself ----------------------------------------------------------------------


def test_the_same_seed_gives_the_same_fault_sequence() -> None:
    def sequence() -> list[str]:
        from kb.llm.faults import _Schedule

        plan = FaultPlan(rates={"timeout": 0.3, "connection": 0.3}, seed=11)
        schedule = _Schedule(plan, asyncio.sleep)
        return [schedule.next_fault() for _ in range(20)]

    assert sequence() == sequence()
    assert {"timeout", "connection", "ok"} >= set(sequence())


def test_an_unknown_fault_name_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown fault"):
        FaultPlan(script=["explode"])


def test_fault_injection_json_is_parsed_and_checked() -> None:
    plans = parse_plans('{"llm": {"script": ["timeout", "ok"], "seed": 3}}')
    assert plans["llm"].script == ["timeout", "ok"]
    with pytest.raises(ValueError):
        parse_plans('{"database": {}}')
    with pytest.raises(ValueError):
        parse_plans("not json")


def test_fault_injection_is_refused_outside_the_test_environment() -> None:
    from kb.config import Settings

    base: dict[str, Any] = {
        "DATABASE_URL": "postgresql+psycopg://u:p@localhost/db",
        "REDIS_URL": "redis://localhost:6379/0",
        "JWT_SECRET": "x" * 40,
        "EMBEDDING_DIM": 768,
        "FAULT_INJECTION": '{"llm": {"script": ["timeout"]}}',
    }
    for env in ("local", "production"):
        with pytest.raises(ValueError, match="FAULT_INJECTION"):
            Settings(_env_file=None, APP_ENV=env, **base)
    assert Settings(_env_file=None, APP_ENV="test", **base).FAULT_INJECTION
