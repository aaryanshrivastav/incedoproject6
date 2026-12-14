"""The shared daily cap on hosted model calls (D-175). No network, no Redis server.

A small in-memory double stands in for Redis; an ``httpx.MockTransport`` stands in for OpenRouter
and records every request, so a refused call is shown to send nothing.
"""

from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from kb.api.errors import llm_error_response_parts, retry_after_for
from kb.config import Settings
from kb.domain.protocols import DailyCapReachedError, ServiceBusyError
from kb.llm.daily_cap import DailyCallCap, seconds_until_utc_midnight
from kb.llm.factory import build_judge, build_llm
from kb.llm.openrouter import OpenRouterLLM
from kb.llm.resilience import retry_reason

KEY = "sk-or-test-not-a-real-key-0123456789"
MODEL = "vendor/some-model:free"


class _Pipe:
    def __init__(self, store: "_FakeRedis") -> None:
        self._store = store
        self._ops: list[tuple[str, str, int]] = []

    async def __aenter__(self) -> "_Pipe":
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    def incr(self, key: str) -> None:
        self._ops.append(("incr", key, 0))

    def expire(self, key: str, seconds: int) -> None:
        self._ops.append(("expire", key, seconds))

    async def execute(self) -> list[Any]:
        if self._store.down:
            raise RedisConnectionError("refused")
        out: list[Any] = []
        for op, key, seconds in self._ops:
            if op == "incr":
                self._store.values[key] = self._store.values.get(key, 0) + 1
                out.append(self._store.values[key])
            else:
                self._store.ttls[key] = seconds
                out.append(True)
        return out


class _FakeRedis:
    def __init__(self) -> None:
        self.values: dict[str, int] = {}
        self.ttls: dict[str, int] = {}
        self.down = False

    def pipeline(self, transaction: bool = True) -> _Pipe:
        assert transaction
        return _Pipe(self)


class _Clock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


def _reply() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"role": "assistant", "content": "{}"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )


def _sse_reply() -> httpx.Response:
    return httpx.Response(200, content=b'data: {"choices": [{"delta": {"content": "a"}}]}\n\n')


def _llm(cap: DailyCallCap, sent: list[str], *, stream: bool = False) -> OpenRouterLLM:
    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(f"{request.method} {request.url.path}")
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        return _sse_reply() if stream else _reply()

    return OpenRouterLLM(KEY, MODEL, transport=httpx.MockTransport(handler), call_cap=cap)


# -- the counter ------------------------------------------------------------------------------


async def test_calls_up_to_the_limit_pass_and_the_next_one_is_refused() -> None:
    cap = DailyCallCap(_FakeRedis(), 3)
    for _ in range(3):
        await cap.take()
    with pytest.raises(DailyCapReachedError):
        await cap.take()


async def test_the_budget_starts_again_on_the_next_utc_day() -> None:
    clock = _Clock(datetime(2026, 12, 15, 23, 59, 30, tzinfo=UTC))
    cap = DailyCallCap(_FakeRedis(), 1, clock=clock)
    await cap.take()
    with pytest.raises(DailyCapReachedError):
        await cap.take()
    clock.now = datetime(2026, 12, 16, 0, 0, 5, tzinfo=UTC)
    await cap.take()  # a new day, a new counter


async def test_the_counter_expires_after_its_day_and_holds_no_text() -> None:
    redis = _FakeRedis()
    now = datetime(2026, 12, 15, 12, 0, 0, tzinfo=UTC)
    cap = DailyCallCap(redis, 5, clock=_Clock(now))
    await cap.take()
    assert list(redis.values) == ["llm_cap:openrouter:20261215"]
    assert redis.ttls["llm_cap:openrouter:20261215"] == 12 * 3600 + 3600


async def test_redis_down_refuses_the_call_as_busy_not_as_the_daily_limit() -> None:
    redis = _FakeRedis()
    redis.down = True
    cap = DailyCallCap(redis, 50)
    with pytest.raises(ServiceBusyError) as info:
        await cap.take()
    assert not isinstance(info.value, DailyCapReachedError)


def test_a_cap_below_one_is_refused() -> None:
    with pytest.raises(ValueError):
        DailyCallCap(_FakeRedis(), 0)


def test_seconds_until_utc_midnight() -> None:
    assert seconds_until_utc_midnight(datetime(2026, 12, 15, 23, 0, 0, tzinfo=UTC)) == 3600
    assert seconds_until_utc_midnight(datetime(2026, 12, 15, 23, 59, 59, 999, tzinfo=UTC)) == 1


# -- the adapter ------------------------------------------------------------------------------


async def test_a_refused_generate_sends_nothing_to_openrouter() -> None:
    sent: list[str] = []
    llm = _llm(DailyCallCap(_FakeRedis(), 2), sent)
    await llm.generate("one")
    await llm.generate("two")
    with pytest.raises(DailyCapReachedError):
        await llm.generate("three")
    assert sent == ["POST /api/v1/chat/completions"] * 2


async def test_a_refused_stream_sends_nothing_to_openrouter() -> None:
    sent: list[str] = []
    llm = _llm(DailyCallCap(_FakeRedis(), 1), sent, stream=True)
    assert [x async for x in llm.stream("one")] == ["a"]
    with pytest.raises(DailyCapReachedError):
        [x async for x in llm.stream("two")]
    assert sent == ["POST /api/v1/chat/completions"]


async def test_the_readiness_probe_does_not_spend_the_budget() -> None:
    redis = _FakeRedis()
    sent: list[str] = []
    llm = _llm(DailyCallCap(redis, 1), sent)
    assert await llm.health_check() is True
    assert redis.values == {}
    await llm.generate("still allowed")


# -- how the rest of the service treats a spent cap -------------------------------------------


def test_a_spent_cap_is_never_retried() -> None:
    # retry_reason None: the resilience layer re-raises at once, with no retry and no fallback.
    assert retry_reason(DailyCapReachedError("spent")) is None


def test_the_client_is_told_to_come_back_tomorrow() -> None:
    code, status, message = llm_error_response_parts(DailyCapReachedError("internal detail"))
    assert (code, status) == ("service_unavailable", 503)
    assert "tomorrow" in message and "internal detail" not in message
    assert int(retry_after_for(DailyCapReachedError("x"))) >= 1
    assert retry_after_for(ServiceBusyError("x")) == "5"  # a busy queue keeps its short wait


# -- wiring -----------------------------------------------------------------------------------


def _settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "DATABASE_URL": "postgresql+psycopg://u:p@localhost:5433/kb",
        "REDIS_URL": "redis://localhost:6379/0",
        "JWT_SECRET": "test-secret-key-minimum-32-chars-long",
        "EMBEDDING_DIM": 768,
        "APP_ENV": "test",
        "LLM_PROVIDER": "openrouter",
        "LLM_MODEL": MODEL,
        "OPENROUTER_API_KEY": KEY,
        "JUDGE_PROVIDER": "openrouter",
        "JUDGE_MODEL": MODEL,
    }
    return Settings(_env_file=None, **{**base, **overrides})  # type: ignore[call-arg]


def test_the_default_cap_is_50() -> None:
    assert _settings().OPENROUTER_DAILY_CALL_CAP == 50


def test_every_openrouter_client_shares_one_budget() -> None:
    settings = _settings()
    answer, judge = build_llm(settings), build_judge(settings)
    assert isinstance(answer, OpenRouterLLM) and isinstance(judge, OpenRouterLLM)
    assert answer._call_cap is not None and answer._call_cap is judge._call_cap
    assert answer._call_cap.limit == 50


def test_a_cap_of_zero_turns_it_off() -> None:
    llm = build_llm(_settings(OPENROUTER_DAILY_CALL_CAP=0))
    assert isinstance(llm, OpenRouterLLM) and llm._call_cap is None
