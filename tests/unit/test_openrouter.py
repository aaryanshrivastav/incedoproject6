"""Unit tests for the OpenRouter adapter and its factory wiring (D-169). No network.

An ``httpx.MockTransport`` stands in for OpenRouter. The key used here is a made-up string.
"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest

from kb.config import Settings
from kb.domain.protocols import (
    LLMOverloadedError,
    LLMRejectedError,
    LLMTimeoutError,
    LLMUnavailableError,
    TokenUsage,
)
from kb.llm.factory import ConfigError, build_fallback_llm, build_guard_llm, build_judge, build_llm
from kb.llm.openrouter import HEALTH_CACHE_SECONDS, OpenRouterLLM

KEY = "sk-or-test-not-a-real-key-0123456789"
MODEL = "vendor/some-model:free"


def _reply(content: str = "{}", **fields: Any) -> httpx.Response:
    body = {
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        **fields,
    }
    return httpx.Response(200, json=body)


def _llm(handler: Callable[[httpx.Request], httpx.Response], **kwargs: Any) -> OpenRouterLLM:
    return OpenRouterLLM(KEY, MODEL, transport=httpx.MockTransport(handler), **kwargs)


def _capture(**kwargs: Any) -> tuple[OpenRouterLLM, dict[str, Any]]:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["method"] = request.method
        captured["headers"] = dict(request.headers)
        captured["payload"] = json.loads(request.content) if request.content else None
        return _reply()

    return _llm(handler, **kwargs), captured


# -- request ----------------------------------------------------------------------------------


async def test_generate_sends_a_json_chat_completion_with_the_bearer_key() -> None:
    llm, captured = _capture()

    await llm.generate("hello", system_prompt="sys", temperature=0.2, max_tokens=50)

    payload = captured["payload"]
    assert captured["method"] == "POST"
    assert captured["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert captured["headers"]["authorization"] == f"Bearer {KEY}"
    assert payload["model"] == MODEL
    assert payload["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
    ]
    assert payload["temperature"] == 0.2
    assert payload["max_tokens"] == 50
    assert payload["stream"] is False
    assert payload["response_format"] == {"type": "json_object"}
    assert "stream_options" not in payload


async def test_the_key_is_sent_in_the_header_only_never_in_the_body() -> None:
    llm, captured = _capture()

    await llm.generate("hello")

    assert KEY not in json.dumps(captured["payload"])
    assert KEY not in captured["url"]


async def test_generate_omits_the_system_message_when_unset() -> None:
    llm, captured = _capture()

    await llm.generate("hello")

    assert captured["payload"]["messages"] == [{"role": "user", "content": "hello"}]


async def test_a_json_schema_switches_to_structured_output() -> None:
    llm, captured = _capture()
    schema: dict[str, object] = {"type": "object", "properties": {"a": {"type": "string"}}}

    await llm.generate("hello", json_schema=schema)

    assert captured["payload"]["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "response", "strict": True, "schema": schema},
    }


async def test_default_token_cap_applies_and_an_explicit_limit_wins() -> None:
    llm, captured = _capture(default_max_tokens=300)

    await llm.generate("hello")
    assert captured["payload"]["max_tokens"] == 300
    await llm.generate("hello", max_tokens=40)
    assert captured["payload"]["max_tokens"] == 40


async def test_an_output_floor_raises_small_caps_and_leaves_larger_ones() -> None:
    """A reasoning model spends hidden reasoning from max_tokens; a short cap can come back empty
    (D-178). The floor lifts every smaller cap, explicit or default, and never lowers one."""
    llm, captured = _capture(default_max_tokens=300, min_output_tokens=1024)

    await llm.generate("hello", max_tokens=40)
    assert captured["payload"]["max_tokens"] == 1024
    await llm.generate("hello")
    assert captured["payload"]["max_tokens"] == 1024
    await llm.generate("hello", max_tokens=4000)
    assert captured["payload"]["max_tokens"] == 4000

    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, content=_sse(b"[DONE]"))

    streaming = _llm(handler, min_output_tokens=512)
    _ = [x async for x in streaming.stream("hello", max_tokens=33)]
    assert seen["max_tokens"] == 512


async def test_no_floor_by_default() -> None:
    llm, captured = _capture()

    await llm.generate("hello", max_tokens=40)
    assert captured["payload"]["max_tokens"] == 40


async def test_generate_uses_the_configured_socket_timeout() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["timeout"] = request.extensions["timeout"]
        return _reply()

    await _llm(handler, timeout_seconds=7).generate("hello")

    assert seen["timeout"]["read"] == 7


# -- response ---------------------------------------------------------------------------------


async def test_generate_returns_the_text_the_usage_and_the_configured_model() -> None:
    llm = _llm(lambda r: _reply('{"answer": "x"}'))

    res = await llm.generate("hello")

    assert res.content == '{"answer": "x"}'
    assert (res.usage.prompt_tokens, res.usage.completion_tokens, res.usage.total_tokens) == (
        3,
        2,
        5,
    )
    assert res.model == MODEL  # the configured id, which is what is priced and cache-keyed


async def test_a_reply_without_usage_gets_an_estimate_not_a_crash() -> None:
    llm = _llm(lambda r: httpx.Response(200, json={"choices": [{"message": {"content": "a b c"}}]}))

    res = await llm.generate("one two")

    assert (res.usage.prompt_tokens, res.usage.completion_tokens) == (2, 3)


async def test_a_null_message_content_is_empty_text() -> None:
    llm = _llm(lambda r: httpx.Response(200, json={"choices": [{"message": {"content": None}}]}))

    assert (await llm.generate("hello")).content == ""


# -- errors -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (429, LLMOverloadedError),
        (503, LLMOverloadedError),
        (400, LLMRejectedError),
        (401, LLMRejectedError),
        (402, LLMRejectedError),
        (404, LLMRejectedError),
        (408, LLMUnavailableError),
        (500, LLMUnavailableError),
        (502, LLMUnavailableError),
    ],
)
async def test_http_status_maps_to_the_error_class_that_says_whether_to_retry(
    status: int, error: type[Exception]
) -> None:
    llm = _llm(lambda r: httpx.Response(status, content=b"provider text"))

    with pytest.raises(error):
        await llm.generate("hello")


@pytest.mark.parametrize(
    ("code", "error"),
    [(429, LLMOverloadedError), (400, LLMRejectedError), (502, LLMUnavailableError)],
)
async def test_an_error_object_inside_an_http_200_reply_is_mapped_too(
    code: int, error: type[Exception]
) -> None:
    llm = _llm(lambda r: httpx.Response(200, json={"error": {"code": code, "message": "x"}}))

    with pytest.raises(error):
        await llm.generate("hello")


async def test_an_error_object_without_a_numeric_code_is_unavailable() -> None:
    llm = _llm(lambda r: httpx.Response(200, json={"error": {"message": "x"}}))

    with pytest.raises(LLMUnavailableError):
        await llm.generate("hello")


async def test_a_finish_reason_of_error_is_unavailable() -> None:
    llm = _llm(
        lambda r: httpx.Response(
            200, json={"choices": [{"finish_reason": "error", "message": {"content": ""}}]}
        )
    )

    with pytest.raises(LLMUnavailableError):
        await llm.generate("hello")


@pytest.mark.parametrize(
    "handler",
    [
        lambda r: httpx.Response(200, content=b"<html>"),
        lambda r: httpx.Response(200, json=["not", "a", "dict"]),
        lambda r: httpx.Response(200, json={"choices": []}),
        lambda r: httpx.Response(200, json={"nothing": True}),
    ],
    ids=["non-json", "wrong-shape", "no-choices", "no-choices-key"],
)
async def test_malformed_replies_raise_llm_unavailable_error(handler: Any) -> None:
    with pytest.raises(LLMUnavailableError):
        await _llm(handler).generate("hello")


async def test_a_read_timeout_is_an_llm_timeout_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("", request=request)

    with pytest.raises(LLMTimeoutError, match="ReadTimeout"):
        await _llm(handler).generate("hello")


async def test_a_connection_failure_is_unavailable_not_a_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LLMUnavailableError):
        await _llm(handler).generate("hello")


async def test_errors_never_carry_the_key_the_body_or_the_prompt(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A provider's error text can echo the prompt, and the key must stay out of everything."""
    secret_prompt = "my-confidential-question-text"
    llm = _llm(lambda r: httpx.Response(500, content=b"echo: " + secret_prompt.encode()))

    with caplog.at_level(logging.DEBUG), pytest.raises(LLMUnavailableError) as exc:
        await llm.generate(secret_prompt)

    everything = str(exc.value) + caplog.text + repr(exc.value)
    assert KEY not in everything
    assert secret_prompt not in everything
    assert "echo:" not in everything


def test_repr_and_str_never_show_the_key() -> None:
    llm = OpenRouterLLM(KEY, MODEL)

    assert KEY not in repr(llm)
    assert KEY not in str(llm)
    assert MODEL in repr(llm)


@pytest.mark.parametrize(("key", "model"), [("", MODEL), ("  ", MODEL), (KEY, ""), (KEY, " ")])
def test_an_empty_key_or_model_is_refused(key: str, model: str) -> None:
    with pytest.raises(ValueError):
        OpenRouterLLM(key, model)


async def test_cancelling_generate_cancels_the_in_flight_request() -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return _reply()

    llm = _llm(handler)  # type: ignore[arg-type]
    task = asyncio.create_task(llm.generate("hello"))
    await asyncio.wait_for(started.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancelled.is_set()


# -- streaming --------------------------------------------------------------------------------


def _sse(*events: Any) -> bytes:
    out = b""
    for event in events:
        out += (
            b"data: " + (event if isinstance(event, bytes) else json.dumps(event).encode())
        ) + b"\n\n"
    return out


def _delta(text: str) -> dict[str, Any]:
    return {"choices": [{"delta": {"content": text}}]}


async def test_stream_yields_text_then_usage_and_skips_comments_and_empty_deltas() -> None:
    content = b": OPENROUTER PROCESSING\n\n" + _sse(
        _delta("a"),
        {"choices": [{"delta": {"content": ""}}]},
        _delta("b"),
        {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 2}},
        b"[DONE]",
    )
    llm = _llm(lambda r: httpx.Response(200, content=content))

    items = [x async for x in llm.stream("hello")]

    assert items == ["a", "b", TokenUsage(prompt_tokens=9, completion_tokens=2, total_tokens=11)]


async def test_stream_request_asks_for_streaming_and_usage() -> None:
    llm, captured = _capture()
    captured_payload: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payload.update(json.loads(request.content))
        return httpx.Response(200, content=_sse(b"[DONE]"))

    llm = _llm(handler)

    _ = [x async for x in llm.stream("hello", system_prompt="sys", max_tokens=33)]

    assert captured_payload["stream"] is True
    assert captured_payload["stream_options"] == {"include_usage": True}
    assert captured_payload["max_tokens"] == 33
    assert captured_payload["response_format"] == {"type": "json_object"}


async def test_stream_without_usage_yields_text_only() -> None:
    llm = _llm(lambda r: httpx.Response(200, content=_sse(_delta("a"), b"[DONE]")))

    assert [x async for x in llm.stream("hello")] == ["a"]


async def test_the_first_token_arrives_before_the_stream_has_finished() -> None:
    gate = asyncio.Event()

    async def body() -> AsyncIterator[bytes]:
        yield _sse(_delta("first"))
        await gate.wait()
        yield _sse(_delta("second"), b"[DONE]")

    llm = _llm(lambda r: httpx.Response(200, content=body()))
    agen = llm.stream("hello")

    assert await asyncio.wait_for(agen.__anext__(), timeout=2) == "first"
    assert not gate.is_set()
    gate.set()
    assert [c async for c in agen] == ["second"]


@pytest.mark.parametrize(
    ("event", "error"),
    [
        ({"error": {"code": 429, "message": "x"}}, LLMOverloadedError),
        ({"error": {"code": 400, "message": "x"}}, LLMRejectedError),
        ({"error": {"code": 502, "message": "x"}}, LLMUnavailableError),
        ({"choices": [{"finish_reason": "error", "delta": {"content": ""}}]}, LLMUnavailableError),
        (b"{not json", LLMUnavailableError),
        ([1, 2], LLMUnavailableError),
    ],
    ids=["429", "400", "502", "finish-error", "malformed", "wrong-shape"],
)
async def test_a_failure_inside_the_stream_ends_it_with_the_matching_error(
    event: Any, error: type[Exception]
) -> None:
    llm = _llm(lambda r: httpx.Response(200, content=_sse(_delta("a"), event)))

    seen: list[Any] = []
    with pytest.raises(error):
        async for item in llm.stream("hello"):
            seen.append(item)
    assert seen == ["a"]  # what arrived before the failure was delivered


@pytest.mark.parametrize(
    ("status", "error"),
    [(429, LLMOverloadedError), (401, LLMRejectedError), (500, LLMUnavailableError)],
)
async def test_stream_http_status_maps_like_generate(status: int, error: type[Exception]) -> None:
    llm = _llm(lambda r: httpx.Response(status, content=b"body"))

    with pytest.raises(error):
        _ = [x async for x in llm.stream("hello")]


async def test_stream_timeout_and_connection_failure() -> None:
    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("", request=request)

    def refused(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LLMTimeoutError):
        _ = [x async for x in _llm(timeout).stream("hello")]
    with pytest.raises(LLMUnavailableError):
        _ = [x async for x in _llm(refused).stream("hello")]


async def test_stream_errors_never_carry_the_key_or_the_body() -> None:
    llm = _llm(lambda r: httpx.Response(500, content=b"echo: confidential"))

    with pytest.raises(LLMUnavailableError) as exc:
        _ = [x async for x in llm.stream("hello")]

    assert KEY not in str(exc.value)
    assert "confidential" not in str(exc.value)


# -- readiness probe --------------------------------------------------------------------------


async def test_health_check_reads_the_model_list_and_never_posts_a_completion() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"data": []})

    assert await _llm(handler).health_check() is True

    assert [(r.method, r.url.path) for r in requests] == [("GET", "/api/v1/models")]
    assert "authorization" not in requests[0].headers  # the key is not needed for it


async def test_health_check_is_cached_so_readiness_polling_does_not_hit_the_api() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"data": []})

    llm = _llm(handler)
    for _ in range(5):
        assert await llm.health_check() is True

    assert calls == 1
    assert HEALTH_CACHE_SECONDS >= 10


async def test_health_check_is_false_on_failure_and_never_raises() -> None:
    def refused(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    assert await _llm(refused).health_check() is False
    assert await _llm(lambda r: httpx.Response(500)).health_check() is False


# -- factory and settings ---------------------------------------------------------------------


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
    }
    return Settings(_env_file=None, **{**base, **overrides})  # type: ignore[call-arg]


def test_build_llm_returns_an_openrouter_client_with_the_settings() -> None:
    llm = build_llm(_settings(OPENROUTER_TIMEOUT_SECONDS=33, OPENROUTER_MAX_TOKENS=222))

    assert isinstance(llm, OpenRouterLLM)
    assert llm.model_name == MODEL
    assert llm.base_url == "https://openrouter.ai/api/v1"
    assert llm.timeout_seconds == 33
    assert llm.default_max_tokens == 222
    assert llm.min_output_tokens == 0
    assert build_llm(_settings(OPENROUTER_MIN_OUTPUT_TOKENS=1024)).min_output_tokens == 1024  # type: ignore[attr-defined]


def test_a_missing_key_is_refused_at_start_up_without_naming_any_key() -> None:
    with pytest.raises(ConfigError, match="OPENROUTER_API_KEY"):
        build_llm(_settings(OPENROUTER_API_KEY=""))
    with pytest.raises(ConfigError, match="OPENROUTER_API_KEY"):
        build_llm(_settings(OPENROUTER_API_KEY="   "))


@pytest.mark.parametrize("model", ["llama3.2:3b", "qwen2.5:3b", ""])
def test_a_model_that_is_not_an_openrouter_id_is_refused(model: str) -> None:
    """The default LLM_MODEL is an Ollama tag; it must not reach OpenRouter and burn a request."""
    with pytest.raises(ConfigError, match="OpenRouter model id"):
        build_llm(_settings(LLM_MODEL=model))


def test_the_error_message_never_contains_the_key() -> None:
    with pytest.raises(ConfigError) as exc:
        build_llm(_settings(LLM_MODEL="llama3.2:3b"))

    assert KEY not in str(exc.value)


def test_the_judge_fallback_and_guard_can_use_openrouter() -> None:
    settings = _settings(
        JUDGE_PROVIDER="openrouter",
        JUDGE_MODEL="vendor/judge:free",
        LLM_FALLBACK_PROVIDER="openrouter",
        LLM_FALLBACK_MODEL="vendor/other:free",
        GUARD_LLM_PROVIDER="openrouter",
        GUARD_LLM_MODEL="vendor/guard:free",
    )

    judge = build_judge(settings)
    fallback = build_fallback_llm(settings)
    guard = build_guard_llm(settings)

    assert isinstance(judge, OpenRouterLLM) and judge.model_name == "vendor/judge:free"
    assert isinstance(fallback, OpenRouterLLM) and fallback.model_name == "vendor/other:free"
    assert isinstance(guard, OpenRouterLLM) and guard.model_name == "vendor/guard:free"


def test_judge_guard_and_fallback_need_an_openrouter_model_id_too() -> None:
    with pytest.raises(ConfigError, match="JUDGE_PROVIDER"):
        build_judge(_settings(JUDGE_PROVIDER="openrouter", JUDGE_MODEL="qwen2.5:3b"))
    with pytest.raises(ConfigError, match="GUARD_LLM_PROVIDER"):
        build_guard_llm(_settings(GUARD_LLM_PROVIDER="openrouter", GUARD_LLM_MODEL=""))


def test_the_fallback_provider_setting_accepts_openrouter_but_not_the_same_model() -> None:
    _settings(LLM_FALLBACK_PROVIDER="openrouter", LLM_FALLBACK_MODEL="vendor/other:free")
    with pytest.raises(ValueError, match="must differ"):
        _settings(LLM_FALLBACK_PROVIDER="openrouter", LLM_FALLBACK_MODEL=MODEL)
    with pytest.raises(ValueError, match="openrouter"):
        _settings(LLM_FALLBACK_PROVIDER="somewhere-else", LLM_FALLBACK_MODEL="x/y")


def test_an_unknown_provider_error_lists_openrouter() -> None:
    with pytest.raises(ConfigError, match="openrouter"):
        build_llm(_settings(LLM_PROVIDER="nonsense"))


def test_the_settings_default_to_no_key_and_the_public_endpoint() -> None:
    settings = _settings(LLM_PROVIDER="fake", OPENROUTER_API_KEY="")

    assert settings.OPENROUTER_API_KEY == ""
    assert settings.OPENROUTER_BASE_URL == "https://openrouter.ai/api/v1"
