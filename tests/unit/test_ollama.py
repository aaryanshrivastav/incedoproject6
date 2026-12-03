"""Unit tests for the Ollama adapter request payload and factory wiring (no network)."""

import asyncio
import json
from typing import Any

import httpx
import pytest

from kb.config import Settings
from kb.domain.protocols import LLMTimeoutError, LLMUnavailableError
from kb.llm.factory import build_judge, build_llm
from kb.llm.ollama import OllamaLLM


def _ok_reply(**fields: Any) -> httpx.Response:
    return httpx.Response(
        200, json={"response": "{}", "prompt_eval_count": 3, "eval_count": 2, **fields}
    )


def _capture(llm_kwargs: dict[str, Any] | None = None) -> tuple[OllamaLLM, dict[str, Any]]:
    """Build an OllamaLLM on a mock transport that records the request it receives."""
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["payload"] = json.loads(request.content)
        captured["timeout"] = request.extensions["timeout"]
        return _ok_reply()

    llm = OllamaLLM(model="m", transport=httpx.MockTransport(handler), **(llm_kwargs or {}))
    return llm, captured


async def test_generate_payload_sets_json_mode_num_ctx_and_keep_alive() -> None:
    """Every generate() request carries format=json, num_ctx and keep_alive."""
    llm, captured = _capture({"num_ctx": 8192, "keep_alive": "30m"})

    await llm.generate("hello", system_prompt="sys", temperature=0.2, max_tokens=50)

    payload = captured["payload"]
    assert captured["url"].endswith("/api/generate")
    assert payload["format"] == "json"
    assert payload["keep_alive"] == "30m"
    assert payload["stream"] is False
    assert payload["system"] == "sys"
    assert payload["options"] == {"temperature": 0.2, "num_ctx": 8192, "num_predict": 50}


async def test_generate_payload_omits_system_prompt_when_unset() -> None:
    """No system prompt means no system key is sent."""
    llm, captured = _capture()

    await llm.generate("hello")

    payload = captured["payload"]
    assert "system" not in payload
    assert payload["options"]["num_ctx"] == 4096
    assert payload["keep_alive"] == "5m"
    assert payload["format"] == "json"


async def test_default_token_cap_applies_when_the_call_sets_no_limit() -> None:
    """A call without max_tokens still gets num_predict, so a rambling model stops."""
    llm, captured = _capture({"default_max_tokens": 333})

    await llm.generate("hello")

    assert captured["payload"]["options"]["num_predict"] == 333


async def test_explicit_max_tokens_wins_over_the_default_cap() -> None:
    """A caller's own max_tokens replaces the adapter default, even when it is larger."""
    llm, captured = _capture({"default_max_tokens": 333})

    await llm.generate("hello", max_tokens=2000)

    assert captured["payload"]["options"]["num_predict"] == 2000


def test_default_token_cap_is_1024() -> None:
    """Without configuration the adapter caps output at 1024 tokens."""
    assert OllamaLLM().default_max_tokens == 1024


async def test_generate_uses_configured_socket_timeout() -> None:
    """generate() applies timeout_seconds to the HTTP call instead of a hard-coded 120."""
    llm, captured = _capture({"timeout_seconds": 7})

    await llm.generate("hello")

    assert captured["timeout"]["read"] == 7


async def test_generate_maps_usage_from_ollama_counts() -> None:
    """Token usage comes from Ollama's prompt_eval_count and eval_count."""
    llm, _ = _capture()

    res = await llm.generate("hello")

    assert (res.usage.prompt_tokens, res.usage.completion_tokens) == (3, 2)
    assert res.usage.total_tokens == 5
    assert res.model == "m"


async def test_generate_http_error_becomes_runtime_error_without_leaking_the_body() -> None:
    """A non-2xx reply raises RuntimeError and does not echo the response body."""
    llm = OllamaLLM(
        model="m",
        transport=httpx.MockTransport(lambda r: httpx.Response(500, content=b"secret-detail")),
    )

    with pytest.raises(RuntimeError, match="connection error") as exc:
        await llm.generate("hello")
    assert "secret-detail" not in str(exc.value)


async def test_generate_connection_failure_becomes_runtime_error() -> None:
    """A transport failure (daemon down) is converted to RuntimeError."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    llm = OllamaLLM(model="m", transport=httpx.MockTransport(handler))
    with pytest.raises(RuntimeError, match="connection error"):
        await llm.generate("hello")


async def test_timeout_error_message_names_the_error_type() -> None:
    """httpx timeouts have an empty message, so the RuntimeError must name the type."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("", request=request)

    llm = OllamaLLM(model="m", transport=httpx.MockTransport(handler))
    with pytest.raises(RuntimeError, match="ReadTimeout"):
        await llm.generate("hello")


async def test_generate_read_timeout_raises_llm_timeout_error() -> None:
    """A socket timeout becomes LLMTimeoutError, which the API maps to 504 (audit C1)."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("", request=request)

    llm = OllamaLLM(model="m", transport=httpx.MockTransport(handler))
    with pytest.raises(LLMTimeoutError):
        await llm.generate("hello")


@pytest.mark.parametrize(
    "handler",
    [
        lambda r: httpx.Response(500, content=b"boom"),
        lambda r: httpx.Response(200, content=b"<html>"),
        lambda r: httpx.Response(200, json=["not", "a", "dict"]),
    ],
    ids=["http-500", "non-json", "wrong-shape"],
)
async def test_generate_upstream_failures_raise_llm_unavailable_error(handler: Any) -> None:
    """Non-2xx, non-JSON and wrong-shape replies become LLMUnavailableError (mapped to 502)."""
    llm = OllamaLLM(model="m", transport=httpx.MockTransport(handler))
    with pytest.raises(LLMUnavailableError):
        await llm.generate("hello")


async def test_generate_connection_failure_raises_llm_unavailable_error() -> None:
    """A refused connection is an upstream failure, not a timeout."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    llm = OllamaLLM(model="m", transport=httpx.MockTransport(handler))
    with pytest.raises(LLMUnavailableError):
        await llm.generate("hello")


async def test_generate_non_json_body_raises_runtime_error() -> None:
    """A 200 reply that is not JSON raises a clear RuntimeError."""
    llm = OllamaLLM(
        model="m", transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"<html>"))
    )
    with pytest.raises(RuntimeError, match="non-JSON"):
        await llm.generate("hello")


async def test_cancelling_generate_cancels_the_in_flight_request() -> None:
    """Cancelling the awaiting task cancels the HTTP call instead of leaving a thread running."""
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        started.set()
        try:
            await asyncio.sleep(60)  # the model is "still generating"
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return _ok_reply()

    llm = OllamaLLM(model="m", transport=httpx.MockTransport(handler))
    task = asyncio.create_task(llm.generate("hello"))
    await asyncio.wait_for(started.wait(), timeout=2)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert cancelled.is_set()


async def test_generate_timeout_is_enforced_by_the_query_budget_wrapper() -> None:
    """asyncio.wait_for around generate() stops a stalled call promptly (the C-3 budget)."""

    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(60)
        return _ok_reply()

    llm = OllamaLLM(model="m", transport=httpx.MockTransport(handler))
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(llm.generate("hello"), timeout=0.2)


def test_timeout_defaults_to_previous_hard_coded_value() -> None:
    """Without configuration the adapter keeps today's 120 second socket timeout."""
    assert OllamaLLM().timeout_seconds == 120


def _ollama_settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://kb:kb@localhost:5432/kb")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
    monkeypatch.setenv("JWT_SECRET", "secret")
    monkeypatch.setenv("EMBEDDING_DIM", "768")
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("JUDGE_PROVIDER", "ollama")
    monkeypatch.setenv("JUDGE_MODEL", "judge-model")
    monkeypatch.setenv("OLLAMA_NUM_CTX", "8192")
    monkeypatch.setenv("OLLAMA_KEEP_ALIVE", "30m")
    monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", "240")
    # The socket timeout must not be shorter than the query budget (D-064).
    monkeypatch.setenv("QUERY_TIMEOUT_SECONDS", "240")
    monkeypatch.setenv("OLLAMA_MAX_TOKENS", "512")
    return Settings(_env_file=None)


def test_build_llm_passes_ollama_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """The generation LLM receives OLLAMA_NUM_CTX and OLLAMA_KEEP_ALIVE."""
    llm = build_llm(_ollama_settings(monkeypatch))
    assert isinstance(llm, OllamaLLM)
    assert llm.num_ctx == 8192
    assert llm.keep_alive == "30m"
    assert llm.timeout_seconds == 240
    assert llm.default_max_tokens == 512


def test_build_judge_passes_ollama_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """The judge LLM receives the same context and keep-alive settings."""
    judge = build_judge(_ollama_settings(monkeypatch))
    assert isinstance(judge, OllamaLLM)
    assert judge.model == "judge-model"
    assert judge.num_ctx == 8192
    assert judge.keep_alive == "30m"
    assert judge.timeout_seconds == 240
    assert judge.default_max_tokens == 512
