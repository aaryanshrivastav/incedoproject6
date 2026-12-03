"""Unit tests for OllamaLLM.stream(): incremental delivery, payload, errors, cancellation.

No network: an httpx.MockTransport stands in for the Ollama daemon.
"""

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest

from kb.domain.protocols import LLMTimeoutError, LLMUnavailableError, TokenUsage
from kb.llm.ollama import OllamaLLM


def _line(**fields: Any) -> bytes:
    return json.dumps(fields).encode() + b"\n"


def _llm(handler: Callable[[httpx.Request], httpx.Response], **kwargs: Any) -> OllamaLLM:
    return OllamaLLM(model="m", transport=httpx.MockTransport(handler), **kwargs)


async def test_first_token_arrives_before_generation_finishes() -> None:
    """The caller gets token 1 while the server is still producing token 2 (audit H1)."""
    gate = asyncio.Event()

    async def body() -> AsyncIterator[bytes]:
        yield _line(response="first ")
        await gate.wait()  # the model is "still generating"
        yield _line(response="second", done=True)

    llm = _llm(lambda request: httpx.Response(200, content=body()))
    agen = llm.stream("hello")

    first = await asyncio.wait_for(agen.__anext__(), timeout=2)
    assert first == "first "
    assert not gate.is_set()  # delivered before the rest of the answer existed

    gate.set()
    assert [c async for c in agen] == ["second"]


async def test_stream_concatenates_chunks_and_skips_empty_lines() -> None:
    """Blank lines and chunks without text are ignored; text chunks keep their order."""
    content = _line(response="a") + b"\n" + _line(response="") + _line(response="b", done=True)
    llm = _llm(lambda request: httpx.Response(200, content=content))

    assert "".join([c async for c in llm.stream("hello")]) == "ab"


async def test_stream_ends_with_usage_from_the_final_line() -> None:
    """Ollama's done line carries the token counts; they arrive last as one TokenUsage."""
    content = (
        _line(response="a")
        + _line(response="b")
        + _line(response="", done=True, prompt_eval_count=120, eval_count=2)
    )
    llm = _llm(lambda request: httpx.Response(200, content=content))

    items = [x async for x in llm.stream("hello")]

    assert items == ["a", "b", TokenUsage(prompt_tokens=120, completion_tokens=2, total_tokens=122)]


async def test_stream_usage_arrives_after_the_last_text_not_before() -> None:
    """Text is delivered as it is produced; usage is only known once generation has ended."""
    gate = asyncio.Event()

    async def body() -> AsyncIterator[bytes]:
        yield _line(response="first")
        await gate.wait()
        yield _line(response="", done=True, prompt_eval_count=5, eval_count=1)

    llm = _llm(lambda request: httpx.Response(200, content=body()))
    agen = llm.stream("hello")

    assert await asyncio.wait_for(agen.__anext__(), timeout=2) == "first"
    gate.set()
    assert await agen.__anext__() == TokenUsage(
        prompt_tokens=5, completion_tokens=1, total_tokens=6
    )


async def test_stream_without_counts_yields_no_usage_item() -> None:
    """A done line with no (or non-integer) counts yields text only; nothing is invented."""
    content = _line(response="a") + _line(response="", done=True, eval_count="n/a")
    llm = _llm(lambda request: httpx.Response(200, content=content))

    assert [x async for x in llm.stream("hello")] == ["a"]


async def test_stream_payload_matches_generate_options() -> None:
    """stream() sends JSON mode, num_ctx, keep_alive and stream=true to /api/generate."""
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["payload"] = json.loads(request.content)
        seen["timeout"] = request.extensions["timeout"]
        return httpx.Response(200, content=_line(response="{}", done=True))

    llm = _llm(handler, num_ctx=2048, keep_alive="1h", timeout_seconds=9)
    _ = [c async for c in llm.stream("hello", system_prompt="sys", max_tokens=9)]

    payload = seen["payload"]
    assert seen["url"].endswith("/api/generate")
    assert payload["stream"] is True
    assert payload["format"] == "json"
    assert payload["keep_alive"] == "1h"
    assert payload["system"] == "sys"
    assert payload["options"] == {"temperature": 0.0, "num_ctx": 2048, "num_predict": 9}
    assert seen["timeout"]["read"] == 9


async def test_stream_applies_the_default_token_cap() -> None:
    """stream() also caps output when the call sets no max_tokens."""
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["payload"] = json.loads(request.content)
        return httpx.Response(200, content=_line(response="{}", done=True))

    llm = _llm(handler, default_max_tokens=222)
    _ = [c async for c in llm.stream("hello")]

    assert seen["payload"]["options"]["num_predict"] == 222


async def test_http_error_becomes_runtime_error_without_leaking_the_body() -> None:
    """A non-2xx reply raises RuntimeError; the response body is not echoed into the message."""
    llm = _llm(lambda request: httpx.Response(500, content=b"secret-internal-detail"))

    with pytest.raises(RuntimeError, match="streaming connection error") as exc:
        _ = [c async for c in llm.stream("hello")]
    assert "secret-internal-detail" not in str(exc.value)


async def test_connection_failure_becomes_runtime_error() -> None:
    """A transport failure (daemon down) is converted to the adapter's RuntimeError."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(RuntimeError, match="streaming connection error"):
        _ = [c async for c in _llm(handler).stream("hello")]


async def test_error_line_mid_stream_is_raised_not_swallowed() -> None:
    """An {"error": ...} line from Ollama fails the stream instead of yielding an empty answer."""
    content = _line(response="partial") + _line(error="model runner crashed")
    llm = _llm(lambda request: httpx.Response(200, content=content))

    seen: list[str] = []
    with pytest.raises(RuntimeError, match="model runner crashed"):
        async for chunk in llm.stream("hello"):
            seen.append(chunk)
    assert seen == ["partial"]


async def test_stream_read_timeout_raises_llm_timeout_error() -> None:
    """A socket timeout while streaming becomes LLMTimeoutError (mapped to 504)."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("", request=request)

    with pytest.raises(LLMTimeoutError):
        _ = [c async for c in _llm(handler).stream("hello")]


@pytest.mark.parametrize(
    "content",
    [b"not json\n", _line(response="partial") + _line(error="model runner crashed")],
    ids=["malformed-line", "error-line"],
)
async def test_stream_upstream_failures_raise_llm_unavailable_error(content: bytes) -> None:
    """A malformed line or an error line from Ollama is an upstream failure (mapped to 502)."""
    llm = _llm(lambda request: httpx.Response(200, content=content))

    with pytest.raises(LLMUnavailableError):
        _ = [c async for c in llm.stream("hello")]


async def test_stream_connection_failure_raises_llm_unavailable_error() -> None:
    """A refused connection while streaming is an upstream failure, not a timeout."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LLMUnavailableError):
        _ = [c async for c in _llm(handler).stream("hello")]


async def test_malformed_line_raises_runtime_error() -> None:
    """A line that is not JSON raises a clear RuntimeError."""
    llm = _llm(lambda request: httpx.Response(200, content=b"not json\n"))

    with pytest.raises(RuntimeError, match="malformed stream line"):
        _ = [c async for c in llm.stream("hello")]


class _TrackedStream(httpx.AsyncByteStream):
    """Response body that records aclose(), like a real connection being released."""

    def __init__(self) -> None:
        self.closed = asyncio.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield _line(response="x")
        await asyncio.sleep(60)  # the model keeps generating
        yield _line(response="never", done=True)

    async def aclose(self) -> None:
        self.closed.set()


async def test_closing_the_stream_closes_the_connection() -> None:
    """Abandoning the iterator closes the response so Ollama stops generating."""
    body = _TrackedStream()
    llm = _llm(lambda request: httpx.Response(200, stream=body))
    agen = llm.stream("hello")
    assert await agen.__anext__() == "x"
    assert not body.closed.is_set()

    await agen.aclose()  # what happens when the API client disconnects

    assert body.closed.is_set()
