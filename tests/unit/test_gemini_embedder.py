"""Unit tests for the Gemini embedder and its factory and config wiring (D-178). No network.

An ``httpx.MockTransport`` stands in for the Gemini API. The key used here is a made-up string.
The one ``live`` test calls the real API and runs only when GEMINI_API_KEY is in the environment.
"""

import asyncio
import json
import logging
import math
import os
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from kb.config import Settings
from kb.domain.protocols import (
    EmbedderUnavailableError,
    LLMOverloadedError,
    LLMRejectedError,
    LLMTimeoutError,
)
from kb.ingestion.tokens import ApproxTokenCounter, counter_for, embedder_input_limit
from kb.llm.factory import ConfigError, build_embedder
from kb.llm.gemini import TASK_DOCUMENT, TASK_QUERY, GeminiEmbedder

KEY = "gm-test-not-a-real-key-0123456789"
MODEL = "gemini-embedding-001"
DIM = 4


def _vec(seed: float, dim: int = DIM) -> list[float]:
    return [seed * (i + 1) for i in range(dim)]


def _ok(request: httpx.Request, dim: int = DIM) -> httpx.Response:
    body = json.loads(request.content)
    return httpx.Response(
        200,
        json={"embeddings": [{"values": _vec(i + 1.0, dim)} for i in range(len(body["requests"]))]},
    )


class _Recorder:
    """Records requests and answers with a scripted sequence of responses (then 200s)."""

    def __init__(self, script: list[Callable[[httpx.Request], httpx.Response]] | None = None):
        self.requests: list[httpx.Request] = []
        self.script = list(script or [])

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.script:
            return self.script.pop(0)(request)
        return _ok(request)

    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.requests]


def _embedder(rec: _Recorder, **kwargs: Any) -> tuple[GeminiEmbedder, list[float]]:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    defaults: dict[str, Any] = {"batch_size": 3, "max_retries": 2}
    emb = GeminiEmbedder(
        api_key=KEY,
        model_name=MODEL,
        dimension=DIM,
        transport=httpx.MockTransport(rec),
        sleep=fake_sleep,
        **{**defaults, **kwargs},
    )
    return emb, sleeps


def _status(code: int, headers: dict[str, str] | None = None) -> Callable[..., httpx.Response]:
    return lambda _r: httpx.Response(
        code, json={"error": {"message": "echo of input"}}, headers=headers
    )


def test_passages_are_sent_as_retrieval_documents_with_the_dimension_and_key_header() -> None:
    rec = _Recorder()
    emb, _ = _embedder(rec)

    asyncio.run(emb.embed(["alpha", "beta"]))

    (request,) = rec.requests
    assert request.url.path.endswith(f"/models/{MODEL}:batchEmbedContents")
    assert request.headers["x-goog-api-key"] == KEY
    assert KEY not in str(request.url)
    items = rec.bodies()[0]["requests"]
    assert [i["content"]["parts"][0]["text"] for i in items] == ["alpha", "beta"]
    assert {i["taskType"] for i in items} == {TASK_DOCUMENT}
    assert {i["outputDimensionality"] for i in items} == {DIM}
    assert {i["model"] for i in items} == {f"models/{MODEL}"}


def test_a_query_is_sent_as_a_retrieval_query_with_no_prefix() -> None:
    rec = _Recorder()
    emb, _ = _embedder(rec)

    asyncio.run(emb.embed_query("what is the refund policy?"))

    (item,) = rec.bodies()[0]["requests"]
    assert item["taskType"] == TASK_QUERY
    assert item["content"]["parts"][0]["text"] == "what is the refund policy?"


def test_vectors_come_back_l2_normalized_in_input_order() -> None:
    emb, _ = _embedder(_Recorder())

    vectors = asyncio.run(emb.embed(["a", "b"]))

    assert all(math.isclose(math.sqrt(sum(v * v for v in vec)), 1.0) for vec in vectors)
    assert vectors[0] == pytest.approx(vectors[1])  # same direction, different scale
    query = asyncio.run(emb.embed_query("q"))
    assert math.isclose(math.sqrt(sum(v * v for v in query)), 1.0)


def test_large_inputs_are_split_into_batches() -> None:
    rec = _Recorder()
    emb, _ = _embedder(rec, batch_size=3)

    vectors = asyncio.run(emb.embed([f"t{i}" for i in range(7)]))

    assert [len(b["requests"]) for b in rec.bodies()] == [3, 3, 1]
    assert len(vectors) == 7


def test_empty_input_makes_no_request() -> None:
    rec = _Recorder()
    emb, _ = _embedder(rec)

    assert asyncio.run(emb.embed([])) == []
    assert rec.requests == []


def test_a_rate_limit_is_retried_honouring_retry_after_then_succeeds() -> None:
    rec = _Recorder([_status(429, {"Retry-After": "7"}), _status(503)])
    emb, sleeps = _embedder(rec, max_retries=2)

    vectors = asyncio.run(emb.embed(["a"]))

    assert len(vectors) == 1
    assert len(rec.requests) == 3
    assert sleeps[0] == 7.0
    assert 0 < sleeps[1] <= 30.0


def test_a_timeout_is_retried_while_ingesting() -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    rec = _Recorder([boom])
    emb, sleeps = _embedder(rec)

    assert len(asyncio.run(emb.embed(["a"]))) == 1
    assert len(rec.requests) == 2 and len(sleeps) == 1


def test_running_out_of_retries_raises_embedder_unavailable() -> None:
    rec = _Recorder([_status(500)] * 3)
    emb, _ = _embedder(rec, max_retries=2)

    with pytest.raises(EmbedderUnavailableError, match="HTTP 500"):
        asyncio.run(emb.embed(["a"]))
    assert len(rec.requests) == 3


def test_a_refused_request_is_not_retried() -> None:
    rec = _Recorder([_status(400)])
    emb, sleeps = _embedder(rec)

    with pytest.raises(EmbedderUnavailableError, match="HTTP 400"):
        asyncio.run(emb.embed(["a"]))
    assert len(rec.requests) == 1 and sleeps == []


def test_a_query_makes_one_attempt_and_raises_the_mapped_error() -> None:
    """The resilience layer owns query retries; the adapter must not multiply them."""
    rec = _Recorder([_status(429)])
    emb, sleeps = _embedder(rec)
    with pytest.raises(LLMOverloadedError):
        asyncio.run(emb.embed_query("q"))
    assert len(rec.requests) == 1 and sleeps == []

    emb, _ = _embedder(_Recorder([_status(403)]))
    with pytest.raises(LLMRejectedError):
        asyncio.run(emb.embed_query("q"))

    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("slow", request=request)

    emb, _ = _embedder(_Recorder([boom]))
    with pytest.raises(LLMTimeoutError):
        asyncio.run(emb.embed_query("q"))


@pytest.mark.parametrize(
    "body",
    [
        {"embeddings": [{"values": [1.0, 2.0]}]},  # wrong dimension
        {"embeddings": []},  # wrong count
        {"nothing": True},
        {"embeddings": [{"values": ["x", 1, 2, 3]}]},
        {"embeddings": [{"values": [0.0, 0.0, 0.0, 0.0]}]},
    ],
)
def test_a_malformed_reply_raises_embedder_unavailable(body: dict[str, Any]) -> None:
    emb, _ = _embedder(_Recorder([lambda _r: httpx.Response(200, json=body)]))

    with pytest.raises(EmbedderUnavailableError):
        asyncio.run(emb.embed(["a"]))


def test_the_key_and_the_reply_body_never_reach_logs_or_errors(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    rec = _Recorder([_status(503), _status(401)])
    emb, _ = _embedder(rec)

    with pytest.raises(EmbedderUnavailableError) as info:
        asyncio.run(emb.embed(["secret document text"]))

    text = caplog.text + str(info.value) + repr(emb)
    assert KEY not in text
    assert "echo of input" not in text
    assert "secret document text" not in text


def test_token_counting_falls_back_to_the_estimate_and_reports_the_input_limit() -> None:
    emb, _ = _embedder(_Recorder())

    assert isinstance(counter_for(emb), ApproxTokenCounter)
    assert embedder_input_limit(emb) == 2048
    assert emb.dimension == DIM and emb.model_name == MODEL


def _settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "DATABASE_URL": "postgresql+psycopg://u:p@localhost:5433/kb",
        "REDIS_URL": "redis://localhost:6379/0",
        "JWT_SECRET": "test-secret-key-minimum-32-chars-long",
        "APP_ENV": "test",
        "EMBEDDING_DIM": 768,
        "EMBEDDING_PROVIDER": "gemini",
        "EMBEDDING_MODEL": MODEL,
        "EMBEDDING_QUERY_PREFIX": "",
        "GEMINI_API_KEY": KEY,
    }
    return Settings(_env_file=None, **{**base, **overrides})  # type: ignore[call-arg]


def test_build_embedder_returns_a_gemini_embedder_with_the_settings() -> None:
    emb = build_embedder(_settings(GEMINI_EMBED_BATCH_SIZE=20))

    assert isinstance(emb, GeminiEmbedder)
    assert emb.model_name == MODEL and emb.dimension == 768


def test_a_missing_gemini_key_is_refused_at_start_up() -> None:
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        build_embedder(_settings(GEMINI_API_KEY=" "))
    with pytest.raises(ConfigError, match="EMBEDDING_MODEL"):
        build_embedder(_settings(EMBEDDING_MODEL=""))


def test_a_query_prefix_is_refused_with_the_gemini_embedder() -> None:
    with pytest.raises(ValueError, match="EMBEDDING_QUERY_PREFIX must be empty"):
        _settings(EMBEDDING_QUERY_PREFIX="Represent this sentence: ")


@pytest.mark.live
@pytest.mark.skipif(not os.environ.get("GEMINI_API_KEY"), reason="GEMINI_API_KEY is not set")
def test_live_gemini_returns_768_unit_vectors_that_rank_the_relevant_passage_first() -> None:
    emb = GeminiEmbedder(
        api_key=os.environ["GEMINI_API_KEY"], model_name=MODEL, dimension=768, max_retries=2
    )
    passages = [
        "Refunds are issued within 14 days of a return being received.",
        "The office cafeteria opens at 8 am and serves breakfast until 10.",
    ]
    docs = asyncio.run(emb.embed(passages))
    query = asyncio.run(emb.embed_query("How long does a refund take?"))

    assert all(len(v) == 768 for v in [*docs, query])
    scores = [sum(a * b for a, b in zip(query, d, strict=True)) for d in docs]
    assert scores[0] > scores[1]
