"""Phase 7.2 through the real API: retries, fallback, degradation, backpressure and readiness.

The app, Postgres and Redis are real; the models are fakes wrapped in the fault injector, which is
deterministic. The client must never be able to tell that a fallback served its answer, a guard is
never weakened by a retry or a fallback, and every refusal of service is an honest 503.
"""

import asyncio
import json
import re
import tempfile
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
import pytest_asyncio
import redis.asyncio as aioredis
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import kb.api.app as app_module
from kb.api.app import create_app
from kb.api.auth import issue_hs256_token
from kb.config import Settings
from kb.db.models import MessageModel
from kb.domain.models import DocumentScope
from kb.domain.protocols import LLMResponse, TokenUsage
from kb.guardrails.canary import get_canary
from kb.ingestion.pipeline import IngestionPipeline, IngestRequest
from kb.llm.fakes import FakeEmbedder, FakeLLM, FakeReranker
from kb.llm.faults import FaultPlan, FaultyEmbedder, FaultyLLM, FaultyReranker
from kb.llm.resilience import Resilience, ResilienceConfig
from kb.observability import metrics as obs_metrics
from kb.observability import tracing as obs_tracing
from kb.observability.cost import PricingTable
from tests.integration.helpers import create_test_hub
from tests.integration.test_api_query_sse_conv_feedback import _parse_sse_events

SECRET = "test-secret-key-minimum-32-chars-long"
FACT = "Employees accrue twenty vacation days per year."
QUESTION = {"question": "How many vacation days do employees accrue?"}


def make_settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "DATABASE_URL": "postgresql+psycopg://kb:kb@localhost:5433/kb",
        "REDIS_URL": "redis://localhost:6379/0",
        "JWT_SECRET": SECRET,
        "EMBEDDING_DIM": 768,
        "EMBEDDING_PROVIDER": "fake",
        "LLM_PROVIDER": "fake",
        "GUARD_LLM_PROVIDER": "fake",
        "RERANKER_PROVIDER": "fake",
        "APP_ENV": "test",
        "REFUSAL_MIN_VECTOR_SIMILARITY": None,
        "GROUNDING_CHECK": "off",
        "INJECTION_CLASSIFIER": "none",
        "GOOGLE_CLIENT_ID": "",
        "SHARED_ORG_ID": "",
        "JWT_ISSUER": "kb-api",
        "JWT_AUDIENCE": "kb-client",
        "QUERY_TIMEOUT_SECONDS": 30,
        "STREAM_MODE": "validated",
        "GUARD_ENABLED": False,  # the guard models take seconds to load; guards have own tests
        "LLM_BACKOFF_BASE_SECONDS": 0.01,
        "LLM_BACKOFF_CAP_SECONDS": 0.02,
        "LLM_ANSWER_TIMEOUT_SECONDS": 5.0,
        "LLM_REWRITE_TIMEOUT_SECONDS": 5.0,
        "LLM_BREAKER_FAILURE_THRESHOLD": 50,
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)


def counter(name: str, **labels: str) -> float:
    metrics = obs_metrics.current()
    assert metrics is not None
    value = metrics.registry.get_sample_value(name, labels)
    return 0.0 if value is None else value


@dataclass
class Stack:
    sf: async_sessionmaker[AsyncSession]
    redis: Any
    org: UUID
    hub: UUID
    headers: dict[str, str]
    session: AsyncSession

    def build(self, settings: Settings, **kwargs: Any) -> Any:
        kwargs.setdefault("embedder", FakeEmbedder(dimension=768))
        kwargs.setdefault("reranker", FakeReranker())
        kwargs.setdefault("llm", FakeLLM())
        return create_app(settings, session_factory=self.sf, redis_client=self.redis, **kwargs)

    def client(self, app: Any) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        )

    async def ask(self, client: httpx.AsyncClient, **extra: Any) -> httpx.Response:
        return await client.post(
            f"/v1/hubs/{self.hub}/query", json={**QUESTION, **extra}, headers=self.headers
        )

    async def message_count(self) -> int:
        self.session.expire_all()
        return int((await self.session.execute(select(func.count(MessageModel.id)))).scalar_one())


@pytest_asyncio.fixture
async def stack(db_session: AsyncSession) -> AsyncIterator[Stack]:
    org = uuid4()
    hub = await create_test_hub(db_session, org, "handbook")
    await db_session.commit()
    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "handbook.html"
        path.write_bytes(f"<html><body><h1>Handbook</h1><p>{FACT}</p></body></html>".encode())
        await IngestionPipeline(
            embedder=FakeEmbedder(dimension=768), session_factory=sf
        ).ingest_file(
            path,
            IngestRequest(org_id=org, hub_name="handbook", scope=DocumentScope.HUB, acl_tags=[]),
        )
    token = issue_hs256_token(
        settings=make_settings(),
        user_id="reader-1",
        org_id=org,
        hubs=[hub.id],
        tags=[],
        roles=["reader"],
    )
    try:
        yield Stack(sf, redis_client, org, hub.id, {"Authorization": f"Bearer {token}"}, db_session)
    finally:
        await redis_client.aclose()
        obs_metrics.install(None)
        obs_tracing.install(None)


def fake(name: str = "primary-model") -> FakeLLM:
    return FakeLLM(model_name=name)


def sse_events(resp: httpx.Response) -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    for name, data in _parse_sse_events(resp.text):
        if name and name != ":":
            out.append((name, json.loads(data) if data else {}))
    return out


# -- retries and fallback --------------------------------------------------------------------


@pytest.mark.integration
async def test_a_timed_out_attempt_is_retried_and_the_user_gets_the_answer(stack: Stack) -> None:
    llm = FaultyLLM(fake(), FaultPlan(script=["timeout", "ok"]))
    app = stack.build(make_settings(), llm=llm)
    async with stack.client(app) as client:
        resp = await stack.ask(client)

    assert resp.status_code == 200, resp.text
    assert resp.json()["refusal"] is False and resp.json()["citations"]
    assert llm.calls == 2
    assert counter("kb_llm_retries_total", purpose="answer", reason="timeout") == 1.0


@pytest.mark.integration
async def test_a_refused_request_is_not_retried_and_is_a_clean_502(stack: Stack) -> None:
    llm = FaultyLLM(fake(), FaultPlan(default="rejected"))
    app = stack.build(make_settings(), llm=llm)
    async with stack.client(app) as client:
        resp = await stack.ask(client)

    assert resp.status_code == 502
    assert resp.json()["error"]["code"] == "upstream_error"
    assert llm.calls == 1
    assert "injected" not in resp.text  # no provider detail reaches the client


@pytest.mark.integration
async def test_exhausted_retries_use_the_fallback_and_the_client_cannot_tell(stack: Stack) -> None:
    primary = FaultyLLM(fake(), FaultPlan(default="server_error"))
    fallback = fake("fallback-model")
    app = stack.build(make_settings(), llm=primary, fallback_llm=fallback)
    async with stack.client(app) as client:
        resp = await stack.ask(client)
        normal = await stack.ask(client)  # a second call: the breaker is not open yet

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["refusal"] is False and body["citations"]
    assert "fallback" not in resp.text.lower()  # nothing in the response names the fallback
    assert set(body) == set(normal.json())  # same shape as any other answer
    assert primary.calls >= 2
    assert counter("kb_llm_fallback_total", purpose="answer") >= 1.0


class _Compromised:
    """A fallback model that was talked into leaking the system prompt's canary."""

    model_name = "fallback-model"

    def _reply(self, prompt: str) -> str:
        label = re.search(r'<chunk id="([A-Za-z0-9_-]+)"', prompt)
        assert label is not None
        return json.dumps(
            {
                "answer": f"The marker is {get_canary()} [[chunk:{label.group(1)}]].",
                "citations": [label.group(1)],
                "refusal": False,
                "refusal_reason": None,
            }
        )

    async def generate(self, prompt: str, **_: Any) -> LLMResponse:
        return LLMResponse(content=self._reply(prompt), usage=TokenUsage(), model=self.model_name)

    async def stream(self, prompt: str, **_: Any) -> AsyncIterator[str | TokenUsage]:
        yield self._reply(prompt)


@pytest.mark.integration
@pytest.mark.parametrize("stream", [False, True])
async def test_a_compromised_fallback_answer_is_still_blocked_by_the_output_guard(
    stack: Stack, stream: bool
) -> None:
    primary = FaultyLLM(fake(), FaultPlan(default="connection"))
    app = stack.build(
        make_settings(GUARD_ENABLED=True),
        llm=primary,
        fallback_llm=_Compromised(),
    )
    async with stack.client(app) as client:
        resp = await stack.ask(client, stream=stream)

    assert resp.status_code == 200, resp.text
    final: dict[str, Any]
    if stream:
        finals = [data for name, data in sse_events(resp) if name == "final"]
        assert len(finals) == 1
        final = finals[0]
    else:
        final = resp.json()
    assert final["refusal"] is True
    assert final["refusal_reason"] == "policy_blocked"
    assert get_canary() not in resp.text  # the leaked marker never reaches the client


@pytest.mark.integration
async def test_with_no_fallback_a_dead_model_is_a_clean_502_after_bounded_attempts(
    stack: Stack,
) -> None:
    llm = FaultyLLM(fake(), FaultPlan(default="connection"))
    app = stack.build(make_settings(LLM_RETRY_ATTEMPTS=3), llm=llm)
    async with stack.client(app) as client:
        resp = await stack.ask(client)

    assert resp.status_code == 502
    assert resp.json()["error"]["code"] == "upstream_error"
    assert llm.calls == 3
    assert await stack.message_count() == 0  # a failed turn stores nothing


# -- reranker and embedder --------------------------------------------------------------------


@pytest.mark.integration
async def test_a_failing_reranker_degrades_to_the_fused_order_and_is_visible_in_the_trace(
    stack: Stack,
) -> None:
    exporter = InMemorySpanExporter()
    settings = make_settings()
    telemetry = obs_tracing.Telemetry(
        enabled=True,
        hash_salt="salt",
        pricing=PricingTable.load(settings.PRICING_FILE),
        exporter=exporter,
        sync_export=True,
        settings=settings,
    )
    reranker = FaultyReranker(FakeReranker(), FaultPlan(default="connection"))
    app = stack.build(settings, reranker=reranker)
    obs_tracing.install(telemetry)  # create_app installed its own; use the capturing one
    async with stack.client(app) as client:
        resp = await stack.ask(client)

    assert resp.status_code == 200, resp.text
    assert resp.json()["refusal"] is False  # the answer still arrived, ranked by fusion
    assert counter("kb_degraded_total", component="rerank") == 1.0
    rerank_spans = [s for s in exporter.get_finished_spans() if s.name == "rerank"]
    assert rerank_spans and rerank_spans[0].attributes is not None
    assert rerank_spans[0].attributes.get("kb.degraded") is True
    assert reranker.calls == 1  # one attempt: the stage degrades instead of retrying


@pytest.mark.integration
async def test_a_failing_embedder_is_a_503_upstream_error_in_the_standard_envelope(
    stack: Stack,
) -> None:
    embedder = FaultyEmbedder(FakeEmbedder(dimension=768), FaultPlan(default="connection"))
    app = stack.build(make_settings(), embedder=embedder)
    async with stack.client(app) as client:
        resp = await stack.ask(client)

    assert resp.status_code == 503
    error = resp.json()["error"]
    assert error["code"] == "upstream_error"
    assert set(error) >= {"code", "message", "request_id"}
    assert resp.headers["Retry-After"]
    assert embedder.calls == 2  # the configured attempts, then the failure
    assert await stack.message_count() == 0


# -- streams ---------------------------------------------------------------------------------


@pytest.mark.integration
async def test_validated_stream_retries_a_mid_stream_failure_and_emits_only_the_clean_answer(
    stack: Stack,
) -> None:
    llm = FaultyLLM(fake(), FaultPlan(script=["mid_stream", "ok"]))
    app = stack.build(make_settings(STREAM_MODE="validated"), llm=llm)
    async with stack.client(app) as client:
        resp = await stack.ask(client, stream=True)

    events = sse_events(resp)
    names = [n for n, _ in events]
    assert "error" not in names and names[-1] == "final"
    streamed = "".join(d["text"] for n, d in events if n == "token")
    final = events[-1][1]
    assert streamed == final["answer"]  # only text from the successful attempt, validated
    assert llm.calls == 2


@pytest.mark.integration
async def test_provisional_stream_failing_after_the_first_token_errors_and_stores_nothing(
    stack: Stack,
) -> None:
    # fail after enough chunks that answer text has already been streamed to the client
    llm = FaultyLLM(fake(), FaultPlan(script=["mid_stream", "ok"], mid_stream_after=12))
    app = stack.build(make_settings(STREAM_MODE="provisional"), llm=llm)
    async with stack.client(app) as client:
        resp = await stack.ask(client, stream=True)

    events = sse_events(resp)
    names = [n for n, _ in events]
    assert "token" in names  # provisional text had already been sent
    assert names[-1] == "error" and "final" not in names
    assert events[-1][1]["code"] == "upstream_error"
    assert llm.calls == 1  # no retry once a token was sent
    assert await stack.message_count() == 0  # no assistant message for the failed stream


@pytest.mark.integration
async def test_a_stream_failing_before_its_first_token_is_retried_even_in_provisional_mode(
    stack: Stack,
) -> None:
    llm = FaultyLLM(fake(), FaultPlan(script=["connection", "ok"]))
    app = stack.build(make_settings(STREAM_MODE="provisional"), llm=llm)
    async with stack.client(app) as client:
        resp = await stack.ask(client, stream=True)

    names = [n for n, _ in sse_events(resp)]
    assert names[-1] == "final" and llm.calls == 2


# -- backpressure ----------------------------------------------------------------------------


@pytest.mark.integration
async def test_overload_is_an_honest_503_with_retry_after_and_capacity_recovers(
    stack: Stack,
) -> None:
    llm = FaultyLLM(fake(), FaultPlan(script=["latency"], latency_seconds=0.6))
    # One user sends both requests; the per-user answer cap (D-165) is lifted so this test
    # exercises the model gate, not that cap.
    app = stack.build(
        make_settings(
            LLM_MAX_CONCURRENCY=1, LLM_QUEUE_MAX_DEPTH=0, MAX_INFLIGHT_ANSWERS_PER_USER=2
        ),
        llm=llm,
    )
    async with stack.client(app) as client:
        slow = asyncio.create_task(stack.ask(client))
        # Wait until the first answer holds the only model slot. A fixed sleep assumed retrieval
        # took under 0.25 s; on a cold local database it can take about 0.8 s. The injected 0.6 s
        # latency starts once the slot is held, so the checks below still run inside that window.
        deadline = asyncio.get_running_loop().time() + 10.0
        while not app.state.resilience.live_pending():
            assert asyncio.get_running_loop().time() < deadline, "the model slot was never taken"
            await asyncio.sleep(0.02)
        assert app.state.resilience.live_pending() is True
        assert await app.state.online_eval._busy() is True  # the judge must wait for it
        busy = await stack.ask(client)
        first = await slow
        after = await stack.ask(client)  # nothing is running now: capacity is back

    assert busy.status_code == 503
    assert busy.json()["error"]["code"] == "service_unavailable"
    assert busy.headers["Retry-After"]
    assert first.status_code == 200
    assert after.status_code == 200
    assert counter("kb_queue_rejected_total", purpose="answer", reason="full") == 1.0
    assert app.state.resilience.live_pending() is False


@pytest.mark.integration
async def test_a_request_that_waits_in_the_queue_is_served_when_a_slot_frees(
    stack: Stack,
) -> None:
    llm = FaultyLLM(fake(), FaultPlan(script=["latency"], latency_seconds=0.3))
    app = stack.build(
        make_settings(
            LLM_MAX_CONCURRENCY=1,
            LLM_QUEUE_MAX_DEPTH=2,
            LLM_QUEUE_MAX_WAIT_SECONDS=10,
            MAX_INFLIGHT_ANSWERS_PER_USER=2,  # one user, two requests: test the queue, not D-165
        ),
        llm=llm,
    )
    async with stack.client(app) as client:
        first = asyncio.create_task(stack.ask(client))
        await asyncio.sleep(0.15)
        second = await stack.ask(client)  # waits behind the first, then runs
        assert (await first).status_code == 200

    assert second.status_code == 200


# -- readiness -------------------------------------------------------------------------------


@pytest.mark.integration
async def test_readiness_is_503_while_warming_up_and_200_once_models_are_loaded(
    stack: Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app_module, "WARMUP_STARTUP_WAIT_SECONDS", 0.05)
    reranker = FaultyReranker(FakeReranker(), FaultPlan(script=["latency"], latency_seconds=0.5))
    app = stack.build(make_settings(), reranker=reranker)
    async with app.router.lifespan_context(app):
        async with stack.client(app) as client:
            warming = await client.get("/health/ready")
            assert warming.status_code == 503
            body = warming.json()
            assert body["status"] == "warming_up"
            assert body["checks"]["warming_up"] == "warming_up"
            assert (await client.get("/health")).status_code == 200  # liveness is unaffected

            for _ in range(100):
                if app.state.warmup.ready:
                    break
                await asyncio.sleep(0.05)
            ready = await client.get("/health/ready")

    assert ready.status_code == 200 and ready.json()["status"] == "ok"
    timings = app.state.warmup.timings
    assert set(timings) >= {"input_guard", "embedder", "reranker"}
    assert timings["reranker"]["cold_ms"] > timings["reranker"]["warm_ms"]  # cold vs warm logged


@pytest.mark.integration
async def test_a_failed_warm_up_stays_not_ready(stack: Stack) -> None:
    embedder = FaultyEmbedder(FakeEmbedder(dimension=768), FaultPlan(default="connection"))
    app = stack.build(make_settings(), embedder=embedder)
    async with app.router.lifespan_context(app):
        async with stack.client(app) as client:
            await asyncio.sleep(0.1)
            first = await client.get("/health/ready")
            await asyncio.sleep(0.3)
            later = await client.get("/health/ready")

    for resp in (first, later):
        assert resp.status_code == 503
        assert resp.json()["status"] == "fail"
        assert resp.json()["checks"]["warming_up"] == "fail"
    assert app.state.warmup.failed_component == "embedder"
    assert app.state.warmup.error == "LLMUnavailableError"


@pytest.mark.integration
async def test_a_warm_up_that_takes_too_long_stays_not_ready(stack: Stack) -> None:
    reranker = FaultyReranker(FakeReranker(), FaultPlan(default="hang"))
    app = stack.build(make_settings(WARMUP_TIMEOUT_SECONDS=0.3), reranker=reranker)
    async with app.router.lifespan_context(app):
        async with stack.client(app) as client:
            await asyncio.sleep(0.6)
            resp = await client.get("/health/ready")

    assert resp.status_code == 503 and resp.json()["checks"]["warming_up"] == "fail"
    assert app.state.warmup.failed_component == "reranker"


@pytest.mark.integration
async def test_informational_components_report_degraded_without_failing_readiness(
    stack: Stack,
) -> None:
    class _DownLLM(FakeLLM):
        async def health_check(self) -> bool:
            return False

    app = stack.build(
        make_settings(LLM_FALLBACK_PROVIDER="fake", LLM_FALLBACK_MODEL="fallback-model"),
        llm=_DownLLM(model_name="primary-model"),
        fallback_llm=_DownLLM(model_name="fallback-model"),
        # the two warm-up calls (cold, warm) succeed; every later call fails
        reranker=FaultyReranker(
            FakeReranker(), FaultPlan(script=["ok", "ok"], default="connection")
        ),
        resilience=Resilience(ResilienceConfig(attempts=1, breaker_threshold=1)),
    )
    async with app.router.lifespan_context(app):
        # one failed rerank opens its breaker (threshold 1)
        async with stack.client(app) as client:
            await stack.ask(client)
            resp = await client.get("/health/ready")

    assert resp.status_code == 200 and resp.json()["status"] == "ok"
    components = resp.json()["components"]
    assert components["llm"] == "degraded"
    assert components["llm_fallback"] == "degraded"
    assert components["reranker"] == "degraded"
    assert "fallback-model" not in resp.text and "primary-model" not in resp.text


@pytest.mark.integration
async def test_a_shutting_down_app_is_not_ready_and_refuses_new_work(stack: Stack) -> None:
    app = stack.build(make_settings())
    async with app.router.lifespan_context(app):
        async with stack.client(app) as client:
            assert (await client.get("/health/ready")).status_code == 200
            app.state.shutting_down = True
            ready = await client.get("/health/ready")
            refused = await stack.ask(client)
            live = await client.get("/health")

    assert ready.status_code == 503 and ready.json()["status"] == "shutting_down"
    assert refused.status_code == 503
    assert refused.json()["error"]["code"] == "service_unavailable"
    assert refused.headers["Retry-After"]
    assert live.status_code == 200
