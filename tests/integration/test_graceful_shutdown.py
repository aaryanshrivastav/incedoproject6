"""Phase 7.2 graceful shutdown with a real uvicorn server and a real SSE stream (D-150).

``GracefulServer.request_shutdown`` does what SIGTERM's ``handle_exit`` does, minus uvicorn's
re-raise of the signal (which would kill the test process); the manual SIGTERM run is in the
phase report. A stream that can finish
within ``SHUTDOWN_GRACE_SECONDS`` completes and is stored; one that cannot is cancelled cleanly:
no assistant message, slots released, and the process still exits inside the grace period.
"""

import asyncio
import tempfile
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
import pytest_asyncio
import redis.asyncio as aioredis
import uvicorn
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.api.app import create_app
from kb.api.auth import issue_hs256_token
from kb.api.routers import query as query_router
from kb.db.models import MessageModel, OnlineEvalScoreModel
from kb.domain.models import DocumentScope
from kb.ingestion.pipeline import IngestionPipeline, IngestRequest
from kb.llm.fakes import FakeEmbedder, FakeLLM, FakeReranker
from kb.llm.faults import FaultPlan, FaultyLLM
from kb.observability import metrics as obs_metrics
from kb.observability import tracing as obs_tracing
from kb.serve import GracefulServer
from tests.integration.helpers import create_test_hub
from tests.integration.test_resilience_api import FACT, QUESTION, make_settings

GRACE = 2


class Running:
    """A uvicorn server running in this event loop on a free port."""

    def __init__(self, server: GracefulServer, task: "asyncio.Task[None]") -> None:
        self.server = server
        self.task = task

    @property
    def base_url(self) -> str:
        port = self.server.servers[0].sockets[0].getsockname()[1]
        return f"http://127.0.0.1:{port}"


async def start_server(app: Any, grace: int) -> Running:
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=0,
        log_level="warning",
        loop="asyncio",
        lifespan="on",
        timeout_graceful_shutdown=grace,
    )
    server = GracefulServer(config)
    task = asyncio.create_task(server.serve())
    for _ in range(200):
        if server.started:
            break
        await asyncio.sleep(0.05)
    assert server.started, "the server did not start"
    return Running(server, task)


@pytest_asyncio.fixture
async def env(db_session: AsyncSession) -> AsyncIterator[dict[str, Any]]:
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
        yield {
            "sf": sf,
            "redis": redis_client,
            "hub": hub.id,
            "headers": {"Authorization": f"Bearer {token}"},
            "session": db_session,
        }
    finally:
        await redis_client.aclose()
        obs_metrics.install(None)
        obs_tracing.install(None)


async def assistant_messages(session: AsyncSession) -> int:
    session.expire_all()
    stmt = select(func.count(MessageModel.id)).where(MessageModel.role == "assistant")
    return int((await session.execute(stmt)).scalar_one())


async def open_stream(base_url: str, hub: UUID, headers: dict[str, str]) -> list[str]:
    """Open the SSE query and return the event names received before the connection ended."""
    names: list[str] = []
    async with httpx.AsyncClient(timeout=30) as client:
        async with client.stream(
            "POST",
            f"{base_url}/v1/hubs/{hub}/query",
            json={**QUESTION, "stream": True},
            headers=headers,
        ) as resp:
            assert resp.status_code == 200
            async for line in resp.aiter_lines():
                if line.startswith("event: "):
                    names.append(line[len("event: ") :])
    return names


@pytest.mark.integration
async def test_an_in_flight_stream_finishes_stores_its_answer_and_the_server_exits_cleanly(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    flushed: list[bool] = []
    real_flush = obs_tracing.Telemetry.force_flush

    def spy(self: obs_tracing.Telemetry, *a: Any, **k: Any) -> Any:
        flushed.append(True)
        return real_flush(self, *a, **k)

    monkeypatch.setattr(obs_tracing.Telemetry, "force_flush", spy)
    llm = FaultyLLM(
        FakeLLM(model_name="primary-model"), FaultPlan(script=["latency"], latency_seconds=0.8)
    )
    app = create_app(
        make_settings(SHUTDOWN_GRACE_SECONDS=GRACE, ONLINE_EVAL_SAMPLE_RATE=1.0),
        session_factory=env["sf"],
        redis_client=env["redis"],
        embedder=FakeEmbedder(dimension=768),
        reranker=FakeReranker(),
        llm=llm,
        online_eval_judge=FakeLLM(model_name="judge-model"),
    )
    running = await start_server(app, GRACE)
    stream = asyncio.create_task(open_stream(running.base_url, env["hub"], env["headers"]))
    # Wait until the stream holds its slot, i.e. it is open and the model is still thinking. A
    # fixed sleep raced the request on a loaded machine: shutdown began first and the request was
    # refused 503 (seen once in a full-suite run).
    for _ in range(100):
        if await env["redis"].get("answer_slots:global") == "1":
            break
        await asyncio.sleep(0.1)
    assert await env["redis"].get("answer_slots:global") == "1"

    started = time.monotonic()
    running.server.request_shutdown()
    assert app.state.shutting_down is True  # not ready from the moment the signal arrives
    names = await stream
    await asyncio.wait_for(running.task, timeout=GRACE + 5)
    elapsed = time.monotonic() - started

    assert names[-1] == "final" and "error" not in names  # the stream completed
    assert await assistant_messages(env["session"]) == 1  # and its answer was stored
    assert elapsed < GRACE + 3  # the process exits within the grace period
    assert flushed, "the trace exporter was not flushed"
    # The sampled answer's online evaluation job was queued when the answer was stored, and the
    # shutdown drained it instead of dropping it: its score row exists.
    env["session"].expire_all()
    scores = (
        await env["session"].execute(select(func.count(OnlineEvalScoreModel.id)))
    ).scalar_one()
    assert scores == 1


@pytest.mark.integration
async def test_a_stream_that_cannot_finish_in_the_grace_period_is_cancelled_without_a_trace(
    env: dict[str, Any],
) -> None:
    llm = FaultyLLM(FakeLLM(model_name="primary-model"), FaultPlan(default="hang"))
    app = create_app(
        make_settings(SHUTDOWN_GRACE_SECONDS=1),
        session_factory=env["sf"],
        redis_client=env["redis"],
        embedder=FakeEmbedder(dimension=768),
        reranker=FakeReranker(),
        llm=llm,
    )
    running = await start_server(app, 1)
    stream = asyncio.create_task(open_stream(running.base_url, env["hub"], env["headers"]))
    # Wait until the stream holds its slots before shutting down (a fixed sleep raced the
    # request on a slow runner, the same fault fixed in the test above).
    for _ in range(100):
        if await env["redis"].get("answer_slots:global") == "1":
            break
        await asyncio.sleep(0.1)
    assert await env["redis"].get("answer_slots:global") == "1"  # the stream holds its slots

    started = time.monotonic()
    running.server.request_shutdown()
    await asyncio.wait_for(running.task, timeout=10)
    elapsed = time.monotonic() - started
    await asyncio.gather(stream, return_exceptions=True)  # the client sees a cut connection

    assert elapsed < 6  # grace (1 s) plus cleanup, not the model's hour
    assert await assistant_messages(env["session"]) == 0  # nothing stored for the cancelled one
    assert int(await env["redis"].get("answer_slots:global") or 0) == 0
    assert int(await env["redis"].get("stream_slots:reader-1") or 0) == 0


@pytest.mark.integration
@pytest.mark.parametrize(
    ("fault", "mode"),
    [("hang", "validated"), ("slow_stream", "provisional"), ("slow_stream", "validated")],
)
async def test_a_cancelled_stream_returns_its_slots_when_the_app_owns_the_redis_pool(
    env: dict[str, Any], fault: str, mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Phase 7 audit F4: ``kb serve`` builds the Redis pool itself and closes it in the lifespan.

    The cancelled stream's release must finish before that pool closes; otherwise both slots stay
    taken until their TTL (about 5 minutes) and, with ``MAX_INFLIGHT_ANSWERS`` leaked, every
    answer after a restart is refused 503.
    """
    # With real guards, tracing and a loaded machine the cancelled stream's cleanup takes a while;
    # uvicorn does not wait for cancelled tasks before it runs the lifespan shutdown.
    real_release = query_router._release_slot

    async def slow_release(redis_client: Any, key: str) -> None:
        await asyncio.sleep(0.5)
        await real_release(redis_client, key)

    monkeypatch.setattr(query_router, "_release_slot", slow_release)
    llm = FaultyLLM(
        FakeLLM(model_name="primary-model"),
        FaultPlan(default=fault, latency_seconds=5.0),  # type: ignore[arg-type]
    )
    app = create_app(
        make_settings(SHUTDOWN_GRACE_SECONDS=1, STREAM_MODE=mode),
        session_factory=env["sf"],
        # no redis_client: the app owns its pool and closes it at shutdown, as in `kb serve`
        embedder=FakeEmbedder(dimension=768),
        reranker=FakeReranker(),
        llm=llm,
    )
    running = await start_server(app, 1)
    stream = asyncio.create_task(open_stream(running.base_url, env["hub"], env["headers"]))
    for _ in range(240):  # the guard models may still be loading; wait until the slot is held
        if await env["redis"].get("answer_slots:global") == "1":
            break
        await asyncio.sleep(0.5)
    assert await env["redis"].get("answer_slots:global") == "1"
    await asyncio.sleep(0)

    running.server.request_shutdown()
    await asyncio.wait_for(running.task, timeout=10)
    await asyncio.gather(stream, return_exceptions=True)

    assert await assistant_messages(env["session"]) == 0
    assert int(await env["redis"].get("answer_slots:global") or 0) == 0
    assert int(await env["redis"].get("stream_slots:reader-1") or 0) == 0
