"""Limits that protect the model from one visitor or a burst (audit R1, local part).

* guest sign-in has its own, stricter per-IP bucket;
* guest queries share one per-IP bucket, so a fresh guest session cannot reset it;
* only a few answers are generated at once; the rest get a clean 503 "busy" and the slot is
  released after an answer, a timeout or a failure.
"""

import asyncio
import gc
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

import httpx
import pytest
import redis.asyncio as aioredis
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.api.auth import issue_hs256_token
from kb.llm.fakes import FakeEmbedder
from tests.integration.helpers import create_test_hub
from tests.integration.test_api_query_sse_conv_feedback import (
    _build_test_app,
    _make_settings,
    _ScriptedApiLLM,
    _seed_docs,
)

pytestmark = pytest.mark.integration


@asynccontextmanager
async def _app(
    db_session: AsyncSession, **overrides: Any
) -> AsyncIterator[tuple[Any, _ScriptedApiLLM, Any, Any, Any]]:
    """The test app with its seeded hub, a token factory and a clean Redis."""
    org_id = uuid4()
    hub = await create_test_hub(db_session, org_id, "abuse-hub")
    await db_session.commit()
    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    embedder = FakeEmbedder(dimension=768)
    await _seed_docs(sf, embedder, org_id, "abuse-hub", "unused-hub")
    settings = _make_settings(**overrides)
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    llm = _ScriptedApiLLM()
    app, _ = _build_test_app(settings, sf, redis_client, embedder, llm)

    def token(user_id: str) -> dict[str, str]:
        tok = issue_hs256_token(
            settings=settings, user_id=user_id, org_id=org_id, hubs=[hub.id], roles=["reader"]
        )
        return {"Authorization": f"Bearer {tok}"}

    try:
        yield app, llm, hub, token, redis_client
    finally:
        await redis_client.aclose()


@asynccontextmanager
async def _client(
    db_session: AsyncSession, **overrides: Any
) -> AsyncIterator[tuple[httpx.AsyncClient, _ScriptedApiLLM, Any, Any, Any]]:
    async with _app(db_session, **overrides) as (app, llm, hub, token, redis_client):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            yield client, llm, hub, token, redis_client


async def test_guest_sign_in_has_its_own_per_ip_limit(db_session: AsyncSession) -> None:
    async with _client(db_session, RATE_LIMIT_GUEST_SIGNIN=3, GUEST_AUTH_ENABLED=True) as (
        client,
        *_,
    ):
        statuses = [(await client.post("/v1/auth/guest")).status_code for _ in range(4)]
        assert statuses == [200, 200, 200, 429]
        blocked = await client.post("/v1/auth/guest")
        assert blocked.headers["Retry-After"]
        assert blocked.json()["error"]["code"] == "rate_limited"


async def test_guest_queries_share_one_ip_bucket_across_sessions_but_users_do_not(
    db_session: AsyncSession,
) -> None:
    async with _client(db_session, RATE_LIMIT_GUEST_QUERY=2) as (client, _llm, hub, token, _r):
        url = f"/v1/hubs/{hub.id}/query"
        body = {"question": "parental leave policy"}

        # Two different guest sessions from the same IP draw on the same bucket of 2.
        assert (await client.post(url, json=body, headers=token("guest:a"))).status_code == 200
        assert (await client.post(url, json=body, headers=token("guest:b"))).status_code == 200
        third = await client.post(url, json=body, headers=token("guest:c"))
        assert third.status_code == 429
        assert third.json()["error"]["code"] == "rate_limited"

        # A signed-in user is not counted in the guest bucket.
        for _ in range(3):
            resp = await client.post(url, json=body, headers=token("google:someone"))
            assert resp.status_code == 200


async def test_only_max_inflight_answers_run_and_extra_requests_get_503_busy(
    db_session: AsyncSession,
) -> None:
    async with _client(db_session, MAX_INFLIGHT_ANSWERS=1, QUERY_TIMEOUT_SECONDS=30) as (
        client,
        llm,
        hub,
        token,
        redis_client,
    ):
        url = f"/v1/hubs/{hub.id}/query"
        body = {"question": "parental leave policy"}
        llm.generate_delay = 1.5

        running = asyncio.create_task(client.post(url, json=body, headers=token("u1")))
        await asyncio.sleep(0.4)
        busy_json = await client.post(url, json=body, headers=token("u2"))
        busy_sse = await client.post(url, json={**body, "stream": True}, headers=token("u3"))
        calls_during = llm.generate_calls
        first = await running

        assert first.status_code == 200
        for resp in (busy_json, busy_sse):
            assert resp.status_code == 503
            assert resp.json()["error"]["code"] == "service_unavailable"
            assert resp.headers["Retry-After"] == "5"
        assert calls_during == 1, "a rejected request must not reach the model"

        # The slot is free again, and the rejected SSE request also gave back its stream slot.
        llm.generate_delay = 0.0
        assert (await client.post(url, json=body, headers=token("u3"))).status_code == 200
        assert not await redis_client.get("answer_slots:global")
        assert not await redis_client.get("stream_slots:u3")


async def test_the_answer_slot_is_released_after_a_timeout_and_after_a_failure(
    db_session: AsyncSession,
) -> None:
    async with _client(db_session, MAX_INFLIGHT_ANSWERS=1, QUERY_TIMEOUT_SECONDS=1) as (
        client,
        llm,
        hub,
        token,
        redis_client,
    ):
        url = f"/v1/hubs/{hub.id}/query"
        body = {"question": "parental leave policy"}

        llm.generate_delay = 1.6
        assert (await client.post(url, json=body, headers=token("u1"))).status_code == 504
        llm.generate_delay = 0.0
        llm.generate_error = RuntimeError("down")
        assert (await client.post(url, json=body, headers=token("u1"))).status_code == 500
        llm.generate_error = None
        sse = await client.post(url, json={**body, "stream": True}, headers=token("u1"))
        assert sse.status_code == 200

        assert (await client.post(url, json=body, headers=token("u1"))).status_code == 200
        assert not await redis_client.get("answer_slots:global")


async def _disconnect_after_first_event(app: Any, path: str, headers: dict[str, str]) -> None:
    """Drive one SSE request over raw ASGI; the client leaves after the first event arrives.

    As with uvicorn, ``send`` returns at once and every ``receive`` after the request body is a
    disconnect once the first body chunk has been written. The server then cancels the
    response while the body generator is paused at a ``yield``.
    """
    body = json.dumps({"question": "parental leave policy", "stream": True}).encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(b"host", b"test"), (b"content-type", b"application/json")]
        + [(k.lower().encode(), v.encode()) for k, v in headers.items()],
        "client": ("127.0.0.1", 50000),
        "server": ("test", 80),
    }
    request_sent = False
    first_event = asyncio.Event()

    async def receive() -> dict[str, Any]:
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        await first_event.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        if message["type"] == "http.response.body" and message.get("body"):
            first_event.set()

    await asyncio.wait_for(app(scope, receive, send), timeout=10)


async def test_a_client_that_disconnects_mid_stream_releases_both_slots_at_once(
    db_session: AsyncSession,
) -> None:
    """Audit F9 (phase 5): a mid-stream disconnect left the answer and stream slots held.

    The slots were released only in the body generator's ``finally``. Starlette cancels the
    response task, not the generator, so a generator paused at ``yield`` ran its ``finally`` only
    when garbage collected: the slots stayed taken until then or until their Redis TTL. The
    check runs with the garbage collector off so a lucky collection cannot hide the leak.
    """
    async with _app(db_session, MAX_INFLIGHT_ANSWERS=2, QUERY_TIMEOUT_SECONDS=30) as (
        app,
        _llm,
        hub,
        token,
        redis_client,
    ):
        gc.disable()
        try:
            for _ in range(2):
                await _disconnect_after_first_event(
                    app, f"/v1/hubs/{hub.id}/query", token("leaver")
                )
            answer_slots = await redis_client.get("answer_slots:global")
            stream_slots = await redis_client.get("stream_slots:leaver")
        finally:
            gc.enable()

        assert not answer_slots
        assert not stream_slots


async def test_one_user_cannot_hold_every_answer_slot_and_others_are_still_served(
    db_session: AsyncSession,
) -> None:
    """Phase 7 audit F5: one account used to occupy both global slots and starve everyone."""
    async with _client(db_session, MAX_INFLIGHT_ANSWERS=2, QUERY_TIMEOUT_SECONDS=30) as (
        client,
        llm,
        hub,
        token,
        redis_client,
    ):
        url = f"/v1/hubs/{hub.id}/query"
        body = {"question": "parental leave policy"}
        llm.generate_delay = 1.5

        running = asyncio.create_task(client.post(url, json=body, headers=token("attacker")))
        await asyncio.sleep(0.4)
        extra = [
            await client.post(url, json=body, headers=token("attacker")),
            await client.post(url, json={**body, "stream": True}, headers=token("attacker")),
        ]
        victim = asyncio.create_task(client.post(url, json=body, headers=token("victim")))
        calls_during = llm.generate_calls
        first, served = await running, await victim

        for resp in extra:
            assert resp.status_code == 429
            assert resp.json()["error"]["code"] == "rate_limited"
            assert resp.headers["Retry-After"] == "5"
        assert served.status_code == 200, "the other user must still get a global slot"
        assert first.status_code == 200
        assert calls_during <= 2, "a request over the per-user cap must not reach the model"

        # Everything is given back, and the attacker can ask again.
        llm.generate_delay = 0.0
        assert (await client.post(url, json=body, headers=token("attacker"))).status_code == 200
        assert not await redis_client.get("answer_slots:global")
        assert not await redis_client.get("answer_slots:user:attacker")
        assert not await redis_client.get("stream_slots:attacker")


async def test_the_per_user_answer_cap_is_configurable(db_session: AsyncSession) -> None:
    async with _client(
        db_session,
        MAX_INFLIGHT_ANSWERS=2,
        MAX_INFLIGHT_ANSWERS_PER_USER=2,
        QUERY_TIMEOUT_SECONDS=30,
    ) as (client, llm, hub, token, _redis):
        url = f"/v1/hubs/{hub.id}/query"
        body = {"question": "parental leave policy"}
        llm.generate_delay = 1.0
        both = await asyncio.gather(
            client.post(url, json=body, headers=token("u1")),
            client.post(url, json=body, headers=token("u1")),
        )
        assert [r.status_code for r in both] == [200, 200]


async def test_a_full_global_pool_gives_back_the_users_own_slot(
    db_session: AsyncSession,
) -> None:
    async with _client(db_session, MAX_INFLIGHT_ANSWERS=1, QUERY_TIMEOUT_SECONDS=30) as (
        client,
        llm,
        hub,
        token,
        redis_client,
    ):
        url = f"/v1/hubs/{hub.id}/query"
        body = {"question": "parental leave policy"}
        llm.generate_delay = 1.0
        running = asyncio.create_task(client.post(url, json=body, headers=token("u1")))
        await asyncio.sleep(0.4)
        busy = await client.post(url, json=body, headers=token("u2"))
        assert busy.status_code == 503  # the pool is full: not the user's fault, so not 429
        assert not await redis_client.get("answer_slots:user:u2")
        await running

        llm.generate_delay = 0.0
        assert (await client.post(url, json=body, headers=token("u2"))).status_code == 200
