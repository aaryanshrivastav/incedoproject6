"""The answer cache through the real API: it speeds repeats up and never serves stale or
unauthorized content (D-152, D-153).

App, Postgres and Redis are real; models are fakes. ``FakeLLM(mode="cite_first")`` quotes the
first retrieved chunk, so an answer shows which document text it was built from.
"""

import json
import tempfile
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from kb.api.auth import issue_hs256_token
from kb.db.models import MessageModel
from kb.db.repositories import DocumentRepository
from kb.domain.models import DocumentScope
from kb.ingestion.pipeline import IngestionPipeline, IngestRequest
from kb.llm.fakes import FakeEmbedder, FakeLLM, FakeReranker
from kb.llm.faults import FaultPlan, FaultyLLM, FaultyReranker
from tests.integration import test_resilience_api as base
from tests.integration.helpers import create_test_hub
from tests.integration.test_resilience_api import (
    QUESTION,
    Stack,
    counter,
    make_settings,
    sse_events,
)

stack = base.stack  # the fixture: Postgres, Redis, one ingested handbook and a reader token

pytestmark = pytest.mark.integration

NEW_FACT = "Employees accrue thirty vacation days per year after the policy change."


def cached_settings(**kw: Any) -> Any:
    return make_settings(ANSWER_CACHE_ENABLED=True, **kw)


def counting_llm(**plan: Any) -> FaultyLLM:
    return FaultyLLM(FakeLLM(mode="cite_first"), FaultPlan(**plan))


async def ingest(
    s: Stack,
    text: str,
    *,
    org: UUID | None = None,
    hub_name: str = "handbook",
    acl_tags: tuple[str, ...] = (),
    name: str = "handbook.html",
    source_uri: str | None = None,
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        path.write_bytes(f"<html><body><h1>Handbook</h1><p>{text}</p></body></html>".encode())
        await IngestionPipeline(
            embedder=FakeEmbedder(dimension=768), session_factory=s.sf
        ).ingest_file(
            path,
            IngestRequest(
                org_id=org or s.org,
                hub_name=hub_name,
                scope=DocumentScope.HUB,
                acl_tags=list(acl_tags),
                source_uri_override=source_uri,
            ),
        )


def token(
    org: UUID, hubs: list[UUID], *, tags: tuple[str, ...] = (), user: str = "reader-1"
) -> dict[str, str]:
    t = issue_hs256_token(
        settings=make_settings(),
        user_id=user,
        org_id=org,
        hubs=hubs,
        tags=list(tags),
        roles=["reader"],
    )
    return {"Authorization": f"Bearer {t}"}


async def ask(
    client: httpx.AsyncClient, hub: UUID, headers: dict[str, str], **extra: Any
) -> httpx.Response:
    return await client.post(f"/v1/hubs/{hub}/query", json={**QUESTION, **extra}, headers=headers)


async def messages(s: Stack) -> list[MessageModel]:
    s.session.expire_all()
    rows = await s.session.execute(select(MessageModel).order_by(MessageModel.created_at))
    return list(rows.scalars().all())


def answer_keys(redis_keys: list[str]) -> list[str]:
    return [k for k in redis_keys if k.startswith("ans:")]


# -- hits ------------------------------------------------------------------------------------


async def test_a_repeated_question_is_served_from_the_cache_without_the_model(stack: Stack) -> None:
    llm = counting_llm()
    app = stack.build(cached_settings(), llm=llm)
    async with stack.client(app) as client:
        first = await ask(client, stack.hub, stack.headers)
        calls_after_first = llm.calls
        second = await ask(client, stack.hub, stack.headers)

    assert first.status_code == second.status_code == 200
    assert calls_after_first >= 1 and llm.calls == calls_after_first  # the hit made no model call
    a, b = first.json(), second.json()
    for field in ("answer", "citations", "refusal", "refusal_reason", "prompt_version"):
        assert a[field] == b[field]
    assert set(a) == set(b)  # same response shape
    assert counter("kb_cache_requests_total", cache="answer", result="hit") == 1.0
    assert counter("kb_cache_requests_total", cache="answer", result="miss") == 1.0


async def test_a_hit_persists_both_messages_and_marks_the_cache_hit(stack: Stack) -> None:
    app = stack.build(cached_settings(), llm=counting_llm())
    async with stack.client(app) as client:
        first = await ask(client, stack.hub, stack.headers)
        second = await ask(client, stack.hub, stack.headers)

    rows = await messages(stack)
    assert [m.role for m in rows] == ["user", "assistant", "user", "assistant"]
    miss_meta, hit_meta = rows[1].meta, rows[3].meta
    assert "cache_hit" not in miss_meta and hit_meta["cache_hit"] is True
    assert rows[3].content == first.json()["answer"] == second.json()["answer"]
    assert rows[3].citations == rows[1].citations
    assert hit_meta["context_chunk_ids"] == miss_meta["context_chunk_ids"]
    # the conversation of the hit can be reopened like any other
    async with stack.client(app) as client:
        conv = second.json()["conversation_id"]
        reopened = await client.get(f"/v1/conversations/{conv}", headers=stack.headers)
    assert reopened.status_code == 200


async def test_a_hit_over_sse_has_the_same_events_as_a_miss(stack: Stack) -> None:
    llm = counting_llm()
    app = stack.build(cached_settings(), llm=llm)
    async with stack.client(app) as client:
        miss = await ask(client, stack.hub, stack.headers, stream=True)
        calls = llm.calls
        hit = await ask(client, stack.hub, stack.headers, stream=True)

    assert llm.calls == calls
    miss_events, hit_events = sse_events(miss), sse_events(hit)
    kinds = lambda evs: [n for n, _ in evs if n in ("meta", "token", "final")]  # noqa: E731
    assert kinds(miss_events)[0] == kinds(hit_events)[0] == "meta"
    assert kinds(miss_events)[-1] == kinds(hit_events)[-1] == "final"
    assert "token" in kinds(hit_events)
    miss_final = next(d for n, d in miss_events if n == "final")
    hit_final = next(d for n, d in hit_events if n == "final")
    assert hit_final["answer"] == miss_final["answer"]
    assert hit_final["citations"] == miss_final["citations"]
    meta = next(d for n, d in hit_events if n == "meta")
    assert meta["context_chunk_ids"], "a hit still reports the context chunk ids"


async def test_the_cache_is_off_unless_enabled(stack: Stack) -> None:
    llm = counting_llm()
    app = stack.build(make_settings(), llm=llm)  # ANSWER_CACHE_ENABLED defaults to false
    async with stack.client(app) as client:
        await ask(client, stack.hub, stack.headers)
        calls = llm.calls
        await ask(client, stack.hub, stack.headers)

    assert llm.calls == 2 * calls
    assert answer_keys([k async for k in stack.redis.scan_iter("*")]) == []


# -- separation: tags, hubs, orgs ------------------------------------------------------------


async def test_users_with_a_different_tag_set_never_share_an_entry(stack: Stack) -> None:
    await ingest(
        stack, "Executive bonus pool is four million dollars.", acl_tags=("exec",), name="exec.html"
    )
    llm = counting_llm()
    app = stack.build(cached_settings(), llm=llm)
    exec_headers = token(stack.org, [stack.hub], tags=("exec",), user="exec-1")
    plain_headers = token(stack.org, [stack.hub], user="plain-1")
    q = {"question": "What is the executive bonus pool?"}
    async with stack.client(app) as client:
        allowed = await client.post(f"/v1/hubs/{stack.hub}/query", json=q, headers=exec_headers)
        again = await client.post(f"/v1/hubs/{stack.hub}/query", json=q, headers=exec_headers)
        denied = await client.post(f"/v1/hubs/{stack.hub}/query", json=q, headers=plain_headers)

    assert allowed.json()["refusal"] is False and "four million" in allowed.json()["answer"]
    assert again.json()["answer"] == allowed.json()["answer"]
    assert denied.status_code == 200
    # The untagged user may still be answered from the public handbook, but never from the
    # restricted document, and never with the exec user's cached answer.
    assert "four million" not in denied.text
    assert denied.json()["answer"] != allowed.json()["answer"]
    assert {c["chunk_id"] for c in denied.json()["citations"]}.isdisjoint(
        {c["chunk_id"] for c in allowed.json()["citations"]}
    )


async def test_a_different_hub_never_shares_an_entry(
    stack: Stack, db_session: AsyncSession
) -> None:
    other_hub = (await create_test_hub(db_session, stack.org, "empty-hub")).id
    await db_session.commit()
    llm = counting_llm()
    app = stack.build(cached_settings(), llm=llm)
    headers = token(stack.org, [stack.hub, other_hub])
    async with stack.client(app) as client:
        here = await ask(client, stack.hub, headers)
        there = await ask(client, other_hub, headers)

    assert here.json()["refusal"] is False
    assert there.json()["refusal"] is True and not there.json()["citations"]


async def test_a_different_org_never_shares_an_entry(
    stack: Stack, db_session: AsyncSession
) -> None:
    from uuid import uuid4

    org2 = uuid4()
    hub2 = (await create_test_hub(db_session, org2, "handbook")).id
    await db_session.commit()
    await ingest(stack, "Org two grants forty vacation days to everybody.", org=org2)
    llm = counting_llm()
    app = stack.build(cached_settings(), llm=llm)
    async with stack.client(app) as client:
        one = await ask(client, stack.hub, stack.headers)
        two = await ask(client, hub2, token(org2, [hub2], user="reader-2"))

    assert "twenty" in one.json()["answer"] and "forty" not in one.json()["answer"]
    assert "forty" in two.json()["answer"] and "twenty" not in two.json()["answer"]
    assert counter("kb_cache_requests_total", cache="answer", result="hit") == 0.0


# -- invalidation ---------------------------------------------------------------------------


async def test_a_new_document_version_gives_a_miss_and_the_new_content(stack: Stack) -> None:
    llm = counting_llm()
    app = stack.build(cached_settings(), llm=llm)
    async with stack.client(app) as client:
        before = await ask(client, stack.hub, stack.headers)
        async with stack.sf() as s:
            (current,) = [
                d for d in await DocumentRepository(s).list(stack.org) if d.status == "active"
            ]
        await ingest(stack, NEW_FACT, source_uri=current.source_uri)  # same source: version 2
        after = await ask(client, stack.hub, stack.headers)

    assert "twenty" in before.json()["answer"]
    assert "thirty" in after.json()["answer"] and "twenty" not in after.json()["answer"]
    assert counter("kb_cache_requests_total", cache="answer", result="hit") == 0.0


async def _restricted_stack(stack: Stack) -> tuple[Any, dict[str, str]]:
    await ingest(
        stack, "Executive bonus pool is four million dollars.", acl_tags=("exec",), name="exec.html"
    )
    headers = token(stack.org, [stack.hub], tags=("exec",), user="exec-1")
    return stack.build(cached_settings(), llm=counting_llm()), headers


async def _doc_id(stack: Stack, source_fragment: str) -> UUID:
    async with stack.sf() as s:
        docs = await DocumentRepository(s).list(stack.org)
    return next(d.id for d in docs if source_fragment in d.source_uri and d.status == "active")


async def test_removing_an_acl_tag_stops_the_cached_answer_being_served(stack: Stack) -> None:
    app, headers = await _restricted_stack(stack)
    q = {"question": "What is the executive bonus pool?"}
    async with stack.client(app) as client:
        served = await client.post(f"/v1/hubs/{stack.hub}/query", json=q, headers=headers)
        cached = await client.post(f"/v1/hubs/{stack.hub}/query", json=q, headers=headers)
        assert (
            served.json()["refusal"] is False and cached.json()["answer"] == served.json()["answer"]
        )

        doc = await _doc_id(stack, "exec.html")
        async with stack.sf() as s:
            await DocumentRepository(s).update_metadata(doc, acl_tags=["board-only"])
            await s.commit()
        after = await client.post(f"/v1/hubs/{stack.hub}/query", json=q, headers=headers)

    assert "four million" not in after.text
    assert after.json()["answer"] != served.json()["answer"]
    assert {c["chunk_id"] for c in after.json()["citations"]}.isdisjoint(
        {c["chunk_id"] for c in served.json()["citations"]}
    )


async def test_a_scope_change_makes_the_next_request_recompute(stack: Stack) -> None:
    llm = counting_llm()
    app = stack.build(cached_settings(), llm=llm)
    async with stack.client(app) as client:
        await ask(client, stack.hub, stack.headers)
        await ask(client, stack.hub, stack.headers)
        calls = llm.calls
        doc = await _doc_id(stack, "handbook.html")
        async with stack.sf() as s:
            await DocumentRepository(s).update_metadata(doc, scope="global")
            await s.commit()
        await ask(client, stack.hub, stack.headers)

    assert llm.calls > calls  # not served from the cache


async def test_deleting_a_document_stops_the_cached_answer_being_served(stack: Stack) -> None:
    app = stack.build(cached_settings(), llm=counting_llm())
    async with stack.client(app) as client:
        first = await ask(client, stack.hub, stack.headers)
        assert first.json()["refusal"] is False
        async with stack.sf() as s:
            await DocumentRepository(s).soft_delete(await _doc_id(stack, "handbook.html"))
            await s.commit()
        after = await ask(client, stack.hub, stack.headers)

    assert after.json()["refusal"] is True and not after.json()["citations"]


async def test_a_rolled_back_change_does_not_invalidate_the_cache(stack: Stack) -> None:
    llm = counting_llm()
    app = stack.build(cached_settings(), llm=llm)
    async with stack.client(app) as client:
        await ask(client, stack.hub, stack.headers)
        calls = llm.calls
        async with stack.sf() as s:
            await DocumentRepository(s).update_metadata(
                await _doc_id(stack, "handbook.html"), acl_tags=["nobody"]
            )
            await s.rollback()
        await ask(client, stack.hub, stack.headers)

    assert llm.calls == calls  # still a hit: nothing changed


# -- integrity and failure ------------------------------------------------------------------


async def test_a_tampered_entry_is_a_counted_miss_and_the_real_answer_is_served(
    stack: Stack,
) -> None:
    llm = counting_llm()
    app = stack.build(cached_settings(), llm=llm)
    async with stack.client(app) as client:
        first = await ask(client, stack.hub, stack.headers)
        key = answer_keys([k async for k in stack.redis.scan_iter("*")])[0]
        sig, _, payload = (await stack.redis.get(key)).partition(".")
        forged = json.loads(payload)
        forged["answer"] = "Employees get unlimited vacation [[chunk:forged]]."
        await stack.redis.set(key, f"{sig}.{json.dumps(forged)}")
        calls = llm.calls
        second = await ask(client, stack.hub, stack.headers)

    assert "unlimited" not in second.text
    assert second.json()["answer"] == first.json()["answer"]
    assert llm.calls > calls
    assert counter("kb_cache_requests_total", cache="answer", result="invalid") == 1.0


async def test_redis_down_serves_the_answer_without_the_cache(stack: Stack) -> None:
    llm = counting_llm()
    app = stack.build(cached_settings(), llm=llm)
    cache = app.state.rag_service.answer_cache
    assert cache is not None

    class Dead:
        def __getattr__(self, name: str) -> Any:
            async def fail(*_a: Any, **_k: Any) -> Any:
                raise ConnectionError("redis is down")

            return fail

    cache._store._redis = Dead()
    async with stack.client(app) as client:
        resp = await ask(client, stack.hub, stack.headers)

    assert resp.status_code == 200 and resp.json()["refusal"] is False
    assert counter("kb_cache_requests_total", cache="answer", result="bypass") >= 1.0


async def test_an_answer_served_by_the_fallback_model_is_not_stored(stack: Stack) -> None:
    primary = FaultyLLM(FakeLLM(mode="cite_first"), FaultPlan(default="server_error"))
    fallback = FakeLLM(mode="cite_first", model_name="fallback-model")
    app = stack.build(cached_settings(), llm=primary, fallback_llm=fallback)
    async with stack.client(app) as client:
        first = await ask(client, stack.hub, stack.headers)
        calls = primary.calls
        second = await ask(client, stack.hub, stack.headers)

    assert first.status_code == second.status_code == 200
    assert answer_keys([k async for k in stack.redis.scan_iter("*")]) == []
    assert primary.calls > calls  # the primary was tried again: nothing was cached


async def test_an_answer_made_with_a_degraded_reranker_is_not_stored(stack: Stack) -> None:
    reranker = FaultyReranker(FakeReranker(), FaultPlan(default="connection"))
    llm = counting_llm()
    app = stack.build(cached_settings(), llm=llm, reranker=reranker)
    async with stack.client(app) as client:
        first = await ask(client, stack.hub, stack.headers)
        await ask(client, stack.hub, stack.headers)

    assert first.status_code == 200
    assert answer_keys([k async for k in stack.redis.scan_iter("*")]) == []
    assert counter("kb_degraded_total", component="rerank") >= 1.0


async def test_a_guard_blocked_question_is_never_cached(stack: Stack) -> None:
    app = stack.build(cached_settings(GUARD_ENABLED=False), llm=counting_llm())
    async with stack.client(app) as client:
        await client.post(
            f"/v1/hubs/{stack.hub}/query",
            json={"question": "zzzz qqqq xxxx unknown topic entirely"},
            headers=stack.headers,
        )
    keys = answer_keys([k async for k in stack.redis.scan_iter("*")])
    for key in keys:
        value = await stack.redis.get(key)
        assert "policy_blocked" not in value and "ungrounded" not in value


async def test_a_hit_is_not_sampled_by_online_evaluation(stack: Stack) -> None:
    app = stack.build(
        cached_settings(ONLINE_EVAL_SAMPLE_RATE=1.0),
        llm=counting_llm(),
        online_eval_judge=FakeLLM(),
    )
    evaluator = app.state.online_eval
    enqueued: list[bool] = []
    original = evaluator.maybe_enqueue

    def spy(*args: Any, **kwargs: Any) -> bool:
        enqueued.append(True)
        return bool(original(*args, **kwargs))

    evaluator.maybe_enqueue = spy
    async with stack.client(app) as client:
        await ask(client, stack.hub, stack.headers)
        assert len(enqueued) == 1
        await ask(client, stack.hub, stack.headers)

    assert len(enqueued) == 1  # the hit was not offered to the judge


async def test_no_question_text_reaches_redis(stack: Stack) -> None:
    planted = "Quokka-Marmalade-Text-99182736"
    app = stack.build(cached_settings(), llm=counting_llm())
    async with stack.client(app) as client:
        await client.post(
            f"/v1/hubs/{stack.hub}/query",
            json={"question": f"What does {planted} say about vacation days?"},
            headers=stack.headers,
        )

    seen: list[str] = []
    async for key in stack.redis.scan_iter("*"):
        seen.append(key)
        kind = await stack.redis.type(key)
        if kind == "string":
            seen.append(str(await stack.redis.get(key)))
        elif kind == "zset":
            seen.extend(await stack.redis.zrange(key, 0, -1))
    blob = " ".join(seen)
    assert any(k.startswith("emb:") for k in seen)
    assert "Quokka" not in blob and "99182736" not in blob and "Marmalade" not in blob
