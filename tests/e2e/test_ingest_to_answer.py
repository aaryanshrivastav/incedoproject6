"""End-to-end path: upload -> ingest -> retrieve -> cited answer -> conversation -> feedback.

Runs the real FastAPI app against the real (local) Postgres and Redis. Only the models are
fakes (embedder, reranker, LLM), as the testing rules require for non-live tests.
"""

import json
from collections.abc import AsyncIterator
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
import redis.asyncio as aioredis
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.api.app import create_app
from kb.api.auth import issue_hs256_token
from kb.config import Settings
from kb.db.models import ChunkModel, DocumentModel
from kb.llm.fakes import FakeEmbedder, FakeLLM
from tests.integration.helpers import create_test_hub

_SECRET = "test-secret-key-minimum-32-chars-long"
PUBLIC_FACT = "Employees accrue twenty vacation days per year."
RESTRICTED_FACT = "RESTRICTED_EXEC_RETENTION_BONUS applies to directors only."


def _settings() -> Settings:
    return Settings(
        DATABASE_URL="postgresql+psycopg://kb:kb@localhost:5433/kb",
        REDIS_URL="redis://localhost:6379/0",
        JWT_SECRET=_SECRET,
        EMBEDDING_DIM=768,
        EMBEDDING_PROVIDER="fake",
        LLM_PROVIDER="fake",
        GUARD_LLM_PROVIDER="fake",  # .env points the guard at live Ollama; tests must not
        RERANKER_PROVIDER="fake",
        APP_ENV="test",
        # Pinned: fake embeddings have no real similarity, and .env holds the live value.
        REFUSAL_MIN_VECTOR_SIMILARITY=None,
        # Pinned: .env may turn on NLI grounding, which would judge the fake answer; grounding
        # has its own tests (test_grounding_adoption, test_output_guard).
        GROUNDING_CHECK="off",
        RERANK_TOP_N=5,
        JWT_ISSUER="kb-api",
        JWT_AUDIENCE="kb-client",
        QUERY_TIMEOUT_SECONDS=30,
        INGEST_TIMEOUT_SECONDS=30,
    )


def _html(fact: str) -> bytes:
    return f"<html><body><h1>Handbook</h1><p>{fact}</p></body></html>".encode()


class _Stack:
    def __init__(self, client: httpx.AsyncClient, llm: FakeLLM, org: UUID, hub: UUID) -> None:
        self.client = client
        self.llm = llm
        self.org = org
        self.hub = hub
        self.settings = _settings()

    def headers(self, user: str, roles: list[str], tags: list[str]) -> dict[str, str]:
        token = issue_hs256_token(
            settings=self.settings,
            user_id=user,
            org_id=self.org,
            hubs=[self.hub],
            tags=tags,
            roles=roles,
        )
        return {"Authorization": f"Bearer {token}"}


@pytest.fixture
async def stack(db_session: AsyncSession) -> AsyncIterator[_Stack]:
    org = uuid4()
    hub = await create_test_hub(db_session, org, "handbook")
    await db_session.commit()

    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    llm = FakeLLM()  # default: a cited answer built from the first chunk it is shown
    app = create_app(
        _settings(),
        session_factory=sf,
        redis_client=redis_client,
        embedder=FakeEmbedder(dimension=768),
        llm=llm,
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            yield _Stack(client, llm, org, hub.id)
    finally:
        await redis_client.aclose()


async def _upload(
    stack: _Stack, fact: str, *, tags: list[str], as_user: tuple[str, list[str], list[str]]
) -> dict[str, Any]:
    user, roles, user_tags = as_user
    data: dict[str, Any] = {"scope": "hub"}
    if tags:
        data["acl_tags"] = tags
    resp = await stack.client.post(
        f"/v1/hubs/{stack.hub}/documents",
        files={"file": (f"{abs(hash(fact))}.html", _html(fact), "text/html")},
        data=data,
        headers=stack.headers(user, roles, user_tags),
    )
    assert resp.status_code in (200, 201), resp.text
    body: dict[str, Any] = resp.json()
    return body


@pytest.mark.integration
async def test_upload_then_ask_returns_a_cited_answer_with_stored_snippet(
    stack: _Stack, db_session: AsyncSession
) -> None:
    editor = ("editor-1", ["editor"], ["eng"])
    uploaded = await _upload(stack, PUBLIC_FACT, tags=[], as_user=editor)
    assert uploaded["status"] == "created"

    # Ingestion really wrote chunks, with embeddings, for this document.
    n_chunks = (await db_session.execute(select(func.count(ChunkModel.id)))).scalar_one()
    assert n_chunks >= 1
    n_docs = (await db_session.execute(select(func.count(DocumentModel.id)))).scalar_one()
    assert n_docs == 1

    reader = stack.headers("reader-1", ["reader"], ["eng"])
    resp = await stack.client.post(
        f"/v1/hubs/{stack.hub}/query",
        json={"question": "How many vacation days do employees accrue?"},
        headers=reader,
    )

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["refusal"] is False
    assert len(body["citations"]) == 1
    citation = body["citations"][0]
    stored = (
        await db_session.execute(
            select(ChunkModel.text).where(ChunkModel.id == UUID(citation["chunk_id"]))
        )
    ).scalar_one()
    assert citation["snippet"] == stored  # the stored chunk text, never model output
    assert PUBLIC_FACT in citation["snippet"]
    assert f"[[chunk:{citation['chunk_id']}]]" in body["answer"]  # UUID, not the S1 label
    assert "[[chunk:S" not in body["answer"]
    assert body["prompt_version"] == "2.2.0"
    assert body["guardrail_action"] == "none"
    from kb.guardrails.canary import get_canary

    assert get_canary() not in resp.text  # the secret marker never reaches a client


@pytest.mark.integration
async def test_restricted_document_is_invisible_without_its_tag_and_visible_with_it(
    stack: _Stack,
) -> None:
    director = ("director-1", ["editor"], ["exec"])
    await _upload(stack, PUBLIC_FACT, tags=[], as_user=director)
    await _upload(stack, RESTRICTED_FACT, tags=["exec"], as_user=director)
    question = {"question": "Who gets the executive retention bonus?"}

    plain = await stack.client.post(
        f"/v1/hubs/{stack.hub}/query",
        json=question,
        headers=stack.headers("reader-1", ["reader"], ["eng"]),
    )
    prompt_for_plain = "\n".join(str(h["prompt"]) for h in stack.llm.history)
    stack.llm.history.clear()
    exec_reader = await stack.client.post(
        f"/v1/hubs/{stack.hub}/query",
        json=question,
        headers=stack.headers("reader-2", ["reader"], ["exec"]),
    )
    prompt_for_exec = "\n".join(str(h["prompt"]) for h in stack.llm.history)

    assert plain.status_code == exec_reader.status_code == 200
    assert "RESTRICTED_EXEC_RETENTION_BONUS" not in prompt_for_plain
    assert "RESTRICTED_EXEC_RETENTION_BONUS" not in plain.text
    assert "RESTRICTED_EXEC_RETENTION_BONUS" in prompt_for_exec


@pytest.mark.integration
async def test_turns_are_stored_as_a_conversation_and_feedback_attaches_to_the_answer(
    stack: _Stack,
) -> None:
    await _upload(stack, PUBLIC_FACT, tags=[], as_user=("editor-1", ["editor"], []))
    reader = stack.headers("reader-1", ["reader"], [])

    first = await stack.client.post(
        f"/v1/hubs/{stack.hub}/query", json={"question": "vacation days?"}, headers=reader
    )
    assert first.status_code == 200
    conv_id = first.json()["conversation_id"]
    second = await stack.client.post(
        f"/v1/hubs/{stack.hub}/query",
        json={"question": "and per month?", "conversation_id": conv_id},
        headers=reader,
    )
    assert second.status_code == 200
    assert second.json()["conversation_id"] == conv_id

    listing = await stack.client.get(f"/v1/hubs/{stack.hub}/conversations", headers=reader)
    assert [c["id"] for c in listing.json()["items"]] == [conv_id]

    detail = await stack.client.get(f"/v1/conversations/{conv_id}", headers=reader)
    messages = detail.json()["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant"]
    assert messages[0]["content"] == "vacation days?"

    fb = await stack.client.post(
        "/v1/feedback",
        json={"message_id": second.json()["message_id"], "rating": "up"},
        headers=reader,
    )
    assert fb.status_code == 200, fb.text

    # Another user can neither read the conversation nor rate its answer.
    stranger = stack.headers("reader-2", ["reader"], [])
    assert (
        await stack.client.get(f"/v1/conversations/{conv_id}", headers=stranger)
    ).status_code == 404
    bad_fb = await stack.client.post(
        "/v1/feedback",
        json={"message_id": first.json()["message_id"], "rating": "down"},
        headers=stranger,
    )
    assert bad_fb.status_code == 404


@pytest.mark.integration
async def test_empty_hub_refuses_without_calling_the_model(stack: _Stack) -> None:
    """With nothing ingested, the answer is a no_context refusal and no LLM call is made (I2)."""
    resp = await stack.client.post(
        f"/v1/hubs/{stack.hub}/query",
        json={"question": "What is the vacation policy?"},
        headers=stack.headers("reader-1", ["reader"], []),
    )

    body = resp.json()
    assert resp.status_code == 200
    assert body["refusal"] is True
    assert body["refusal_reason"] == "no_context"
    assert body["citations"] == []
    assert stack.llm.history == []
    json.dumps(body)  # serializable, no stack traces or internals
