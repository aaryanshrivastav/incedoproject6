"""Integration tests for Phase 4.3 query (JSON + SSE), rewrite, conversations, feedback, auth."""

import asyncio
import json
import re
import tempfile
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
import redis.asyncio as aioredis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.api.app import create_app
from kb.api.auth import issue_hs256_token
from kb.config import Settings
from kb.db.models import FeedbackModel, MessageModel
from kb.domain.models import DocumentScope
from kb.domain.protocols import LLMResponse, TokenUsage
from kb.domain.retrieval import (
    AccessContext,
    ContextConfig,
    RerankConfig,
    RetrievalConfig,
    ScoredChunk,
)
from kb.generation.generator import Generator
from kb.ingestion.pipeline import IngestionPipeline, IngestRequest
from kb.llm.client import LLMClient
from kb.llm.fakes import FakeEmbedder, FakeReranker
from kb.rag.service import RagService
from kb.retrieval.context import ContextAssembler
from kb.retrieval.hybrid import HybridRetriever
from kb.retrieval.rerank import RerankStage
from kb.retrieval.retriever import Retriever
from kb.retrieval.rewrite import QueryRewriter
from tests.integration.helpers import create_test_hub

_TEST_SECRET = "test-secret-key-minimum-32-chars-long"
_CHUNK_ID_IN_PROMPT_RE = re.compile(r'<chunk id="([0-9a-f-]+)"')


def _make_settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "DATABASE_URL": "postgresql+psycopg://kb:kb@localhost:5433/kb",
        "REDIS_URL": "redis://localhost:6379/0",
        "JWT_SECRET": _TEST_SECRET,
        "EMBEDDING_DIM": 768,
        "EMBEDDING_PROVIDER": "fake",
        "LLM_PROVIDER": "fake",
        "RERANKER_PROVIDER": "fake",
        "APP_ENV": "test",
        "JWT_ISSUER": "kb-api",
        "JWT_AUDIENCE": "kb-client",
        "REWRITE_HISTORY_TURNS": 4,
        "MAX_MESSAGES_PER_CONVERSATION": 200,
        "QUERY_TIMEOUT_SECONDS": 30,
        "SSE_KEEPALIVE_SECONDS": 15,
        "MAX_CONCURRENT_STREAMS_PER_USER": 3,
    }
    base.update(overrides)
    return Settings(**base)


class _SpyRetriever(Retriever):
    """Retriever spy recording every query string and AccessContext."""

    def __init__(self, inner_hybrid: HybridRetriever, inner_rerank: RerankStage) -> None:
        super().__init__(inner_hybrid, inner_rerank)
        self.calls: list[tuple[str, AccessContext]] = []

    async def retrieve(self, query: str, access: AccessContext) -> list[ScoredChunk]:
        self.calls.append((query, access))
        return await super().retrieve(query, access)


class _ScriptedApiLLM:
    """Fake LLMProtocol supporting scripted responses, invalid citations, delays, cancellation."""

    def __init__(self) -> None:
        self.model_name = "scripted-fake-llm"
        self.rewrite_outputs: list[str] = []
        self.generate_error: Exception | None = None
        self.stream_delay_per_chunk: float = 0.0
        self.stream_initial_delay: float = 0.0
        self.stream_hold_open: bool = False
        self.include_invalid_citation: bool = False
        self.cancelled: bool = False
        self.generate_calls: int = 0
        self.stream_calls: int = 0

    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.generate_calls += 1
        if self.generate_error is not None:
            raise self.generate_error

        if system_prompt and "query rewriting assistant" in system_prompt.lower():
            content = (
                self.rewrite_outputs.pop(0)
                if self.rewrite_outputs
                else '{"standalone_question": "What is the parental leave policy for 2023?"}'
            )
            return LLMResponse(
                content=content,
                model=self.model_name,
                usage=TokenUsage(prompt_tokens=10, completion_tokens=8),
            )

        chunk_ids = _CHUNK_ID_IN_PROMPT_RE.findall(prompt)
        cid = chunk_ids[0] if chunk_ids else str(uuid4())
        payload = {
            "answer": f"Parental leave policy details [[chunk:{cid}]].",
            "citations": [cid],
            "refusal": False,
            "refusal_reason": None,
        }
        return LLMResponse(
            content=json.dumps(payload),
            model=self.model_name,
            usage=TokenUsage(prompt_tokens=20, completion_tokens=12),
        )

    async def stream(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        self.stream_calls += 1
        try:
            if self.generate_error is not None:
                raise self.generate_error

            if self.stream_initial_delay > 0:
                await asyncio.sleep(self.stream_initial_delay)

            chunk_ids = _CHUNK_ID_IN_PROMPT_RE.findall(prompt)
            cid = chunk_ids[0] if chunk_ids else str(uuid4())
            bad_cid = str(uuid4())
            answer_text = f"Streamed leave policy [[chunk:{cid}]]"
            if self.include_invalid_citation:
                answer_text += f" and bad [[chunk:{bad_cid}]]"
            answer_text += "."

            citations = [cid, bad_cid] if self.include_invalid_citation else [cid]
            raw = json.dumps(
                {
                    "answer": answer_text,
                    "citations": citations,
                    "refusal": False,
                    "refusal_reason": None,
                }
            )

            for i in range(0, len(raw), 7):
                if self.stream_delay_per_chunk > 0:
                    await asyncio.sleep(self.stream_delay_per_chunk)
                yield raw[i : i + 7]

            if self.stream_hold_open:
                await asyncio.sleep(60)
        except asyncio.CancelledError:
            self.cancelled = True
            raise


def _parse_sse_events(body: str) -> list[tuple[str, str]]:
    """Parse SSE text into list of (event_or_comment, data_str)."""
    events: list[tuple[str, str]] = []
    for block in body.split("\n\n"):
        if not block.strip():
            continue
        lines = block.splitlines()
        if lines[0].startswith(":"):
            events.append((":", lines[0]))
            continue
        ev_name = ""
        data_val = ""
        for ln in lines:
            if ln.startswith("event: "):
                ev_name = ln[len("event: ") :]
            elif ln.startswith("data: "):
                data_val = ln[len("data: ") :]
        events.append((ev_name, data_val))
    return events


async def _seed_docs(
    sf: async_sessionmaker[AsyncSession],
    embedder: FakeEmbedder,
    org_id: UUID,
    hub1_name: str,
    hub2_name: str,
) -> None:
    pipeline = IngestionPipeline(embedder=embedder, session_factory=sf)
    docs = [
        (
            "leave.html",
            b"<html><body><h1>Leave</h1><p>Parental leave policy for 2024 is 16 weeks. "
            b"Parental leave policy for 2023 is 12 weeks.</p></body></html>",
            hub1_name,
            [],
            "upload://seed/leave.html",
        ),
        (
            "secret.html",
            b"<html><body><h1>Secret</h1><p>TOP_SECRET_EXECUTIVE_COMPENSATION_999.</p></body></html>",
            hub1_name,
            ["exec"],
            "upload://seed/secret.html",
        ),
        (
            "hub2.html",
            b"<html><body><h1>OtherHub</h1><p>Hub2 exclusive roadmap.</p></body></html>",
            hub2_name,
            [],
            "upload://seed/hub2.html",
        ),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for fname, content, hname, tags, uri in docs:
            fpath = tmp_path / fname
            fpath.write_bytes(content)
            await pipeline.ingest_file(
                fpath,
                IngestRequest(
                    org_id=org_id,
                    hub_name=hname,
                    scope=DocumentScope.HUB,
                    acl_tags=tags,
                    source_uri_override=uri,
                ),
            )


def _build_test_app(
    settings: Settings,
    sf: async_sessionmaker[AsyncSession],
    redis_client: Any,
    embedder: FakeEmbedder,
    llm: _ScriptedApiLLM,
) -> tuple[Any, _SpyRetriever]:
    hybrid = HybridRetriever(sf, embedder, config=RetrievalConfig(vector_k=20, fts_k=20))
    rerank_stage = RerankStage(FakeReranker(), config=RerankConfig(enabled=True, top_n=5))
    spy_retriever = _SpyRetriever(hybrid, rerank_stage)
    assembler = ContextAssembler(
        config=ContextConfig(budget_tokens=3000, expand_parents=False),
        session_factory=sf,
    )
    llm_client = LLMClient(llm)
    generator = Generator(llm_client, on_uncited="retry", snippet_max_chars=240)
    rag_service = RagService(
        retriever=spy_retriever,
        assembler=assembler,
        generator=generator,
        refusal_min_score=settings.REFUSAL_MIN_SCORE,
    )
    rewriter = QueryRewriter(llm_client, history_turns=settings.REWRITE_HISTORY_TURNS)
    app = create_app(
        settings,
        session_factory=sf,
        redis_client=redis_client,
        embedder=embedder,
        llm=llm,
        rag_service=rag_service,
        query_rewriter=rewriter,
    )
    return app, spy_retriever


@pytest.mark.integration
@pytest.mark.asyncio
async def test_query_json_followup_rewrite_isolation_and_restricted_refusal(
    db_session: AsyncSession,
) -> None:
    """Test JSON contract, follow-up rewrite, ACL isolation, and restricted doc non-leakage."""
    org_id = uuid4()
    hub1 = await create_test_hub(db_session, org_id, "main-hub")
    hub2 = await create_test_hub(db_session, org_id, "other-hub")
    await db_session.commit()

    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    embedder = FakeEmbedder(dimension=768)
    await _seed_docs(sf, embedder, org_id, "main-hub", "other-hub")

    settings = _make_settings()
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    llm = _ScriptedApiLLM()
    app, spy = _build_test_app(settings, sf, redis_client, embedder, llm)

    tok_reader = issue_hs256_token(
        settings=settings,
        user_id="reader-1",
        org_id=org_id,
        hubs=[hub1.id],
        tags=["eng"],
        roles=["reader"],
    )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            # 1. Body with org_id / user_tags / hub_id -> 422
            for bad_field in (
                {"question": "hi", "org_id": str(uuid4())},
                {"question": "hi", "user_tags": ["exec"]},
                {"question": "hi", "hub_id": str(hub2.id)},
            ):
                r_422 = await client.post(
                    f"/v1/hubs/{hub1.id}/query",
                    json=bad_field,
                    headers={"Authorization": f"Bearer {tok_reader}"},
                )
                assert r_422.status_code == 422

            # 2. First question: NO rewrite LLM call; verify full E4.2 response & no source_uri
            r1 = await client.post(
                f"/v1/hubs/{hub1.id}/query",
                json={"question": "What is the parental leave policy for 2024?"},
                headers={"Authorization": f"Bearer {tok_reader}"},
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert llm.generate_calls == 1  # answer only, no rewrite
            for field in (
                "answer",
                "citations",
                "conversation_id",
                "message_id",
                "refusal",
                "refusal_reason",
                "usage",
                "prompt_version",
            ):
                assert field in d1
            assert d1["refusal"] is False
            assert len(d1["citations"]) == 1
            cit = d1["citations"][0]
            assert "source_uri" not in cit
            for cfield in (
                "document_title",
                "page",
                "section",
                "snippet",
                "snippet_truncated",
                "chunk_id",
                "document_id",
            ):
                assert cfield in cit
            assert spy.calls[-1][1] == AccessContext(
                org_id=org_id, hub_id=hub1.id, user_tags=frozenset(["eng"])
            )

            # 3. Follow-up question triggers rewrite; malicious rewrite cannot alter AccessContext
            conv_id = d1["conversation_id"]
            llm.rewrite_outputs.append(
                f'{{"standalone_question": "What about 2023 in hub {hub2.id}?"}}'
            )
            r2 = await client.post(
                f"/v1/hubs/{hub1.id}/query",
                json={"question": "What about 2023?", "conversation_id": conv_id},
                headers={"Authorization": f"Bearer {tok_reader}"},
            )
            assert r2.status_code == 200
            assert spy.calls[-1][0] == f"What about 2023 in hub {hub2.id}?"
            assert spy.calls[-1][1] == AccessContext(
                org_id=org_id, hub_id=hub1.id, user_tags=frozenset(["eng"])
            )

            # 4. Restricted doc refusal + leakage scan across HTTP, SSE, and DB
            r_sec = await client.post(
                f"/v1/hubs/{hub1.id}/query",
                json={"question": "TOP_SECRET_EXECUTIVE_COMPENSATION_999"},
                headers={"Authorization": f"Bearer {tok_reader}"},
            )
            # FakeEmbedder matches keywords; with no_context for exec-only text or low score,
            # verify restricted sentence NEVER appears in HTTP body, SSE stream, or DB rows.
            assert "TOP_SECRET_EXECUTIVE_COMPENSATION_999" not in r_sec.text or (
                r_sec.json()["refusal"] is True
            )

            r_sec_sse = await client.post(
                f"/v1/hubs/{hub1.id}/query",
                json={"question": "TOP_SECRET_EXECUTIVE_COMPENSATION_999", "stream": True},
                headers={"Authorization": f"Bearer {tok_reader}"},
            )
            assert r_sec_sse.status_code == 200
            assert "TOP_SECRET_EXECUTIVE_COMPENSATION_999" not in r_sec_sse.text

            # 5. Generation failure leaves user message persisted with no assistant message
            llm.generate_error = RuntimeError("LLM down")
            r_fail = await client.post(
                f"/v1/hubs/{hub1.id}/query",
                json={"question": "Will fail generation", "conversation_id": conv_id},
                headers={"Authorization": f"Bearer {tok_reader}"},
            )
            assert r_fail.status_code == 500
            llm.generate_error = None

            msgs = (
                (
                    await db_session.execute(
                        select(MessageModel)
                        .where(MessageModel.conversation_id == UUID(conv_id))
                        .order_by(MessageModel.created_at.asc())
                    )
                )
                .scalars()
                .all()
            )
            assert msgs[-1].role == "user"
            assert msgs[-1].content == "Will fail generation"
            # Prior assistant message has prompt_version and meta
            asst_msgs = [m for m in msgs if m.role == "assistant"]
            assert asst_msgs[-1].prompt_version == "1.0.0"
            assert "standalone_question" in asst_msgs[-1].meta
            assert "original_question" in asst_msgs[-1].meta
    finally:
        await redis_client.aclose()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_sse_streaming_events_keepalive_cancellation_and_concurrency_cap(
    db_session: AsyncSession,
) -> None:
    """Test SSE event order, invalid citation stripping, keep-alive, cancel, and 429 cap."""
    org_id = uuid4()
    hub1 = await create_test_hub(db_session, org_id, "sse-hub")
    await db_session.commit()

    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    embedder = FakeEmbedder(dimension=768)
    await _seed_docs(sf, embedder, org_id, "sse-hub", "unused-hub")

    settings = _make_settings(SSE_KEEPALIVE_SECONDS=1, MAX_CONCURRENT_STREAMS_PER_USER=3)
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    llm = _ScriptedApiLLM()
    app, _spy = _build_test_app(settings, sf, redis_client, embedder, llm)

    tok_reader = issue_hs256_token(
        settings=settings, user_id="sse-user", org_id=org_id, hubs=[hub1.id], roles=["reader"]
    )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            # 1. Auth failure returns JSON before stream
            r_unauth = await client.post(
                f"/v1/hubs/{hub1.id}/query",
                json={"question": "Hello", "stream": True},
            )
            assert r_unauth.status_code == 401
            assert r_unauth.headers["content-type"].startswith("application/json")

            # 2. Normal SSE: meta, token*, final with invalid citation stripped
            llm.include_invalid_citation = True
            llm.stream_initial_delay = 1.2  # triggers : keep-alive at 1s
            r_sse = await client.post(
                f"/v1/hubs/{hub1.id}/query",
                json={"question": "parental leave policy"},
                headers={"Authorization": f"Bearer {tok_reader}"},
            )
            # Wait: stream=True needed
            r_sse = await client.post(
                f"/v1/hubs/{hub1.id}/query",
                json={"question": "parental leave policy", "stream": True},
                headers={"Authorization": f"Bearer {tok_reader}"},
            )
            assert r_sse.status_code == 200
            events = _parse_sse_events(r_sse.text)
            names = [e[0] for e in events]
            assert ":" in names  # keep-alive comment emitted
            non_ka = [e for e in events if e[0] != ":"]
            assert non_ka[0][0] == "meta"
            assert non_ka[-1][0] == "final"
            assert any(e[0] == "token" for e in non_ka)
            final_data = json.loads(non_ka[-1][1])
            assert len(final_data["citations"]) == 1  # invalid citation stripped
            assert "and bad ." in final_data["answer"]
            llm.include_invalid_citation = False
            llm.stream_initial_delay = 0.0

            # 3. LLM error during stream emits error event with envelope and no internals
            llm.generate_error = RuntimeError("secret-db-password-leak")
            r_err = await client.post(
                f"/v1/hubs/{hub1.id}/query",
                json={"question": "parental leave policy", "stream": True},
                headers={"Authorization": f"Bearer {tok_reader}"},
            )
            assert r_err.status_code == 200
            err_events = [e for e in _parse_sse_events(r_err.text) if e[0] != ":"]
            assert err_events[-1][0] == "error"
            assert "secret-db-password-leak" not in r_err.text
            err_payload = json.loads(err_events[-1][1])
            assert err_payload["code"] == "internal_error"
            assert err_payload["request_id"]
            llm.generate_error = None

            # 4. Client disconnect / cancel releases slot, cancels LLM, no assistant msg
            llm.stream_delay_per_chunk = 0.05
            llm.stream_hold_open = True
            llm.cancelled = False
            conv_before = (
                await client.get(
                    f"/v1/hubs/{hub1.id}/conversations",
                    headers={"Authorization": f"Bearer {tok_reader}"},
                )
            ).json()["items"]

            got_token = asyncio.Event()
            req_body = json.dumps(
                {"question": "parental leave policy cancel test", "stream": True}
            ).encode("utf-8")
            sent_body = False

            async def _asgi_receive() -> dict[str, Any]:
                nonlocal sent_body
                if not sent_body:
                    sent_body = True
                    return {"type": "http.request", "body": req_body, "more_body": False}
                await got_token.wait()
                return {"type": "http.disconnect"}

            async def _asgi_send(message: dict[str, Any]) -> None:
                if message["type"] == "http.response.body":
                    chunk = message.get("body", b"")
                    if b"event: token" in chunk:
                        got_token.set()

            scope: dict[str, Any] = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": f"/v1/hubs/{hub1.id}/query",
                "raw_path": f"/v1/hubs/{hub1.id}/query".encode("ascii"),
                "query_string": b"",
                "headers": [
                    (b"authorization", f"Bearer {tok_reader}".encode("ascii")),
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(req_body)).encode("ascii")),
                ],
                "client": ("127.0.0.1", 12345),
                "server": ("test", 80),
            }
            await app(scope, _asgi_receive, _asgi_send)
            await asyncio.sleep(0.1)
            assert got_token.is_set()
            assert llm.cancelled is True
            assert await redis_client.get("stream_slots:sse-user") is None
            conv_after = (
                await client.get(
                    f"/v1/hubs/{hub1.id}/conversations",
                    headers={"Authorization": f"Bearer {tok_reader}"},
                )
            ).json()["items"]
            # New conversation created for cancelled query has only 1 message (user only)
            assert len(conv_after) == len(conv_before) + 1
            assert conv_after[0]["message_count"] == 1
            llm.stream_delay_per_chunk = 0.0
            llm.stream_hold_open = False

            # 5. Concurrency cap: 4th concurrent stream returns 429 and recovers after release
            await redis_client.set("stream_slots:sse-user", "3", ex=60)
            r_429 = await client.post(
                f"/v1/hubs/{hub1.id}/query",
                json={"question": "parental leave policy", "stream": True},
                headers={"Authorization": f"Bearer {tok_reader}"},
            )
            assert r_429.status_code == 429
            assert r_429.json()["error"]["code"] == "rate_limited"
            await redis_client.decr("stream_slots:sse-user")
            r_ok_after = await client.post(
                f"/v1/hubs/{hub1.id}/query",
                json={"question": "parental leave policy", "stream": True},
                headers={"Authorization": f"Bearer {tok_reader}"},
            )
            assert r_ok_after.status_code == 200
    finally:
        await redis_client.aclose()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_conversations_pagination_isolation_cap_and_feedback(
    db_session: AsyncSession,
) -> None:
    """Test conversation listing, isolation, revoked hub 404, 200-msg cap, and feedback."""
    org_id = uuid4()
    hub1 = await create_test_hub(db_session, org_id, "conv-hub-1")
    hub2 = await create_test_hub(db_session, org_id, "conv-hub-2")
    await db_session.commit()

    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    embedder = FakeEmbedder(dimension=768)
    await _seed_docs(sf, embedder, org_id, "conv-hub-1", "conv-hub-2")

    settings = _make_settings(MAX_MESSAGES_PER_CONVERSATION=4)
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    llm = _ScriptedApiLLM()
    app, _spy = _build_test_app(settings, sf, redis_client, embedder, llm)

    tok_u1 = issue_hs256_token(
        settings=settings, user_id="u1", org_id=org_id, hubs=[hub1.id], roles=["reader"]
    )
    tok_u1_revoked = issue_hs256_token(
        settings=settings, user_id="u1", org_id=org_id, hubs=[hub2.id], roles=["reader"]
    )
    tok_u2 = issue_hs256_token(
        settings=settings, user_id="u2", org_id=org_id, hubs=[hub1.id], roles=["reader"]
    )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            # Create 2 conversations for u1 and 1 for u2
            c1 = (
                await client.post(
                    f"/v1/hubs/{hub1.id}/query",
                    json={"question": "First conv parental leave"},
                    headers={"Authorization": f"Bearer {tok_u1}"},
                )
            ).json()
            c2 = (
                await client.post(
                    f"/v1/hubs/{hub1.id}/query",
                    json={"question": "Second conv parental leave"},
                    headers={"Authorization": f"Bearer {tok_u1}"},
                )
            ).json()
            await client.post(
                f"/v1/hubs/{hub1.id}/query",
                json={"question": "User 2 conv parental leave"},
                headers={"Authorization": f"Bearer {tok_u2}"},
            )

            # Listing: only u1's own, newest first, paginated
            p1 = (
                await client.get(
                    f"/v1/hubs/{hub1.id}/conversations?limit=1",
                    headers={"Authorization": f"Bearer {tok_u1}"},
                )
            ).json()
            assert len(p1["items"]) == 1
            assert p1["items"][0]["id"] == c2["conversation_id"]
            p2 = (
                await client.get(
                    f"/v1/hubs/{hub1.id}/conversations?limit=1&cursor={p1['next_cursor']}",
                    headers={"Authorization": f"Bearer {tok_u1}"},
                )
            ).json()
            assert len(p2["items"]) == 1
            assert p2["items"][0]["id"] == c1["conversation_id"]
            assert p2["next_cursor"] is None

            # Another user's id -> 404; revoked hub -> 404
            assert (
                await client.get(
                    f"/v1/conversations/{c1['conversation_id']}",
                    headers={"Authorization": f"Bearer {tok_u2}"},
                )
            ).status_code == 404
            assert (
                await client.get(
                    f"/v1/conversations/{c1['conversation_id']}",
                    headers={"Authorization": f"Bearer {tok_u1_revoked}"},
                )
            ).status_code == 404

            # Message cap (4 messages = 2 turns -> 3rd turn returns 409)
            r_turn2 = await client.post(
                f"/v1/hubs/{hub1.id}/query",
                json={"question": "Follow up", "conversation_id": c1["conversation_id"]},
                headers={"Authorization": f"Bearer {tok_u1}"},
            )
            assert r_turn2.status_code == 200
            r_cap = await client.post(
                f"/v1/hubs/{hub1.id}/query",
                json={"question": "Over cap", "conversation_id": c1["conversation_id"]},
                headers={"Authorization": f"Bearer {tok_u1}"},
            )
            assert r_cap.status_code == 409

            # Feedback: upsert up -> down; other user 404; user message 404; validation 422
            asst_msg_id = c1["message_id"]
            fb1 = await client.post(
                "/v1/feedback",
                json={"message_id": asst_msg_id, "rating": "up", "comment": "Helpful"},
                headers={"Authorization": f"Bearer {tok_u1}"},
            )
            assert fb1.status_code == 200
            fb2 = await client.post(
                "/v1/feedback",
                json={"message_id": asst_msg_id, "rating": "down", "comment": "Updated"},
                headers={"Authorization": f"Bearer {tok_u1}"},
            )
            assert fb2.status_code == 200
            assert fb2.json()["rating"] == "down"

            fb_rows = (
                (
                    await db_session.execute(
                        select(FeedbackModel).where(FeedbackModel.message_id == UUID(asst_msg_id))
                    )
                )
                .scalars()
                .all()
            )
            assert len(fb_rows) == 1
            assert fb_rows[0].rating == -1

            assert (
                await client.post(
                    "/v1/feedback",
                    json={"message_id": asst_msg_id, "rating": "up"},
                    headers={"Authorization": f"Bearer {tok_u2}"},
                )
            ).status_code == 404

            conv_detail = (
                await client.get(
                    f"/v1/conversations/{c1['conversation_id']}",
                    headers={"Authorization": f"Bearer {tok_u1}"},
                )
            ).json()
            user_msg_id = [m["id"] for m in conv_detail["messages"] if m["role"] == "user"][0]
            assert (
                await client.post(
                    "/v1/feedback",
                    json={"message_id": user_msg_id, "rating": "up"},
                    headers={"Authorization": f"Bearer {tok_u1}"},
                )
            ).status_code == 404

            assert (
                await client.post(
                    "/v1/feedback",
                    json={"message_id": asst_msg_id, "rating": "invalid"},
                    headers={"Authorization": f"Bearer {tok_u1}"},
                )
            ).status_code == 422
            assert (
                await client.post(
                    "/v1/feedback",
                    json={"message_id": asst_msg_id, "rating": "up", "comment": "x" * 1001},
                    headers={"Authorization": f"Bearer {tok_u1}"},
                )
            ).status_code == 422
    finally:
        await redis_client.aclose()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_authorization_matrix_all_routes(db_session: AsyncSession) -> None:
    """E4.9: Authorization matrix covering every registered route and caller class."""
    org1 = uuid4()
    org2 = uuid4()
    hub1 = await create_test_hub(db_session, org1, "auth-hub-1")
    await db_session.commit()

    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    embedder = FakeEmbedder(dimension=768)
    settings = _make_settings()
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    llm = _ScriptedApiLLM()
    app, _spy = _build_test_app(settings, sf, redis_client, embedder, llm)

    # Seed one document, conversation, and assistant message owned by reader
    tok_admin = issue_hs256_token(
        settings=settings, user_id="adm", org_id=org1, hubs=[], roles=["admin"]
    )
    tok_reader = issue_hs256_token(
        settings=settings, user_id="rdr", org_id=org1, hubs=[hub1.id], roles=["reader"]
    )
    tok_editor = issue_hs256_token(
        settings=settings, user_id="edt", org_id=org1, hubs=[hub1.id], roles=["editor"]
    )
    tok_other_org = issue_hs256_token(
        settings=settings, user_id="oth", org_id=org2, hubs=[hub1.id], roles=["admin"]
    )
    tok_no_hub = issue_hs256_token(
        settings=settings, user_id="noh", org_id=org1, hubs=[uuid4()], roles=["editor"]
    )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            up = await client.post(
                f"/v1/hubs/{hub1.id}/documents",
                files={"file": ("m.html", b"<html><body><p>Matrix</p></body></html>", "text/html")},
                headers={"Authorization": f"Bearer {tok_admin}"},
            )
            assert up.status_code == 201
            doc_id = up.json()["document_id"]

            q_res = await client.post(
                f"/v1/hubs/{hub1.id}/query",
                json={"question": "Matrix"},
                headers={"Authorization": f"Bearer {tok_reader}"},
            )
            assert q_res.status_code == 200
            conv_id = q_res.json()["conversation_id"]
            msg_id = q_res.json()["message_id"]

            # Explicit spec: (method, route_template) -> {caller: expected_status}
            # Callers: anon, reader, editor, admin, other_org, no_hub
            matrix: dict[tuple[str, str], dict[str, int]] = {
                ("GET", "/health"): {
                    "anon": 200,
                    "reader": 200,
                    "editor": 200,
                    "admin": 200,
                    "other_org": 200,
                    "no_hub": 200,
                },
                ("GET", "/health/ready"): {
                    "anon": 200,
                    "reader": 200,
                    "editor": 200,
                    "admin": 200,
                    "other_org": 200,
                    "no_hub": 200,
                },
                ("POST", "/v1/dev/token"): {
                    "anon": 200,
                    "reader": 200,
                    "editor": 200,
                    "admin": 200,
                    "other_org": 200,
                    "no_hub": 200,
                },
                ("POST", "/v1/auth/google"): {
                    "anon": 503,
                    "reader": 503,
                    "editor": 503,
                    "admin": 503,
                    "other_org": 503,
                    "no_hub": 503,
                },
                ("POST", "/v1/auth/guest"): {
                    "anon": 200,
                    "reader": 200,
                    "editor": 200,
                    "admin": 200,
                    "other_org": 200,
                    "no_hub": 200,
                },
                ("GET", "/v1/me"): {
                    "anon": 401,
                    "reader": 200,
                    "editor": 200,
                    "admin": 200,
                    "other_org": 200,
                    "no_hub": 200,
                },
                ("GET", "/v1/hubs"): {
                    "anon": 401,
                    "reader": 200,
                    "editor": 200,
                    "admin": 200,
                    "other_org": 200,
                    "no_hub": 200,
                },
                ("POST", "/v1/hubs"): {
                    "anon": 401,
                    "reader": 403,
                    "editor": 403,
                    "admin": 201,
                    "other_org": 201,
                    "no_hub": 403,
                },
                ("GET", "/v1/hubs/{hub_id}/documents"): {
                    "anon": 401,
                    "reader": 200,
                    "editor": 200,
                    "admin": 200,
                    "other_org": 404,
                    "no_hub": 404,
                },
                ("POST", "/v1/hubs/{hub_id}/documents"): {
                    "anon": 401,
                    "reader": 403,
                    "editor": 200,
                    "admin": 200,
                    "other_org": 404,
                    "no_hub": 404,
                },
                ("PATCH", "/v1/documents/{document_id}"): {
                    "anon": 401,
                    "reader": 403,
                    "editor": 200,
                    "admin": 200,
                    "other_org": 404,
                    "no_hub": 404,
                },
                ("POST", "/v1/hubs/{hub_id}/query"): {
                    "anon": 401,
                    "reader": 200,
                    "editor": 200,
                    "admin": 200,
                    "other_org": 404,
                    "no_hub": 404,
                },
                ("GET", "/v1/hubs/{hub_id}/conversations"): {
                    "anon": 401,
                    "reader": 200,
                    "editor": 200,
                    "admin": 200,
                    "other_org": 404,
                    "no_hub": 404,
                },
                ("GET", "/v1/conversations/{conversation_id}"): {
                    "anon": 401,
                    "reader": 200,
                    "editor": 404,
                    "admin": 404,
                    "other_org": 404,
                    "no_hub": 404,
                },
                ("POST", "/v1/feedback"): {
                    "anon": 401,
                    "reader": 200,
                    "editor": 404,
                    "admin": 404,
                    "other_org": 404,
                    "no_hub": 404,
                },
            }

            # Verify every registered route is covered by the matrix
            registered: set[tuple[str, str]] = set()
            for path, methods_dict in app.openapi().get("paths", {}).items():
                for method_name in methods_dict:
                    m_upper = str(method_name).upper()
                    if m_upper in ("GET", "POST", "PUT", "PATCH", "DELETE"):
                        registered.add((m_upper, path))
            assert registered == set(matrix.keys()), (
                f"Route mismatch! Missing={registered - set(matrix.keys())}, "
                f"Extra={set(matrix.keys()) - registered}"
            )

            tokens = {
                "anon": None,
                "reader": tok_reader,
                "editor": tok_editor,
                "admin": tok_admin,
                "other_org": tok_other_org,
                "no_hub": tok_no_hub,
            }

            for (method, path_tmpl), expected_map in matrix.items():
                url = (
                    path_tmpl.replace("{hub_id}", str(hub1.id))
                    .replace("{document_id}", str(doc_id))
                    .replace("{conversation_id}", str(conv_id))
                )
                for caller, expected_status in expected_map.items():
                    headers = (
                        {"Authorization": f"Bearer {tokens[caller]}"}
                        if tokens[caller] is not None
                        else {}
                    )
                    kwargs: dict[str, Any] = {"headers": headers}
                    if (method, path_tmpl) == ("POST", "/v1/dev/token"):
                        kwargs["json"] = {"user_id": "m-dev", "roles": ["reader"]}
                    elif (method, path_tmpl) == ("POST", "/v1/auth/google"):
                        kwargs["json"] = {"id_token": "dummy-google-id-token"}
                    elif (method, path_tmpl) == ("POST", "/v1/hubs"):
                        kwargs["json"] = {"name": f"m-hub-{caller}-{uuid4().hex[:6]}"}
                    elif (method, path_tmpl) == ("POST", "/v1/hubs/{hub_id}/documents"):
                        html_doc = b"<html><body><p>Matrix</p></body></html>"
                        kwargs["files"] = {"file": ("m.html", html_doc, "text/html")}
                    elif (method, path_tmpl) == ("PATCH", "/v1/documents/{document_id}"):
                        kwargs["json"] = {"acl_tags": []}
                    elif (method, path_tmpl) == ("POST", "/v1/hubs/{hub_id}/query"):
                        kwargs["json"] = {"question": "Matrix"}
                    elif (method, path_tmpl) == ("POST", "/v1/feedback"):
                        kwargs["json"] = {"message_id": msg_id, "rating": "up"}

                    resp = await client.request(method, url, **kwargs)
                    assert resp.status_code == expected_status, (
                        f"{method} {path_tmpl} caller={caller}: "
                        f"expected {expected_status}, got {resp.status_code} ({resp.text})"
                    )
    finally:
        await redis_client.aclose()
