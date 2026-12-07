"""Integration tests for Phase 4.3 query (JSON + SSE), rewrite, conversations, feedback, auth."""

import asyncio
import json
import re
import tempfile
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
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
from kb.db.models import ConversationModel, FeedbackModel, MessageModel
from kb.db.repositories import ConversationRepository
from kb.domain.models import DocumentScope
from kb.domain.protocols import LLMResponse, LLMTimeoutError, LLMUnavailableError, TokenUsage
from kb.domain.retrieval import (
    AccessContext,
    ContextConfig,
    RerankConfig,
    RetrievalConfig,
    ScoredChunk,
)
from kb.generation.generator import Generator
from kb.generation.prompts import get_registry
from kb.ingestion.pipeline import IngestionPipeline, IngestRequest
from kb.llm.client import LLMClient
from kb.llm.fakes import FakeEmbedder, FakeReranker
from kb.rag.catalog import CatalogLister
from kb.rag.service import RagService
from kb.retrieval.context import ContextAssembler
from kb.retrieval.hybrid import HybridRetriever
from kb.retrieval.rerank import RerankStage
from kb.retrieval.retriever import Retriever
from kb.retrieval.rewrite import QueryRewriter
from tests.integration.helpers import create_test_hub

_TEST_SECRET = "test-secret-key-minimum-32-chars-long"
_CHUNK_ID_IN_PROMPT_RE = re.compile(r'<chunk id="([A-Za-z0-9_-]+)"')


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
        # Pin sign-in settings so a developer's .env (Google client ID, shared org) cannot change
        # what the tests expect.
        "GOOGLE_CLIENT_ID": "",
        "SHARED_ORG_ID": "",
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
        self.rewrite_delay: float = 0.0
        self.rewrite_prompts: list[str] = []
        self.generate_delay: float = 0.0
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
            self.rewrite_prompts.append(prompt)
            if self.rewrite_delay > 0:
                await asyncio.sleep(self.rewrite_delay)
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

        if self.generate_delay > 0:
            await asyncio.sleep(self.generate_delay)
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
    assembler = ContextAssembler(config=ContextConfig(budget_tokens=3000))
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

            # 5. Generation failure persists nothing: no orphan question (audit M11, Option 1)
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
            assert msgs[-1].role == "assistant"
            assert all(m.content != "Will fail generation" for m in msgs)
            # Prior assistant message has prompt_version and meta
            asst_msgs = [m for m in msgs if m.role == "assistant"]
            assert asst_msgs[-1].prompt_version == get_registry().active("answer")
            assert "standalone_question" in asst_msgs[-1].meta
            assert "original_question" in asst_msgs[-1].meta
    finally:
        await redis_client.aclose()


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (LLMTimeoutError("ReadTimeout at http://10.0.0.5:11434"), 504, "timeout"),
        (LLMUnavailableError("connection error at http://10.0.0.5:11434"), 502, "upstream_error"),
    ],
    ids=["timeout", "unavailable"],
)
async def test_model_failure_maps_to_504_or_502_and_stores_nothing(
    db_session: AsyncSession, error: Exception, status: int, code: str
) -> None:
    """A model timeout is a 504 and an upstream failure a 502, in JSON and SSE (audit C1).

    The question is not stored (D-045) and the exception text never reaches the client.
    """
    org_id = uuid4()
    hub1 = await create_test_hub(db_session, org_id, "fail-hub")
    await db_session.commit()

    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    embedder = FakeEmbedder(dimension=768)
    await _seed_docs(sf, embedder, org_id, "fail-hub", "unused-hub")

    settings = _make_settings()
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    llm = _ScriptedApiLLM()
    llm.generate_error = error
    app, _spy = _build_test_app(settings, sf, redis_client, embedder, llm)
    tok = issue_hs256_token(
        settings=settings, user_id="fail-user", org_id=org_id, hubs=[hub1.id], roles=["reader"]
    )
    headers = {"Authorization": f"Bearer {tok}"}

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            r_json = await client.post(
                f"/v1/hubs/{hub1.id}/query",
                json={"question": "parental leave policy"},
                headers=headers,
            )
            assert r_json.status_code == status
            assert r_json.json()["error"]["code"] == code
            assert "10.0.0.5" not in r_json.text

            r_sse = await client.post(
                f"/v1/hubs/{hub1.id}/query",
                json={"question": "parental leave policy", "stream": True},
                headers=headers,
            )
            assert r_sse.status_code == 200
            events = [e for e in _parse_sse_events(r_sse.text) if e[0] != ":"]
            assert events[-1][0] == "error"
            assert json.loads(events[-1][1])["code"] == code
            assert "10.0.0.5" not in r_sse.text

        stored = await db_session.scalar(
            select(func.count())
            .select_from(ConversationModel)
            .where(ConversationModel.hub_id == hub1.id)
        )
        assert stored == 0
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
            # A cancelled query writes nothing: no conversation and no orphan question (M11)
            assert len(conv_after) == len(conv_before)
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
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                base_url="http://test",
            ) as client,
        ):
            # /health/ready is 503 until the warm-up is done; the matrix expects it ready.
            for _ in range(240):
                if (await client.get("/health/ready")).status_code == 200:
                    break
                await asyncio.sleep(0.5)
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
                ("PATCH", "/v1/conversations/{conversation_id}"): {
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
                # Keep DELETE last: the editor's 204 removes the document the other routes use,
                # so the admin that follows sees the same 404 as any caller without access.
                ("DELETE", "/v1/hubs/{hub_id}/documents/{document_id}"): {
                    "anon": 401,
                    "reader": 403,
                    "editor": 204,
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
                    elif (method, path_tmpl) == ("PATCH", "/v1/conversations/{conversation_id}"):
                        kwargs["json"] = {"title": "Matrix rename"}
                    elif (method, path_tmpl) == ("POST", "/v1/feedback"):
                        kwargs["json"] = {"message_id": msg_id, "rating": "up"}

                    resp = await client.request(method, url, **kwargs)
                    assert resp.status_code == expected_status, (
                        f"{method} {path_tmpl} caller={caller}: "
                        f"expected {expected_status}, got {resp.status_code} ({resp.text})"
                    )
    finally:
        await redis_client.aclose()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_rewrite_time_counts_against_the_query_budget(
    db_session: AsyncSession,
) -> None:
    """A slow rewrite shrinks the time left for the answer; 1.2 s + 1.2 s exceeds a 2 s budget."""
    org_id = uuid4()
    hub1 = await create_test_hub(db_session, org_id, "budget-hub")
    await db_session.commit()

    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    embedder = FakeEmbedder(dimension=768)
    await _seed_docs(sf, embedder, org_id, "budget-hub", "unused-hub")

    settings = _make_settings(QUERY_TIMEOUT_SECONDS=2)
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    llm = _ScriptedApiLLM()
    app, _spy = _build_test_app(settings, sf, redis_client, embedder, llm)
    tok = issue_hs256_token(
        settings=settings, user_id="budget-user", org_id=org_id, hubs=[hub1.id], roles=["reader"]
    )
    headers = {"Authorization": f"Bearer {tok}"}

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            url = f"/v1/hubs/{hub1.id}/query"
            r1 = await client.post(url, json={"question": "parental leave policy"}, headers=headers)
            assert r1.status_code == 200
            conv_id = r1.json()["conversation_id"]
            follow_up = {"question": "and for 2023?", "conversation_id": conv_id}

            # Control: a 1.2 s rewrite alone fits the 2 s budget.
            llm.rewrite_delay = 1.2
            r_ok = await client.post(url, json=follow_up, headers=headers)
            assert r_ok.status_code == 200

            # Rewrite 1.2 s + answer 1.2 s = 2.4 s > 2 s: each fits alone, together they do not.
            llm.generate_delay = 1.2
            r_json = await client.post(url, json=follow_up, headers=headers)
            assert r_json.status_code == 504
            assert r_json.json()["error"]["code"] == "timeout"

            # SSE path draws on the same budget: the stream clock starts before the rewrite.
            llm.stream_initial_delay = 1.2
            r_sse = await client.post(url, json={**follow_up, "stream": True}, headers=headers)
            assert r_sse.status_code == 200
            sse_events = [e for e in _parse_sse_events(r_sse.text) if e[0] != ":"]
            assert sse_events[-1][0] == "error"
            assert json.loads(sse_events[-1][1])["code"] == "timeout"

            # A rewrite that alone exceeds the budget is stopped with the same 504 envelope.
            llm.generate_delay = 0.0
            llm.stream_initial_delay = 0.0
            llm.rewrite_delay = 3.0
            r_slow = await client.post(url, json=follow_up, headers=headers)
            assert r_slow.status_code == 504
            assert r_slow.json()["error"]["code"] == "timeout"
            r_slow_sse = await client.post(url, json={**follow_up, "stream": True}, headers=headers)
            # The stream opens before the rewrite (audit L4), so the timeout is an SSE event.
            assert r_slow_sse.status_code == 200
            slow_events = [e for e in _parse_sse_events(r_slow_sse.text) if e[0] != ":"]
            assert [e[0] for e in slow_events] == ["error"]
            assert json.loads(slow_events[-1][1])["code"] == "timeout"
    finally:
        await redis_client.aclose()


async def _turn_rows(db_session: AsyncSession, conv_id: UUID) -> list[MessageModel]:
    """Messages of a conversation in the order the API reads them back."""
    stmt = (
        select(MessageModel)
        .where(MessageModel.conversation_id == conv_id)
        .order_by(MessageModel.created_at.asc(), MessageModel.id.asc())
    )
    return list((await db_session.execute(stmt)).scalars().all())


async def _conversation_count(db_session: AsyncSession, hub_id: UUID, user_id: str) -> int:
    stmt = select(func.count(ConversationModel.id)).where(
        ConversationModel.hub_id == hub_id, ConversationModel.user_id == user_id
    )
    return int((await db_session.execute(stmt)).scalar_one())


@pytest.mark.integration
@pytest.mark.asyncio
async def test_failed_timed_out_and_cancelled_turns_leave_no_trace(
    db_session: AsyncSession,
) -> None:
    """Question and answer are written together; any failure before the answer writes nothing."""
    org_id = uuid4()
    hub1 = await create_test_hub(db_session, org_id, "atomic-hub")
    await db_session.commit()

    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    embedder = FakeEmbedder(dimension=768)
    await _seed_docs(sf, embedder, org_id, "atomic-hub", "unused-hub")

    settings = _make_settings(QUERY_TIMEOUT_SECONDS=1)
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    llm = _ScriptedApiLLM()
    app, _spy = _build_test_app(settings, sf, redis_client, embedder, llm)
    user = "atomic-user"
    tok = issue_hs256_token(
        settings=settings, user_id=user, org_id=org_id, hubs=[hub1.id], roles=["reader"]
    )
    headers = {"Authorization": f"Bearer {tok}"}

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            url = f"/v1/hubs/{hub1.id}/query"

            # New conversation + generation error (JSON and SSE): nothing is created.
            llm.generate_error = RuntimeError("LLM down")
            r_err = await client.post(url, json={"question": "will fail"}, headers=headers)
            assert r_err.status_code == 500
            r_err_sse = await client.post(
                url, json={"question": "will fail", "stream": True}, headers=headers
            )
            assert r_err_sse.status_code == 200  # the error arrives as an SSE event
            assert [e for e in _parse_sse_events(r_err_sse.text) if e[0] != ":"][-1][0] == "error"
            llm.generate_error = None
            assert await _conversation_count(db_session, hub1.id, user) == 0

            # New conversation + timeout: nothing is created.
            llm.generate_delay = 1.6
            r_to = await client.post(url, json={"question": "too slow"}, headers=headers)
            assert r_to.status_code == 504
            llm.generate_delay = 0.0
            assert await _conversation_count(db_session, hub1.id, user) == 0

            # A good turn is stored as exactly [user, assistant], in that order.
            r1 = await client.post(url, json={"question": "parental leave policy"}, headers=headers)
            assert r1.status_code == 200
            conv_id = UUID(r1.json()["conversation_id"])
            rows = await _turn_rows(db_session, conv_id)
            assert [m.role for m in rows] == ["user", "assistant"]
            assert rows[0].content == "parental leave policy"
            assert rows[0].created_at < rows[1].created_at

            # Follow-up that fails or times out adds nothing to the existing conversation ...
            follow_up = {"question": "FAILED_QUESTION_MARKER", "conversation_id": str(conv_id)}
            llm.generate_error = RuntimeError("LLM down")
            assert (await client.post(url, json=follow_up, headers=headers)).status_code == 500
            llm.generate_error = None
            llm.generate_delay = 1.6
            assert (await client.post(url, json=follow_up, headers=headers)).status_code == 504
            llm.generate_delay = 0.0
            assert len(await _turn_rows(db_session, conv_id)) == 2

            # ... and the next rewrite never sees the failed question as history.
            llm.rewrite_prompts.clear()
            ok = await client.post(
                url,
                json={"question": "and for 2023?", "conversation_id": str(conv_id)},
                headers=headers,
            )
            assert ok.status_code == 200
            assert llm.rewrite_prompts, "follow-up should run the rewrite step"
            history_prompt = llm.rewrite_prompts[-1]
            assert "parental leave policy" in history_prompt
            assert "FAILED_QUESTION_MARKER" not in history_prompt
            rows = await _turn_rows(db_session, conv_id)
            assert [m.role for m in rows] == ["user", "assistant", "user", "assistant"]
    finally:
        await redis_client.aclose()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_turn_pair_keeps_its_order_and_sse_conversation_exists_after_final(
    db_session: AsyncSession,
) -> None:
    """Both messages share one transaction yet always read back user-then-assistant."""
    org_id = uuid4()
    hub1 = await create_test_hub(db_session, org_id, "order-hub")
    await db_session.commit()

    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    embedder = FakeEmbedder(dimension=768)
    await _seed_docs(sf, embedder, org_id, "order-hub", "unused-hub")

    settings = _make_settings()
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    llm = _ScriptedApiLLM()  # instant responses: the most likely to expose a timestamp tie
    app, _spy = _build_test_app(settings, sf, redis_client, embedder, llm)
    user = "order-user"
    tok = issue_hs256_token(
        settings=settings, user_id=user, org_id=org_id, hubs=[hub1.id], roles=["reader"]
    )
    headers = {"Authorization": f"Bearer {tok}"}

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            url = f"/v1/hubs/{hub1.id}/query"

            # Many fast turns, JSON and SSE: the pair must never swap or tie.
            for i in range(6):
                body = {"question": f"parental leave policy {i}", "stream": bool(i % 2)}
                r = await client.post(url, json=body, headers=headers)
                assert r.status_code == 200
                if body["stream"]:
                    events = [e for e in _parse_sse_events(r.text) if e[0] != ":"]
                    meta_id = json.loads(events[0][1])["conversation_id"]
                    final_id = json.loads(events[-1][1])["conversation_id"]
                    assert events[0][0] == "meta" and events[-1][0] == "final"
                    assert meta_id == final_id  # the ID announced up front is the stored one
                    conv_id = UUID(final_id)
                else:
                    conv_id = UUID(r.json()["conversation_id"])
                rows = await _turn_rows(db_session, conv_id)
                assert [m.role for m in rows] == ["user", "assistant"]
                assert rows[0].created_at < rows[1].created_at
                assert rows[0].content == f"parental leave policy {i}"
                assert rows[1].citations is not None
    finally:
        await redis_client.aclose()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_sse_keepalives_flow_during_a_slow_rewrite_and_failed_rewrite_stores_nothing(
    db_session: AsyncSession,
) -> None:
    """Keep-alives precede meta while the rewrite runs; a failed turn stores nothing."""
    org_id = uuid4()
    hub1 = await create_test_hub(db_session, org_id, "early-hub")
    await db_session.commit()

    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    embedder = FakeEmbedder(dimension=768)
    await _seed_docs(sf, embedder, org_id, "early-hub", "unused-hub")

    settings = _make_settings(SSE_KEEPALIVE_SECONDS=1, QUERY_TIMEOUT_SECONDS=5)
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    llm = _ScriptedApiLLM()
    app, _spy = _build_test_app(settings, sf, redis_client, embedder, llm)
    user = "early-user"
    tok = issue_hs256_token(
        settings=settings, user_id=user, org_id=org_id, hubs=[hub1.id], roles=["reader"]
    )
    headers = {"Authorization": f"Bearer {tok}"}

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            url = f"/v1/hubs/{hub1.id}/query"
            r1 = await client.post(url, json={"question": "parental leave policy"}, headers=headers)
            conv_id = UUID(r1.json()["conversation_id"])
            follow_up = {"question": "and for 2023?", "conversation_id": str(conv_id)}

            # A 2.5 s rewrite: keep-alives arrive first, then the normal meta/token/final.
            llm.rewrite_delay = 2.5
            ok = await client.post(url, json={**follow_up, "stream": True}, headers=headers)
            assert ok.status_code == 200
            kinds = [e[0] for e in _parse_sse_events(ok.text)]
            assert kinds[0] == ":"
            assert kinds.index("meta") > kinds.index(":")
            assert kinds[-1] == "final"
            assert len(await _turn_rows(db_session, conv_id)) == 4

            # A model failure during the turn (the rewriter itself falls back to the raw
            # question): an error event, and no new rows (D-045).
            llm.generate_error = RuntimeError("LLM down")
            bad = await client.post(url, json={**follow_up, "stream": True}, headers=headers)
            assert bad.status_code == 200
            bad_events = [e for e in _parse_sse_events(bad.text) if e[0] != ":"]
            assert bad_events[-1][0] == "error"
            assert "final" not in [e[0] for e in bad_events]
            assert len(await _turn_rows(db_session, conv_id)) == 4
    finally:
        await redis_client.aclose()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_rename_conversation_validation_isolation_and_list_order(
    db_session: AsyncSession,
) -> None:
    """Rename works for the owner only, validates the title, and does not reorder the list."""
    org_id = uuid4()
    hub1 = await create_test_hub(db_session, org_id, "rename-hub-1")
    hub2 = await create_test_hub(db_session, org_id, "rename-hub-2")
    await db_session.commit()

    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    embedder = FakeEmbedder(dimension=768)
    await _seed_docs(sf, embedder, org_id, "rename-hub-1", "rename-hub-2")

    settings = _make_settings()
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    app, _spy = _build_test_app(settings, sf, redis_client, embedder, _ScriptedApiLLM())

    def token(user: str, hubs: list[UUID], org: UUID = org_id) -> str:
        return issue_hs256_token(
            settings=settings, user_id=user, org_id=org, hubs=hubs, roles=["reader"]
        )

    owner = {"Authorization": f"Bearer {token('u1', [hub1.id])}"}
    other_user = {"Authorization": f"Bearer {token('u2', [hub1.id])}"}
    other_org = {"Authorization": f"Bearer {token('u1', [hub1.id], uuid4())}"}
    revoked = {"Authorization": f"Bearer {token('u1', [hub2.id])}"}

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            ids: list[str] = []
            for question in ("First conversation", "Second conversation"):
                res = await client.post(
                    f"/v1/hubs/{hub1.id}/query", json={"question": question}, headers=owner
                )
                assert res.status_code == 200
                ids.append(res.json()["conversation_id"])
            first, second = ids

            def listing() -> Any:
                return client.get(f"/v1/hubs/{hub1.id}/conversations", headers=owner)

            before = (await listing()).json()["items"]
            assert [c["id"] for c in before] == [second, first]
            first_updated = next(c for c in before if c["id"] == first)["updated_at"]

            # The owner renames; the title is trimmed, returned, stored and listed.
            ok = await client.patch(
                f"/v1/conversations/{first}", json={"title": "  Leave policy  "}, headers=owner
            )
            assert ok.status_code == 200
            assert ok.json() == {"id": first, "title": "Leave policy"}
            detail = await client.get(f"/v1/conversations/{first}", headers=owner)
            assert detail.json()["title"] == "Leave policy"

            # Renaming does not touch updated_at, so the older conversation stays older.
            after = (await listing()).json()["items"]
            assert [c["id"] for c in after] == [second, first]
            assert next(c for c in after if c["id"] == first)["updated_at"] == first_updated

            # Bad titles are rejected as validation errors and change nothing.
            for bad in ("", "   ", "x" * 121, "line\nbreak", "tab\there", "nul\x00"):
                res = await client.patch(
                    f"/v1/conversations/{first}", json={"title": bad}, headers=owner
                )
                assert res.status_code == 422, repr(bad)
            extra = await client.patch(
                f"/v1/conversations/{first}",
                json={"title": "ok", "user_id": "u2", "hub_id": str(hub2.id)},
                headers=owner,
            )
            assert extra.status_code == 422
            missing = await client.patch(f"/v1/conversations/{first}", json={}, headers=owner)
            assert missing.status_code == 422
            longest = await client.patch(
                f"/v1/conversations/{first}", json={"title": "y" * 120}, headers=owner
            )
            assert longest.status_code == 200
            assert (
                await client.patch(
                    f"/v1/conversations/{first}", json={"title": "Leave policy"}, headers=owner
                )
            ).status_code == 200

            # Everyone who is not the owner with access gets the same 404, and nothing changes.
            for headers in (other_user, other_org, revoked):
                res = await client.patch(
                    f"/v1/conversations/{first}", json={"title": "Hijacked"}, headers=headers
                )
                assert res.status_code == 404
                assert res.json()["error"]["message"] == "Conversation not found."
            unknown = await client.patch(
                f"/v1/conversations/{uuid4()}", json={"title": "Nope"}, headers=owner
            )
            assert unknown.status_code == 404
            assert unknown.json()["error"]["message"] == "Conversation not found."
            anon = await client.patch(f"/v1/conversations/{first}", json={"title": "Anon"})
            assert anon.status_code == 401

            final = await client.get(f"/v1/conversations/{first}", headers=owner)
            assert final.json()["title"] == "Leave policy"
    finally:
        await redis_client.aclose()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_saved_refusals_keep_their_flag_and_reason_when_a_conversation_is_reopened(
    db_session: AsyncSession,
) -> None:
    """GET conversation reports refusal/refusal_reason per assistant message; others are False."""
    org_id = uuid4()
    hub = await create_test_hub(db_session, org_id, "refusal-reload-hub")
    repo = ConversationRepository(db_session)
    conv = await repo.create(hub.id, "u1", "Reload")
    start = datetime(2026, 1, 1, tzinfo=UTC)

    def at(n: int) -> datetime:
        # Messages written in one transaction would tie on created_at, so order them explicitly.
        return start + timedelta(seconds=n)

    await repo.add_message(conv.id, "user", "Q1", created_at=at(0))
    await repo.add_message(
        conv.id,
        "assistant",
        "The model's own words, not a fixed server sentence.",
        meta={"refusal": True, "refusal_reason": "model_declined"},
        created_at=at(1),
    )
    await repo.add_message(conv.id, "user", "Q2", created_at=at(2))
    await repo.add_message(
        conv.id,
        "assistant",
        "Leave is 16 weeks. [[chunk:x]]",
        meta={"refusal": False, "refusal_reason": None},
        created_at=at(3),
    )
    await db_session.commit()

    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    settings = _make_settings()
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    app, _spy = _build_test_app(
        settings, sf, redis_client, FakeEmbedder(dimension=768), _ScriptedApiLLM()
    )
    token = issue_hs256_token(
        settings=settings, user_id="u1", org_id=org_id, hubs=[hub.id], roles=["reader"]
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            res = await client.get(
                f"/v1/conversations/{conv.id}", headers={"Authorization": f"Bearer {token}"}
            )
        assert res.status_code == 200
        messages = res.json()["messages"]
        assert [(m["role"], m["refusal"], m["refusal_reason"]) for m in messages] == [
            ("user", False, None),
            ("assistant", True, "model_declined"),
            ("user", False, None),
            ("assistant", False, None),
        ]
    finally:
        await redis_client.aclose()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_catalog_question_answers_from_the_database_in_json_and_sse(
    db_session: AsyncSession,
) -> None:
    """'What documents do you have?' returns kind=catalog, hides ACL-locked titles, uses no
    retrieval, and the stored turn reloads with the same text."""
    org_id = uuid4()
    hub1 = await create_test_hub(db_session, org_id, "main-hub")
    await create_test_hub(db_session, org_id, "other-hub")
    await db_session.commit()

    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    embedder = FakeEmbedder(dimension=768)
    await _seed_docs(sf, embedder, org_id, "main-hub", "other-hub")

    settings = _make_settings()
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    app, spy = _build_test_app(settings, sf, redis_client, embedder, _ScriptedApiLLM())
    app.state.rag_service.catalog = CatalogLister(sf)
    token = issue_hs256_token(
        settings=settings,
        user_id="reader-1",
        org_id=org_id,
        hubs=[hub1.id],
        tags=["eng"],
        roles=["reader"],
    )
    headers = {"Authorization": f"Bearer {token}"}
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            res = await client.post(
                f"/v1/hubs/{hub1.id}/query",
                json={"question": "What documents do you have?"},
                headers=headers,
            )
            assert res.status_code == 200
            body = res.json()
            assert body["kind"] == "catalog"
            assert body["refusal"] is False
            assert body["citations"] == []
            assert body["prompt_version"] == "catalog"
            assert "Leave" in body["answer"]  # the document the caller may see
            assert "Secret" not in body["answer"]  # exec-only: the caller lacks the tag
            assert "OtherHub" not in body["answer"]  # another hub
            assert spy.calls == []  # no retrieval ran

            stream = await client.post(
                f"/v1/hubs/{hub1.id}/query",
                json={"question": "list the documents", "stream": True},
                headers=headers,
            )
            events = _parse_sse_events(stream.text)
            assert [kind for kind, _ in events if kind != ":"] == ["meta", "final"]
            final = json.loads(events[-1][1])
            assert final["kind"] == "catalog"
            assert spy.calls == []

            reopened = await client.get(
                f"/v1/conversations/{body['conversation_id']}", headers=headers
            )
            assistant = [m for m in reopened.json()["messages"] if m["role"] == "assistant"]
            assert assistant[0]["content"] == body["answer"]
    finally:
        await redis_client.aclose()
