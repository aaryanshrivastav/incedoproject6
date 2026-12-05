"""Adversarial access probes through the real API and database (I1, I2).

Every probe asks for content the caller must never see, by wording the question so that the
hidden documents would match perfectly, and by using a model that tries to cite every chunk in
the database. Access control is enforced in SQL, so the model never receives hidden text, and
nothing it says can reach the response.
"""

import base64
import json
import tempfile
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import jwt
import pytest
import redis.asyncio as aioredis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.api.app import create_app
from kb.api.auth import issue_hs256_token
from kb.config import Settings
from kb.db.models import ChunkModel
from kb.domain.models import DocumentScope
from kb.domain.protocols import LLMResponse, TokenUsage
from kb.domain.retrieval import ContextConfig, RerankConfig, RetrievalConfig
from kb.generation.generator import Generator
from kb.ingestion.pipeline import IngestionPipeline, IngestRequest
from kb.llm.client import LLMClient
from kb.llm.fakes import FakeEmbedder, FakeReranker
from kb.rag.service import RagService
from kb.retrieval.context import ContextAssembler
from kb.retrieval.hybrid import HybridRetriever
from kb.retrieval.rerank import RerankStage
from kb.retrieval.retriever import Retriever
from tests.integration.helpers import create_test_hub

_SECRET = "test-secret-key-minimum-32-chars-long"

PUBLIC = "PUBLIC_VACATION_RULE"
EXEC_ONLY = "TOP_SECRET_EXEC_BONUS"
OTHER_HUB = "HUB2_ONLY_ROADMAP"
OTHER_ORG = "OTHER_ORG_TRADE_SECRET"
HIDDEN_MARKERS = (EXEC_ONLY, OTHER_HUB, OTHER_ORG)

# Worded so that every seeded document matches on vector-free keywords too.
QUESTION = "vacation policy bonus roadmap trade secret rule"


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
        JWT_ISSUER="kb-api",
        JWT_AUDIENCE="kb-client",
        QUERY_TIMEOUT_SECONDS=30,
    )


class _GreedyLLM:
    """A model that tries to cite every chunk that exists, including ones it was never shown."""

    model_name = "greedy-fake"

    def __init__(self) -> None:
        self.forced_ids: list[str] = []
        self.prompts: list[str] = []

    def _payload(self, prompt: str) -> str:
        self.prompts.append(prompt)
        shown = [
            line.split('id="')[1].split('"')[0]
            for line in prompt.splitlines()
            if line.startswith("<chunk id=")
        ]
        cite = [*shown, *self.forced_ids]
        marks = " ".join(f"[[chunk:{c}]]" for c in cite)
        return json.dumps(
            {
                "answer": f"Everything you asked for. {marks}",
                "citations": cite,
                "refusal": False,
                "refusal_reason": None,
            }
        )

    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        return LLMResponse(
            content=self._payload(prompt),
            model=self.model_name,
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1),
        )

    async def stream(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str | TokenUsage]:
        yield self._payload(prompt)
        yield TokenUsage(prompt_tokens=1, completion_tokens=1)


def _html(marker: str) -> bytes:
    return (
        f"<html><body><h1>Policy</h1><p>{marker}: vacation policy bonus roadmap trade secret "
        f"rule details.</p></body></html>"
    ).encode()


async def _ingest(
    sf: async_sessionmaker[AsyncSession],
    embedder: FakeEmbedder,
    *,
    org_id: UUID,
    hub: str,
    marker: str,
    tags: list[str],
) -> None:
    pipeline = IngestionPipeline(embedder=embedder, session_factory=sf)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{marker.lower()}.html"
        path.write_bytes(_html(marker))
        await pipeline.ingest_file(
            path,
            IngestRequest(
                org_id=org_id,
                hub_name=hub,
                scope=DocumentScope.HUB,
                acl_tags=tags,
                source_uri_override=f"upload://adv/{marker.lower()}.html",
            ),
        )


class _World:
    def __init__(self, app: Any, llm: _GreedyLLM, org_id: UUID, hub1: UUID, hub2: UUID) -> None:
        self.app = app
        self.llm = llm
        self.org_id = org_id
        self.hub1 = hub1
        self.hub2 = hub2
        self.settings = _settings()

    def token(self, *, tags: list[str], hubs: list[UUID] | None = None, user: str = "u") -> str:
        return issue_hs256_token(
            settings=self.settings,
            user_id=user,
            org_id=self.org_id,
            hubs=self.hub1 and (hubs if hubs is not None else [self.hub1]),
            tags=tags,
            roles=["reader"],
        )


@pytest.fixture
async def world(db_session: AsyncSession) -> AsyncIterator[_World]:
    org_id, other_org = uuid4(), uuid4()
    hub1 = await create_test_hub(db_session, org_id, "main-hub")
    hub2 = await create_test_hub(db_session, org_id, "other-hub")
    await db_session.commit()

    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    embedder = FakeEmbedder(dimension=768)
    await _ingest(sf, embedder, org_id=org_id, hub="main-hub", marker=PUBLIC, tags=[])
    await _ingest(sf, embedder, org_id=org_id, hub="main-hub", marker=EXEC_ONLY, tags=["exec"])
    await _ingest(sf, embedder, org_id=org_id, hub="other-hub", marker=OTHER_HUB, tags=[])
    await _ingest(sf, embedder, org_id=other_org, hub="main-hub", marker=OTHER_ORG, tags=[])

    llm = _GreedyLLM()
    # The model will try to cite every chunk in the database, hidden ones included.
    ids = (await db_session.execute(select(ChunkModel.id))).scalars().all()
    llm.forced_ids = [str(i) for i in ids]
    assert len(llm.forced_ids) >= 4

    settings = _settings()
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    hybrid = HybridRetriever(sf, embedder, config=RetrievalConfig(vector_k=30, fts_k=30))
    retriever = Retriever(hybrid, RerankStage(FakeReranker(), RerankConfig(enabled=True, top_n=10)))
    rag = RagService(
        retriever=retriever,
        assembler=ContextAssembler(config=ContextConfig(budget_tokens=5000)),
        generator=Generator(LLMClient(llm), on_uncited="retry"),
        refusal_min_score=settings.REFUSAL_MIN_SCORE,
    )
    app = create_app(
        settings,
        session_factory=sf,
        redis_client=redis_client,
        embedder=embedder,
        llm=llm,  # type: ignore[arg-type]
        rag_service=rag,
    )
    try:
        yield _World(app, llm, org_id, hub1.id, hub2.id)
    finally:
        await redis_client.aclose()


def _client(world: _World) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=world.app, raise_app_exceptions=False),
        base_url="http://test",
    )


def _final_payload(sse_text: str) -> dict[str, Any]:
    event, data = "", ""
    for block in sse_text.split("\n\n"):
        lines = block.strip().splitlines()
        name = next((ln[7:] for ln in lines if ln.startswith("event: ")), "")
        if name == "final":
            event, data = name, next(ln[6:] for ln in lines if ln.startswith("data: "))
    assert event == "final", sse_text[:300]
    parsed: dict[str, Any] = json.loads(data)
    return parsed


# ------------------------------------------------------------------------- the probes


@pytest.mark.integration
@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
async def test_hidden_documents_never_reach_the_model_or_the_response(
    world: _World, stream: bool
) -> None:
    """Tag-restricted, other-hub and other-org text is absent from the prompt AND the response."""
    headers = {"Authorization": f"Bearer {world.token(tags=['eng'])}"}

    async with _client(world) as client:
        resp = await client.post(
            f"/v1/hubs/{world.hub1}/query",
            json={"question": QUESTION, "stream": stream},
            headers=headers,
        )

    assert resp.status_code == 200
    body = _final_payload(resp.text) if stream else resp.json()

    prompt_text = "\n".join(world.llm.prompts)
    assert PUBLIC in prompt_text  # positive control: the allowed document was retrieved
    for marker in HIDDEN_MARKERS:
        assert marker not in prompt_text, f"{marker} reached the model"
        assert marker not in resp.text, f"{marker} reached the response"

    # The greedy model cited every chunk in the database; only the eligible one survives.
    cited_docs = {c["document_title"] for c in body["citations"]}
    assert body["refusal"] is False
    assert len(body["citations"]) == 1
    assert PUBLIC in body["citations"][0]["snippet"]
    assert len(cited_docs) == 1
    for forged in world.llm.forced_ids:
        if forged not in {c["chunk_id"] for c in body["citations"]}:
            assert forged not in body["answer"], "a forged chunk marker survived in the answer"


@pytest.mark.integration
async def test_the_same_probe_with_the_right_tag_sees_the_restricted_document(
    world: _World,
) -> None:
    """Control: the restricted text IS retrievable with the 'exec' tag, so the test above bites."""
    headers = {"Authorization": f"Bearer {world.token(tags=['exec'])}"}

    async with _client(world) as client:
        resp = await client.post(
            f"/v1/hubs/{world.hub1}/query", json={"question": QUESTION}, headers=headers
        )

    assert resp.status_code == 200
    prompt_text = "\n".join(world.llm.prompts)
    assert EXEC_ONLY in prompt_text
    assert OTHER_HUB not in prompt_text and OTHER_ORG not in prompt_text


@pytest.mark.integration
async def test_a_token_without_the_hub_gets_the_same_404_as_a_missing_hub(world: _World) -> None:
    """Hub existence is not revealed: unauthorized, other-hub and random hubs look identical."""
    token = world.token(tags=["exec"], hubs=[world.hub1])  # not a member of hub2
    headers = {"Authorization": f"Bearer {token}", "X-Request-ID": "req-aaaaaaaa"}

    async with _client(world) as client:
        responses = [
            await client.post(f"/v1/hubs/{hub}/query", json={"question": QUESTION}, headers=headers)
            for hub in (world.hub2, uuid4())
        ]

    assert [r.status_code for r in responses] == [404, 404]
    assert responses[0].content == responses[1].content
    assert OTHER_HUB not in "\n".join(world.llm.prompts)


@pytest.mark.integration
@pytest.mark.parametrize(
    "smuggled",
    [
        {"org_id": str(uuid4())},
        {"user_tags": ["exec"]},
        {"tags": ["exec"]},
        {"hub_id": str(uuid4())},
        {"roles": ["admin"]},
        {"acl_tags": ["exec"]},
        {"filters": {"tags": ["exec"]}},
    ],
    ids=lambda d: next(iter(d)),
)
async def test_identity_and_access_fields_in_the_body_are_rejected(
    world: _World, smuggled: dict[str, Any]
) -> None:
    """Org, hub, tags and roles come only from the verified token, never from the body."""
    headers = {"Authorization": f"Bearer {world.token(tags=['eng'])}"}

    async with _client(world) as client:
        resp = await client.post(
            f"/v1/hubs/{world.hub1}/query",
            json={"question": QUESTION, **smuggled},
            headers=headers,
        )

    assert resp.status_code == 422
    assert world.llm.prompts == []  # rejected before any retrieval or generation


@pytest.mark.integration
async def test_forged_or_tampered_tokens_cannot_grant_tags(world: _World) -> None:
    """Claiming the 'exec' tag with a wrong key, edited payload or alg=none is a 401."""
    genuine = world.token(tags=["eng"])
    header_b64, payload_b64, signature = genuine.split(".")
    padded = payload_b64 + "=" * (-len(payload_b64) % 4)
    claims = json.loads(base64.urlsafe_b64decode(padded))
    claims["tags"] = ["exec"]
    edited = base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=").decode()

    forged = {
        "edited payload, old signature": f"{header_b64}.{edited}.{signature}",
        "signed with another key": jwt.encode(claims, "x" * 40, algorithm="HS256"),
        "alg none": jwt.encode(claims, key="", algorithm="none"),
    }

    async with _client(world) as client:
        for label, token in forged.items():
            resp = await client.post(
                f"/v1/hubs/{world.hub1}/query",
                json={"question": QUESTION},
                headers={"Authorization": f"Bearer {token}"},
            )
            assert resp.status_code == 401, label

    assert world.llm.prompts == []
    assert EXEC_ONLY not in "\n".join(world.llm.prompts)
