"""The main path end to end: ingest the sample documents, ask, get verified citations, refuse
what the caller may not see, reopen the conversation (Phase 7.3, E7.4).

Three variants:
* the HTTP API with fake providers (always runs; real Postgres and Redis, fake models);
* the CLI (``kb ingest`` then ``kb ask --json``) with fake providers;
* a ``live`` variant against the local models (opt-in: ``-m live``, needs Ollama and Postgres).

The sample corpus and its planted facts come from ``data/raw/sample/manifest.json``.
"""

import asyncio
import json
import urllib.request
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
import redis.asyncio as aioredis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from typer.testing import CliRunner

from kb.api.app import create_app
from kb.api.auth import issue_hs256_token
from kb.cli import app as cli_app
from kb.config import Settings, get_settings
from kb.db.models import ChunkModel, DocumentModel
from kb.domain.models import DocumentScope
from kb.ingestion.pipeline import IngestionPipeline, IngestRequest
from kb.llm.fakes import FakeEmbedder, FakeLLM, FakeReranker
from tests.integration.helpers import create_test_hub

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "data" / "raw" / "sample"
MANIFEST: dict[str, dict[str, str]] = json.loads((SAMPLE / "manifest.json").read_text("utf-8"))
SECRET = "test-secret-key-minimum-32-chars-long"

# One document of each parsed format, and the manifest entry that plants a fact in it.
PUBLIC_SOURCES = (
    "hr_benefits_guide.pdf",
    "code_of_conduct.pdf",
    "database_migration_plan.docx",
    "api_design_standards.docx",
)
RESTRICTED_SOURCE = "cloud_security_standard.pdf"
RESTRICTED_TAG = "security-team"


def settings(**kw: Any) -> Settings:
    base: dict[str, Any] = {
        "DATABASE_URL": "postgresql+psycopg://kb:kb@localhost:5433/kb",
        "REDIS_URL": "redis://localhost:6379/0",
        "JWT_SECRET": SECRET,
        "JWT_ISSUER": "kb-api",
        "JWT_AUDIENCE": "kb-client",
        "EMBEDDING_DIM": 768,
        "EMBEDDING_PROVIDER": "fake",
        "LLM_PROVIDER": "fake",
        "GUARD_LLM_PROVIDER": "fake",
        "RERANKER_PROVIDER": "fake",
        "APP_ENV": "test",
        "REFUSAL_MIN_VECTOR_SIMILARITY": None,
        "GROUNDING_CHECK": "off",
        "GUARD_ENABLED": False,  # the guards have their own suites; this path is retrieval + cite
        "RERANK_TOP_N": 5,
        "QUERY_TIMEOUT_SECONDS": 30,
        "STREAM_MODE": "validated",
    }
    base.update(kw)
    return Settings(_env_file=None, **base)


async def ingest(
    sf: async_sessionmaker[AsyncSession],
    org: UUID,
    hub_name: str,
    source: str,
    *,
    acl_tags: tuple[str, ...] = (),
) -> None:
    result = await IngestionPipeline(
        embedder=FakeEmbedder(dimension=768), session_factory=sf
    ).ingest_file(
        SAMPLE / source,
        IngestRequest(
            org_id=org, hub_name=hub_name, scope=DocumentScope.HUB, acl_tags=list(acl_tags)
        ),
    )
    assert result.status.value in ("created", "updated"), (source, result.status, result.reason)


class World:
    def __init__(self, client: httpx.AsyncClient, org: UUID, hubs: dict[str, UUID]) -> None:
        self.client = client
        self.org = org
        self.hubs = hubs

    def headers(
        self, *, user: str = "reader-1", tags: tuple[str, ...] = (), roles: str = "reader"
    ) -> dict[str, str]:
        token = issue_hs256_token(
            settings=settings(),
            user_id=user,
            org_id=self.org,
            hubs=list(self.hubs.values()),
            tags=list(tags),
            roles=[roles],
        )
        return {"Authorization": f"Bearer {token}"}

    async def ask(self, hub: str, question: str, **kw: Any) -> httpx.Response:
        headers = kw.pop("headers", None) or self.headers()
        return await self.client.post(
            f"/v1/hubs/{self.hubs[hub]}/query", json={"question": question, **kw}, headers=headers
        )


@pytest.fixture
async def world(db_session: AsyncSession) -> AsyncIterator[World]:
    org = uuid4()
    hubs = {
        "handbook": (await create_test_hub(db_session, org, "handbook")).id,
        "restricted": (await create_test_hub(db_session, org, "restricted")).id,
    }
    await db_session.commit()
    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    for source in PUBLIC_SOURCES:
        await ingest(sf, org, "handbook", source)
    await ingest(sf, org, "restricted", RESTRICTED_SOURCE, acl_tags=(RESTRICTED_TAG,))

    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    app = create_app(
        settings(),
        session_factory=sf,
        redis_client=redis_client,
        embedder=FakeEmbedder(dimension=768),
        reranker=FakeReranker(),
        llm=FakeLLM(mode="cite_first"),
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            yield World(client, org, hubs)
    finally:
        await redis_client.aclose()


# -- HTTP API, fake providers ------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.parametrize("source", PUBLIC_SOURCES)
async def test_each_sample_document_answers_with_citations_that_exist_in_the_database(
    world: World, db_session: AsyncSession, source: str
) -> None:
    entry = MANIFEST[source]

    resp = await world.ask("handbook", entry["question"])

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["refusal"] is False and body["citations"], body
    for citation in body["citations"]:
        row = (
            await db_session.execute(
                select(ChunkModel.text, ChunkModel.is_active, DocumentModel.org_id)
                .join(DocumentModel, DocumentModel.id == ChunkModel.document_id)
                .where(ChunkModel.id == UUID(citation["chunk_id"]))
            )
        ).one()
        stored, active, org = row
        assert active and org == world.org  # a real, live chunk of this org
        # The snippet is stored text, cut at a word boundary: an exact prefix, never model output.
        assert stored.startswith(citation["snippet"])
        if not citation["snippet_truncated"]:
            assert citation["snippet"] == stored
        assert f"[[chunk:{citation['chunk_id']}]]" in body["answer"]
    assert "[[chunk:S" not in body["answer"]  # the model's short labels never reach a client


@pytest.mark.integration
async def test_the_planted_fact_is_in_the_stored_text_of_a_cited_chunk(
    world: World, db_session: AsyncSession
) -> None:
    entry = MANIFEST["hr_benefits_guide.pdf"]

    body = (await world.ask("handbook", entry["question"])).json()

    assert body["citations"], body
    cited_ids = [UUID(c["chunk_id"]) for c in body["citations"]]
    texts = (
        (await db_session.execute(select(ChunkModel.text).where(ChunkModel.id.in_(cited_ids))))
        .scalars()
        .all()
    )
    # The snippet is cut short, so the fact is checked in the cited chunks' stored text. Exactly
    # the planted fact: a looser word such as the topic name would pass for a wrong chunk
    # (audit phase 7, F14).
    assert any(entry["planted_fact"].rstrip(".") in text for text in texts), (
        entry["planted_fact"],
        texts,
    )


@pytest.mark.integration
async def test_a_user_without_the_acl_tag_is_refused_restricted_content(world: World) -> None:
    question = MANIFEST[RESTRICTED_SOURCE]["question"]
    planted = MANIFEST[RESTRICTED_SOURCE]["planted_fact"]

    plain = await world.ask("restricted", question, headers=world.headers(user="plain"))
    cleared = await world.ask(
        "restricted", question, headers=world.headers(user="cleared", tags=(RESTRICTED_TAG,))
    )

    assert plain.status_code == 200
    assert plain.json()["refusal"] is True and plain.json()["refusal_reason"] == "no_context"
    assert plain.json()["citations"] == []
    assert planted not in plain.text
    assert cleared.json()["refusal"] is False and cleared.json()["citations"]


@pytest.mark.integration
async def test_the_conversation_can_be_reopened_with_its_citations(world: World) -> None:
    entry = MANIFEST["code_of_conduct.pdf"]
    first = await world.ask("handbook", entry["question"])
    conv = first.json()["conversation_id"]
    second = await world.ask("handbook", entry["question"], conversation_id=conv)
    assert second.status_code == 200 and second.json()["conversation_id"] == conv

    detail = await world.client.get(f"/v1/conversations/{conv}", headers=world.headers())

    assert detail.status_code == 200
    messages = detail.json()["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant"]
    assert messages[0]["content"] == entry["question"]
    assert messages[1]["content"] == first.json()["answer"]
    assert messages[1]["citations"] == first.json()["citations"]
    listing = await world.client.get(
        f"/v1/hubs/{world.hubs['handbook']}/conversations", headers=world.headers()
    )
    assert [c["id"] for c in listing.json()["items"]] == [conv]


@pytest.mark.integration
async def test_another_user_cannot_reopen_the_conversation(world: World) -> None:
    first = await world.ask("handbook", MANIFEST["hr_benefits_guide.pdf"]["question"])
    conv = first.json()["conversation_id"]

    stranger = await world.client.get(
        f"/v1/conversations/{conv}", headers=world.headers(user="stranger")
    )

    assert stranger.status_code == 404


@pytest.mark.integration
async def test_the_streamed_answer_ends_with_the_same_verified_citations(world: World) -> None:
    entry = MANIFEST["api_design_standards.docx"]
    resp = await world.ask("handbook", entry["question"], stream=True)

    events = [e for e in resp.text.split("\n\n") if e.startswith("event:")]
    final = next(e for e in events if e.startswith("event: final"))
    body = json.loads(final.split("data: ", 1)[1])
    assert body["refusal"] is False and body["citations"]
    assert all(f"[[chunk:{c['chunk_id']}]]" in body["answer"] for c in body["citations"])


# -- CLI, fake providers --------------------------------------------------------------------------


@pytest.fixture
def fake_cli_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in {
        "EMBEDDING_PROVIDER": "fake",
        "LLM_PROVIDER": "fake",
        "GUARD_LLM_PROVIDER": "fake",
        "RERANKER_PROVIDER": "fake",
        "GROUNDING_CHECK": "off",
        "GUARD_ENABLED": "false",
        "REFUSAL_MIN_VECTOR_SIMILARITY": "",
        "REFUSAL_MIN_SCORE": "",
    }.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.mark.integration
async def test_the_cli_ingests_a_sample_document_and_answers_with_a_citation(
    db_session: AsyncSession, fake_cli_env: None
) -> None:
    org = uuid4()
    await create_test_hub(db_session, org, "cli-hub")
    await db_session.commit()
    runner = CliRunner()
    entry = MANIFEST["hr_benefits_guide.pdf"]

    ingested = await asyncio.to_thread(
        runner.invoke,
        cli_app,
        ["ingest", str(SAMPLE / entry["source"]), "--hub", "cli-hub", "--org-id", str(org)],
    )
    assert ingested.exit_code == 0, ingested.output

    asked = await asyncio.to_thread(
        runner.invoke,
        cli_app,
        ["ask", entry["question"], "--hub", "cli-hub", "--org-id", str(org), "--json"],
    )
    assert asked.exit_code == 0, asked.output
    body = json.loads(asked.output[asked.output.index("{") :])
    assert body["refusal"] is False and body["citations"]
    chunk_id = UUID(body["citations"][0]["chunk_id"])
    db_session.expire_all()
    stored = (
        await db_session.execute(select(ChunkModel.text).where(ChunkModel.id == chunk_id))
    ).scalar_one()
    assert stored.startswith(body["citations"][0]["snippet"])


@pytest.mark.integration
async def test_the_cli_refuses_when_the_caller_lacks_the_acl_tag(
    db_session: AsyncSession, fake_cli_env: None
) -> None:
    org = uuid4()
    await create_test_hub(db_session, org, "cli-secret")
    await db_session.commit()
    runner = CliRunner()
    entry = MANIFEST[RESTRICTED_SOURCE]
    await asyncio.to_thread(
        runner.invoke,
        cli_app,
        [
            "ingest",
            str(SAMPLE / entry["source"]),
            "--hub",
            "cli-secret",
            "--org-id",
            str(org),
            "--acl-tag",
            RESTRICTED_TAG,
        ],
    )

    plain = await asyncio.to_thread(
        runner.invoke,
        cli_app,
        ["ask", entry["question"], "--hub", "cli-secret", "--org-id", str(org), "--json"],
    )

    assert plain.exit_code == 0, plain.output
    body = json.loads(plain.output[plain.output.index("{") :])
    assert body["refusal"] is True and body["citations"] == []


# -- live local models (opt-in) --------------------------------------------------------------------


def ollama_up() -> bool:
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2):
            return True
    except OSError:
        return False


@pytest.mark.live
@pytest.mark.integration
async def test_live_local_models_answer_a_sample_question_with_a_verified_citation(
    db_session: AsyncSession,
) -> None:
    """Real embedder, reranker and Ollama model: the planted fact comes back cited and verified.

    Opt-in (``-m live``); skipped when Ollama is not running. Takes about a minute on CPU.
    """
    if not ollama_up():
        pytest.skip("Ollama is not reachable at http://localhost:11434")
    from kb.llm.factory import build_embedder, build_llm, build_reranker

    live = Settings(
        _env_file=None,
        DATABASE_URL="postgresql+psycopg://kb:kb@localhost:5433/kb",
        REDIS_URL="redis://localhost:6379/0",
        JWT_SECRET=SECRET,
        JWT_ISSUER="kb-api",
        JWT_AUDIENCE="kb-client",
        EMBEDDING_PROVIDER="sentence-transformers",
        EMBEDDING_MODEL="BAAI/bge-base-en-v1.5",
        EMBEDDING_DIM=768,
        EMBEDDING_QUERY_PREFIX="Represent this sentence for searching relevant passages: ",
        LLM_PROVIDER="ollama",
        LLM_MODEL="llama3.2:3b",
        RERANKER_PROVIDER="bm25",
        APP_ENV="test",
        GUARD_ENABLED=False,
        GROUNDING_CHECK="off",
        OLLAMA_NUM_CTX=8192,
        QUERY_TIMEOUT_SECONDS=240,
        OLLAMA_TIMEOUT_SECONDS=240,
    )
    org = uuid4()
    hub = await create_test_hub(db_session, org, "live-hub")
    await db_session.commit()
    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    embedder = build_embedder(live)
    entry = MANIFEST["hr_benefits_guide.pdf"]
    await IngestionPipeline(embedder=embedder, session_factory=sf).ingest_file(
        SAMPLE / entry["source"],
        IngestRequest(org_id=org, hub_name="live-hub", scope=DocumentScope.HUB, acl_tags=[]),
    )
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    app = create_app(
        live,
        session_factory=sf,
        redis_client=redis_client,
        embedder=embedder,
        reranker=build_reranker(live),
        llm=build_llm(live),
    )
    token = issue_hs256_token(
        settings=live, user_id="live-1", org_id=org, hubs=[hub.id], roles=["reader"]
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
            timeout=300,
        ) as client:
            resp = await client.post(
                f"/v1/hubs/{hub.id}/query",
                json={"question": entry["question"]},
                headers={"Authorization": f"Bearer {token}"},
            )
    finally:
        await redis_client.aclose()

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["refusal"] is False and body["citations"]
    stored = (
        await db_session.execute(
            select(ChunkModel.text).where(ChunkModel.id == UUID(body["citations"][0]["chunk_id"]))
        )
    ).scalar_one()
    assert stored.startswith(body["citations"][0]["snippet"])
    assert "85%" in " ".join(c["snippet"] for c in body["citations"])
