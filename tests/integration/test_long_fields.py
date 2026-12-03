"""Over-long titles/sections are clipped; unstorable values fail cleanly, never a 500 (audit M3)."""

from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import httpx
import pytest
import redis.asyncio as aioredis
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.exc import DataError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.api.app import create_app
from kb.api.auth import issue_hs256_token
from kb.config import Settings
from kb.db.models import (
    SECTION_MAX_LEN,
    SOURCE_URI_MAX_LEN,
    TITLE_MAX_LEN,
    ChunkModel,
    DocumentModel,
)
from kb.db.repositories import clip_text
from kb.ingestion.pipeline import IngestionPipeline, IngestRequest, IngestStatus
from kb.llm.fakes import FakeEmbedder, FakeLLM, FakeReranker
from tests.integration.helpers import create_test_hub

pytestmark = pytest.mark.integration

_LONG_TITLE = "T" * 900
_LONG_HEADING = "H" * 700


def _html(tmp_path: Path) -> Path:
    path = tmp_path / "long.html"
    path.write_text(
        f"<html><head><title>{_LONG_TITLE}</title></head><body>"
        f"<h1>{_LONG_HEADING}</h1><p>Body text of the document.</p></body></html>",
        encoding="utf-8",
    )
    return path


def test_clip_text_keeps_short_values_and_marks_cuts() -> None:
    assert clip_text("short", 10) == "short"
    assert clip_text("x" * 10, 10) == "x" * 10
    clipped = clip_text("x" * 11, 10)
    assert len(clipped) == 10 and clipped.endswith("\u2026")


async def test_long_title_and_section_are_clipped_and_the_document_is_ingested(
    db_session: AsyncSession, tmp_path: Path
) -> None:
    org = uuid4()
    pipeline = IngestionPipeline(embedder=FakeEmbedder(dimension=768))

    result = await pipeline.ingest_file(_html(tmp_path), IngestRequest(org_id=org, hub_name="h"))

    assert result.status == IngestStatus.CREATED
    doc = (
        await db_session.execute(
            select(DocumentModel).where(DocumentModel.id == result.document_id)
        )
    ).scalar_one()
    assert len(doc.title) == TITLE_MAX_LEN and doc.title.endswith("\u2026")
    sections = (
        (
            await db_session.execute(
                select(ChunkModel.section).where(ChunkModel.document_id == doc.id)
            )
        )
        .scalars()
        .all()
    )
    assert sections and all(s is None or len(s) <= SECTION_MAX_LEN for s in sections)


async def test_source_uri_too_long_is_rejected_without_storing_anything(
    db_session: AsyncSession, tmp_path: Path
) -> None:
    org = uuid4()
    pipeline = IngestionPipeline(embedder=FakeEmbedder(dimension=768))
    request = IngestRequest(
        org_id=org, hub_name="h", source_uri_override="file:///" + "a" * SOURCE_URI_MAX_LEN
    )

    result = await pipeline.ingest_file(_html(tmp_path), request)

    assert result.status == IngestStatus.FAILED
    assert result.reason == "source_uri_too_long"
    assert result.document_id is None
    count = (
        await db_session.execute(select(DocumentModel).where(DocumentModel.org_id == org))
    ).all()
    assert count == []


def test_hub_name_longer_than_the_column_is_rejected_up_front() -> None:
    with pytest.raises(ValidationError):
        IngestRequest(org_id=uuid4(), hub_name="h" * 256)


async def test_a_database_data_error_becomes_a_failed_document(
    db_session: AsyncSession, tmp_path: Path
) -> None:
    org = uuid4()
    pipeline = IngestionPipeline(embedder=FakeEmbedder(dimension=768))
    boom = DataError("INSERT ...", {}, Exception("value too long"))

    with patch("kb.ingestion.pipeline.ChunkRepository.add_many", side_effect=boom):
        result = await pipeline.ingest_file(
            _html(tmp_path), IngestRequest(org_id=org, hub_name="h")
        )

    assert result.status == IngestStatus.FAILED
    assert result.reason is not None and result.reason.startswith("invalid_data")
    assert "INSERT" not in result.reason  # nothing from the database reaches the caller
    failed = (
        (await db_session.execute(select(DocumentModel).where(DocumentModel.org_id == org)))
        .scalars()
        .all()
    )
    assert [d.status for d in failed] == ["failed"]


async def test_upload_with_long_title_succeeds_and_data_errors_are_422_not_500(
    db_session: AsyncSession,
) -> None:
    settings = Settings(
        DATABASE_URL="postgresql+psycopg://kb:kb@localhost:5433/kb",
        REDIS_URL="redis://localhost:6379/0",
        JWT_SECRET="test-secret-key-minimum-32-chars-long",
        EMBEDDING_DIM=768,
        APP_ENV="test",
    )
    org = uuid4()
    hub = await create_test_hub(db_session, org, "up")
    await db_session.commit()
    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    app = create_app(
        settings,
        session_factory=sf,
        redis_client=redis_client,
        embedder=FakeEmbedder(dimension=768),
        llm=FakeLLM(),
        reranker=FakeReranker(),
    )
    token = issue_hs256_token(
        settings=settings, user_id="e", org_id=org, hubs=[hub.id], roles=["editor"]
    )
    headers = {"Authorization": f"Bearer {token}"}
    html = (
        f"<html><head><title>{_LONG_TITLE}</title></head><body>"
        f"<h1>{_LONG_HEADING}</h1><p>Body.</p></body></html>"
    ).encode()

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="http://t"
        ) as client:
            ok = await client.post(
                f"/v1/hubs/{hub.id}/documents",
                files={"file": ("long.html", html, "text/html")},
                headers=headers,
            )
            assert ok.status_code == 201

            boom = DataError("INSERT ...", {}, Exception("value too long"))
            with patch("kb.ingestion.pipeline.ChunkRepository.add_many", side_effect=boom):
                bad = await client.post(
                    f"/v1/hubs/{hub.id}/documents",
                    files={"file": ("other.html", html.replace(b"Body.", b"Other."), "text/html")},
                    headers=headers,
                )
            assert bad.status_code == 422
            assert bad.json()["error"]["code"] == "unprocessable_document"
            assert "INSERT" not in bad.text
    finally:
        await redis_client.aclose()


async def test_unexpected_parser_error_returns_reason_code_only_and_logs_class_name(
    db_session: AsyncSession, caplog: pytest.LogCaptureFixture
) -> None:
    """The 422 for a parser crash carries no exception text or path (audit L3, I4)."""
    settings = Settings(
        DATABASE_URL="postgresql+psycopg://kb:kb@localhost:5433/kb",
        REDIS_URL="redis://localhost:6379/0",
        JWT_SECRET="test-secret-key-minimum-32-chars-long",
        EMBEDDING_DIM=768,
        APP_ENV="test",
    )
    org = uuid4()
    hub = await create_test_hub(db_session, org, "leak")
    await db_session.commit()
    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    app = create_app(
        settings,
        session_factory=sf,
        redis_client=redis_client,
        embedder=FakeEmbedder(dimension=768),
        llm=FakeLLM(),
        reranker=FakeReranker(),
    )
    token = issue_hs256_token(
        settings=settings, user_id="e", org_id=org, hubs=[hub.id], roles=["editor"]
    )
    secret_path = r"C:\Users\someone\AppData\Local\Temp\tmpabc123.html"

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="http://t"
        ) as client:
            with (
                caplog.at_level("INFO"),
                patch(
                    "kb.ingestion.pipeline.get_parser",
                    side_effect=RuntimeError(f"cannot open {secret_path}"),
                ),
            ):
                resp = await client.post(
                    f"/v1/hubs/{hub.id}/documents",
                    files={"file": ("a.html", b"<html><body>x</body></html>", "text/html")},
                    headers={"Authorization": f"Bearer {token}"},
                )
    finally:
        await redis_client.aclose()

    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "unprocessable_document"
    assert resp.json()["error"]["message"] == "Document could not be processed: parse_error"
    assert "tmpabc123" not in resp.text
    assert "RuntimeError" in caplog.text
    assert "tmpabc123" not in caplog.text
