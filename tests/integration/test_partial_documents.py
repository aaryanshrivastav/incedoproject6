"""A PDF cut short by the page cap is stored and reported as partial (audit M6, N19)."""

from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest
import redis.asyncio as aioredis
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.api.app import create_app
from kb.api.auth import issue_hs256_token
from kb.config import Settings
from kb.db.models import DocumentModel
from kb.ingestion.parsers import registry
from kb.ingestion.parsers.pdf import PDFParser
from kb.llm.fakes import FakeEmbedder, FakeLLM, FakeReranker
from tests.integration.helpers import create_test_hub

pytestmark = pytest.mark.integration


def _pdf(path: Path, pages: int) -> bytes:
    styles = getSampleStyleSheet()
    story: list[Any] = []
    for n in range(pages):
        story += [Paragraph(f"Page {n + 1} has some policy text about leave.", styles["Normal"])]
        story += [PageBreak()]
    SimpleDocTemplate(str(path), pagesize=letter).build(story[:-1])
    return path.read_bytes()


async def test_page_cap_partial_flag_reaches_upload_and_listing_and_html_has_none(
    db_session: AsyncSession, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(registry, "PDFParser", lambda: PDFParser(ocr_char_threshold=5, max_pages=2))
    settings = Settings(
        DATABASE_URL="postgresql+psycopg://kb:kb@localhost:5433/kb",
        REDIS_URL="redis://localhost:6379/0",
        JWT_SECRET="test-secret-key-minimum-32-chars-long",
        EMBEDDING_DIM=768,
        APP_ENV="test",
    )
    org = uuid4()
    hub = await create_test_hub(db_session, org, "partial")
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
    url = f"/v1/hubs/{hub.id}/documents"

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="http://t"
        ) as client:
            up = await client.post(
                url,
                files={"file": ("long.pdf", _pdf(tmp_path / "long.pdf", 5), "application/pdf")},
                headers=headers,
            )
            assert up.status_code == 201, up.text
            assert (up.json()["pages_total"], up.json()["pages_ingested"]) == (5, 2)

            html = await client.post(
                url,
                files={
                    "file": ("a.html", b"<html><body><p>hello world</p></body></html>", "text/html")
                },
                headers=headers,
            )
            assert html.status_code == 201
            assert html.json()["pages_total"] is None

            items = {
                i["source_name"]: i
                for i in (await client.get(url, headers=headers)).json()["items"]
            }
            assert (items["long.pdf"]["pages_total"], items["long.pdf"]["pages_ingested"]) == (5, 2)
            assert "pages_total" not in items["a.html"]  # unknown, so not invented
    finally:
        await redis_client.aclose()

    rows = (
        await db_session.execute(select(DocumentModel).where(DocumentModel.org_id == org))
    ).scalars()
    by_title = {d.source_uri.rsplit("/", 1)[-1]: d for d in rows}
    assert by_title["a.html"].pages_total is None
