"""Seed a minimal corpus and print E2E test tokens (APP_ENV=test only)."""

import asyncio
import json
import sys
import tempfile
from pathlib import Path

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from kb.api.auth import issue_hs256_token
from kb.config import get_settings
from kb.db.models import ConversationModel
from kb.db.repositories import HubRepository
from kb.domain.models import DocumentScope
from kb.ingestion.pipeline import IngestionPipeline, IngestRequest
from kb.llm.factory import build_embedder


async def _seed() -> None:
    settings = get_settings()
    if settings.APP_ENV.strip().lower() != "test":
        raise SystemExit("scripts/seed_e2e.py can only run when APP_ENV=test.")

    engine = create_async_engine(settings.DATABASE_URL, echo=False, pool_pre_ping=True)
    sf = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)
    embedder = build_embedder(settings)

    try:
        async with sf() as session:
            await session.execute(
                delete(ConversationModel).where(
                    ConversationModel.user_id.in_(["e2e-reader", "e2e-admin"])
                )
            )
            hub = await HubRepository(session).get_or_create(settings.DEFAULT_ORG_ID, "default")
            await session.commit()
            hub_id = hub.id

        pipeline = IngestionPipeline(embedder=embedder, session_factory=sf)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            open_doc = tmp_path / "handbook.html"
            open_doc.write_text(
                "<html><body><h1>Employee Handbook</h1>"
                "<p>Full-time employees receive 16 weeks of paid parental leave.</p>"
                "</body></html>",
                encoding="utf-8",
            )
            await pipeline.ingest_file(
                open_doc,
                IngestRequest(
                    org_id=settings.DEFAULT_ORG_ID,
                    hub_name="default",
                    scope=DocumentScope.HUB,
                    acl_tags=[],
                    source_uri_override=f"upload://{hub_id}/handbook.html",
                ),
            )

            fin_doc = tmp_path / "finance_q4.html"
            fin_doc.write_text(
                "<html><body><h1>Q4 Finance</h1>"
                "<p>CONFIDENTIAL_FINANCE_BONUS_POOL_42M is reserved for executive review.</p>"
                "</body></html>",
                encoding="utf-8",
            )
            await pipeline.ingest_file(
                fin_doc,
                IngestRequest(
                    org_id=settings.DEFAULT_ORG_ID,
                    hub_name="default",
                    scope=DocumentScope.HUB,
                    acl_tags=["finance"],
                    source_uri_override=f"upload://{hub_id}/finance_q4.html",
                ),
            )

        reader_token = issue_hs256_token(
            settings=settings,
            user_id="e2e-reader",
            org_id=settings.DEFAULT_ORG_ID,
            hubs=[hub_id],
            tags=[],
            roles=["reader"],
        )
        admin_token = issue_hs256_token(
            settings=settings,
            user_id="e2e-admin",
            org_id=settings.DEFAULT_ORG_ID,
            hubs=[hub_id],
            tags=["finance"],
            roles=["admin"],
        )

        print(
            json.dumps(
                {
                    "org_id": str(settings.DEFAULT_ORG_ID),
                    "hub_id": str(hub_id),
                    "reader_token": reader_token,
                    "admin_token": admin_token,
                }
            )
        )
    finally:
        await engine.dispose()


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(_seed())
