"""`kb docs delete-all` clears a corpus by soft delete before an embedding-model change (D-178)."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from typer.testing import CliRunner

from kb.cli import app as cli_app
from kb.config import get_settings
from kb.db.epoch import current_epoch
from kb.db.models import ChunkModel, DocumentModel
from kb.db.repositories import ChunkRepository, DocumentRepository, soft_delete_all_documents
from kb.domain.models import NewChunk
from tests.integration.helpers import make_deterministic_embedding

pytestmark = pytest.mark.integration


@pytest_asyncio.fixture
async def sf(db_session: AsyncSession) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    yield async_sessionmaker(bind=db_session.bind, expire_on_commit=False)


async def _doc_with_chunk(sf: async_sessionmaker[AsyncSession], org: UUID) -> UUID:
    text = f"Policy text {uuid4()}"
    async with sf() as s:
        doc = await DocumentRepository(s).create(org, f"file:///{uuid4()}.txt", "t", "hash")
        await ChunkRepository(s).add_many(
            doc.id,
            [
                NewChunk(
                    ordinal=0,
                    text=text,
                    page=None,
                    section=None,
                    token_count=3,
                    content_hash=f"h-{uuid4()}",
                    embedding=make_deterministic_embedding(text, 768),
                    metadata={"embedding_model": "BAAI/bge-base-en-v1.5"},
                )
            ],
        )
        await s.commit()
        return doc.id


async def _failed_doc(sf: async_sessionmaker[AsyncSession], org: UUID) -> UUID:
    async with sf() as s:
        doc = await DocumentRepository(s).record_failure(
            org, f"file:///{uuid4()}.pdf", "bad", "hub", None, "parse_error"
        )
        await s.commit()
        return doc.id


async def _state(sf: async_sessionmaker[AsyncSession], doc_id: UUID) -> tuple[str, list[bool]]:
    async with sf() as s:
        status = (
            await s.execute(select(DocumentModel.status).where(DocumentModel.id == doc_id))
        ).scalar_one()
        active = (
            (await s.execute(select(ChunkModel.is_active).where(ChunkModel.document_id == doc_id)))
            .scalars()
            .all()
        )
        return status, list(active)


async def test_a_dry_run_counts_per_org_and_changes_nothing(
    sf: async_sessionmaker[AsyncSession],
) -> None:
    org_a, org_b = uuid4(), uuid4()
    doc = await _doc_with_chunk(sf, org_a)
    await _doc_with_chunk(sf, org_a)
    await _failed_doc(sf, org_b)
    epoch_before = await _epoch(sf, org_a)

    async with sf() as s:
        counts = await soft_delete_all_documents(s, dry_run=True)
        await s.commit()

    assert counts[org_a] == 2 and counts[org_b] == 1
    assert await _state(sf, doc) == ("active", [True])
    assert await _epoch(sf, org_a) == epoch_before


async def test_apply_supersedes_documents_deactivates_chunks_and_bumps_the_epoch(
    sf: async_sessionmaker[AsyncSession],
) -> None:
    org = uuid4()
    doc = await _doc_with_chunk(sf, org)
    failed = await _failed_doc(sf, org)
    epoch_before = await _epoch(sf, org)

    async with sf() as s:
        counts = await soft_delete_all_documents(s, org_id=org)
        await s.commit()

    assert counts == {org: 2}
    assert await _state(sf, doc) == ("superseded", [False])
    assert (await _state(sf, failed))[0] == "superseded"
    assert await _epoch(sf, org) > epoch_before
    async with sf() as s:
        again = await soft_delete_all_documents(s, org_id=org, dry_run=True)
    assert again == {}


async def test_an_org_filter_leaves_every_other_org_untouched(
    sf: async_sessionmaker[AsyncSession],
) -> None:
    target, other = uuid4(), uuid4()
    await _doc_with_chunk(sf, target)
    kept = await _doc_with_chunk(sf, other)

    async with sf() as s:
        counts = await soft_delete_all_documents(s, org_id=target)
        await s.commit()

    assert set(counts) == {target}
    assert await _state(sf, kept) == ("active", [True])


async def test_cli_is_a_dry_run_by_default_and_confirmation_can_abort(
    sf: async_sessionmaker[AsyncSession],
) -> None:
    org = uuid4()
    doc = await _doc_with_chunk(sf, org)
    get_settings.cache_clear()
    runner = CliRunner()

    async def invoke(*args: str, input: str | None = None) -> Any:
        return await asyncio.to_thread(
            runner.invoke, cli_app, ["docs", "delete-all", "--org-id", str(org), *args], input=input
        )

    dry = await invoke()
    assert dry.exit_code == 0 and "Would delete 1 document(s)" in dry.output
    assert await _state(sf, doc) == ("active", [True])

    declined = await invoke("--apply", input="n\n")
    assert declined.exit_code != 0
    assert await _state(sf, doc) == ("active", [True])

    confirmed = await invoke("--apply", "--yes")
    assert confirmed.exit_code == 0 and "Deleted 1 document(s) in 1 org(s)" in confirmed.output
    assert await _state(sf, doc) == ("superseded", [False])


async def _epoch(sf: async_sessionmaker[AsyncSession], org: UUID) -> int:
    async with sf() as s:
        return await current_epoch(s, org)
