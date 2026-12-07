"""The corpus epoch rises with every change to what a user may see, and only on commit (D-152)."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.db.epoch import bump_epoch, current_epoch
from kb.db.repositories import (
    ChunkRepository,
    DocumentRepository,
    HubRepository,
    purge_guest_workspaces,
)
from kb.domain.models import NewChunk
from tests.integration.helpers import make_deterministic_embedding

pytestmark = pytest.mark.integration


@pytest_asyncio.fixture
async def sf(db_session: AsyncSession) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    yield async_sessionmaker(bind=db_session.bind, expire_on_commit=False)


async def epoch_of(sf: async_sessionmaker[AsyncSession], org: UUID) -> int:
    async with sf() as s:
        return await current_epoch(s, org)


def chunk(text: str = "Employees accrue twenty vacation days.") -> NewChunk:
    return NewChunk(
        ordinal=0,
        text=text,
        page=None,
        section=None,
        token_count=6,
        content_hash=f"h-{uuid4()}",
        embedding=make_deterministic_embedding(text, 768),
        metadata={},
    )


async def new_doc(sf: async_sessionmaker[AsyncSession], org: UUID) -> UUID:
    async with sf() as s:
        doc = await DocumentRepository(s).create(org, f"file:///{uuid4()}.txt", "t", "hash")
        await s.commit()
        return doc.id


async def test_an_org_that_never_changed_is_at_epoch_zero(
    sf: async_sessionmaker[AsyncSession],
) -> None:
    assert await epoch_of(sf, uuid4()) == 0


async def test_bump_epoch_counts_up_by_one_per_call(sf: async_sessionmaker[AsyncSession]) -> None:
    org = uuid4()
    async with sf() as s:
        assert await bump_epoch(s, org) == 1
        assert await bump_epoch(s, org) == 2
        await s.commit()
    assert await epoch_of(sf, org) == 2


async def test_each_kind_of_document_change_raises_the_epoch(
    sf: async_sessionmaker[AsyncSession],
) -> None:
    org = uuid4()
    seen = [await epoch_of(sf, org)]

    async def step(label: str, action: object) -> None:
        async with sf() as s:
            await action(s)  # type: ignore[operator]
            await s.commit()
        seen.append(await epoch_of(sf, org))
        assert seen[-1] > seen[-2], f"{label} did not raise the epoch"

    holder: dict[str, UUID] = {}

    async def create(s: AsyncSession) -> None:
        doc = await DocumentRepository(s).create(org, f"file:///{uuid4()}.txt", "t", "h")
        holder["doc"] = doc.id
        holder["hub"] = (await HubRepository(s).get_or_create(org, "hub")).id

    await step("new document version", create)
    await step("hub link", lambda s: DocumentRepository(s).add_to_hub(holder["doc"], holder["hub"]))
    await step("chunks added", lambda s: ChunkRepository(s).add_many(holder["doc"], [chunk()]))
    await step(
        "acl tags", lambda s: DocumentRepository(s).update_metadata(holder["doc"], acl_tags=["hr"])
    )
    await step(
        "scope", lambda s: DocumentRepository(s).update_metadata(holder["doc"], scope="global")
    )
    await step(
        "chunk deactivation", lambda s: ChunkRepository(s).deactivate_for_document(holder["doc"])
    )
    await step("supersession", lambda s: DocumentRepository(s).mark_superseded(holder["doc"]))
    await step("soft delete", lambda s: DocumentRepository(s).soft_delete(holder["doc"]))


async def test_a_rolled_back_change_does_not_raise_the_epoch(
    sf: async_sessionmaker[AsyncSession],
) -> None:
    org = uuid4()
    doc_id = await new_doc(sf, org)
    before = await epoch_of(sf, org)

    async with sf() as s:
        await DocumentRepository(s).update_metadata(doc_id, acl_tags=["secret"])
        await DocumentRepository(s).soft_delete(doc_id)
        await s.rollback()

    assert await epoch_of(sf, org) == before


async def test_a_change_in_one_org_leaves_every_other_org_alone(
    sf: async_sessionmaker[AsyncSession],
) -> None:
    org_a, org_b = uuid4(), uuid4()
    await new_doc(sf, org_b)
    b_before = await epoch_of(sf, org_b)

    await new_doc(sf, org_a)

    assert await epoch_of(sf, org_a) >= 1
    assert await epoch_of(sf, org_b) == b_before


async def test_a_failed_ingestion_record_is_not_a_corpus_change(
    sf: async_sessionmaker[AsyncSession],
) -> None:
    """A 'failed' document is never retrievable, so recording one does not need a bump."""
    org = uuid4()
    async with sf() as s:
        await DocumentRepository(s).record_failure(org, "file:///x", "x", "hub", [], "bad")
        await s.commit()
    assert await epoch_of(sf, org) == 0


async def test_guest_purge_bumps_the_epoch_of_each_purged_org(
    sf: async_sessionmaker[AsyncSession],
) -> None:
    from kb.db.models import UserModel

    org = uuid4()
    async with sf() as s:
        s.add(UserModel(user_id=f"guest:{uuid4()}", org_id=org, is_guest=True))
        await s.commit()
    await new_doc(sf, org)
    before = await epoch_of(sf, org)

    async with sf() as s:
        orgs, _hubs, _docs = await purge_guest_workspaces(s, datetime.now(UTC))
        await s.commit()

    assert orgs >= 1
    assert await epoch_of(sf, org) > before
