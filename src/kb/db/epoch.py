"""The per-org corpus epoch (D-152).

``bump_epoch`` is the single place that raises it. Call it inside the same database transaction
as any change that can alter what a user may see or read, so a rollback leaves the epoch alone
and a commit publishes change and bump together. ``current_epoch`` reads it for the answer
cache key; it is read from the database on every request, never from Redis.
"""

from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from kb.db.models import CorpusEpochModel, DocumentModel


async def bump_epoch(session: AsyncSession, org_id: UUID) -> int:
    """Raise ``org_id``'s corpus epoch by one in the caller's transaction and return it.

    The upsert takes a row lock held until the caller commits, so two concurrent changes in one
    org serialise on it. Never commits or flushes the caller's other work.
    """
    stmt = (
        pg_insert(CorpusEpochModel)
        .values(org_id=org_id, epoch=1)
        .on_conflict_do_update(
            index_elements=[CorpusEpochModel.org_id],
            set_={"epoch": CorpusEpochModel.epoch + 1, "updated_at": func.now()},
        )
        .returning(CorpusEpochModel.epoch)
    )
    return int((await session.execute(stmt)).scalar_one())


async def bump_epoch_for_document(session: AsyncSession, document_id: UUID) -> None:
    """Bump the epoch of the org that owns ``document_id`` (no-op if the document is missing)."""
    org_id = (
        await session.execute(select(DocumentModel.org_id).where(DocumentModel.id == document_id))
    ).scalar_one_or_none()
    if org_id is not None:
        await bump_epoch(session, org_id)


async def current_epoch(session: AsyncSession, org_id: UUID) -> int:
    """The org's committed corpus epoch; 0 when it has never changed."""
    value = (
        await session.execute(
            select(CorpusEpochModel.epoch).where(CorpusEpochModel.org_id == org_id)
        )
    ).scalar_one_or_none()
    return int(value) if value is not None else 0
