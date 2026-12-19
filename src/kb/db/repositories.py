"""Asynchronous repositories for database entity management."""

from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from sqlalchemy import Select, delete, func, select, tuple_, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from kb.db.epoch import bump_epoch, bump_epoch_for_document
from kb.db.models import (
    SECTION_MAX_LEN,
    TITLE_MAX_LEN,
    ChunkModel,
    ConversationModel,
    DocumentModel,
    FeedbackModel,
    HubDocumentModel,
    HubModel,
    MessageModel,
    UserModel,
)
from kb.domain.models import NewChunk


def clip_text(value: str, limit: int) -> str:
    """Shorten ``value`` to at most ``limit`` characters, ending in an ellipsis when cut."""
    return value if len(value) <= limit else value[: limit - 1] + "…"


GUEST_HUB_NAME = "Guest"
"""Name of the single hub created for an anonymous guest session; it marks guest orgs."""


class HubRepository:
    """Repository managing hub entities."""

    def __init__(self, session: AsyncSession) -> None:
        """Initialize repository with an active asynchronous session."""
        self.session = session

    async def get_by_name(self, org_id: UUID, name: str) -> HubModel | None:
        """Retrieve an existing hub by name within an org, returning None if not found."""
        stmt = select(HubModel).where(HubModel.org_id == org_id, HubModel.name == name)
        res = await self.session.execute(stmt)
        return res.scalar_one_or_none()

    async def list_ids_for_org(self, org_id: UUID) -> list[UUID]:
        """Return every hub id in an org, oldest first."""
        stmt = select(HubModel.id).where(HubModel.org_id == org_id).order_by(HubModel.created_at)
        return list((await self.session.execute(stmt)).scalars().all())

    async def get_or_create(self, org_id: UUID, name: str) -> HubModel:
        """Retrieve an existing hub by name within an org or create a new one."""
        stmt = select(HubModel).where(HubModel.org_id == org_id, HubModel.name == name)
        res = await self.session.execute(stmt)
        hub = res.scalar_one_or_none()
        if hub is None:
            hub = HubModel(org_id=org_id, name=name)
            self.session.add(hub)
            await self.session.flush()
        return hub


class UserRepository:
    """Sign-in bookkeeping (audit H1); never used for authorization, the JWT is the identity."""

    def __init__(self, session: AsyncSession) -> None:
        """Initialize repository with an active asynchronous session."""
        self.session = session

    async def record_sign_in(self, user_id: str, org_id: UUID, *, is_guest: bool) -> None:
        """Insert the user, or refresh ``last_sign_in_at`` if the row exists (idempotent).

        ``is_guest`` and ``org_id`` are written only on first insert; a repeat sign-in never
        changes them, so signing in with Google twice leaves exactly one row. The caller owns
        the transaction.
        """
        stmt = (
            pg_insert(UserModel)
            .values(user_id=user_id, org_id=org_id, is_guest=is_guest)
            .on_conflict_do_update(
                index_elements=[UserModel.user_id],
                set_={"last_sign_in_at": func.now()},
            )
        )
        await self.session.execute(stmt)


def _purgeable_guest_orgs(older_than: datetime, protected_orgs: frozenset[UUID]) -> Select[Any]:
    """Orgs that hold a guest row, no non-guest row, are not protected and are past retention."""
    non_guest = select(UserModel.org_id).where(UserModel.is_guest.is_(False)).scalar_subquery()
    stmt = (
        select(UserModel.org_id)
        .where(UserModel.is_guest.is_(True), UserModel.org_id.not_in(non_guest))
        .group_by(UserModel.org_id)
        .having(func.min(UserModel.created_at) < older_than)
    )
    if protected_orgs:
        stmt = stmt.where(UserModel.org_id.not_in(protected_orgs))
    return stmt


async def purge_guest_workspaces(
    session: AsyncSession,
    older_than: datetime,
    *,
    protected_orgs: frozenset[UUID] = frozenset(),
    dry_run: bool = False,
) -> tuple[int, int, int]:
    """Delete guest workspaces created before ``older_than``.

    An org is purgeable only if the ``users`` table has a guest row for it, has no non-guest
    row for it, and it is not in ``protected_orgs`` (pass the default and shared org ids). A hub
    that merely happens to be named "Guest" no longer marks an org. Documents (and their chunks,
    via cascade), hubs (and their conversations, messages and feedback, via cascade) and the
    org's user rows are deleted. The caller owns the transaction.

    Returns:
        ``(orgs, hubs, documents)`` affected; counts only, nothing is deleted on ``dry_run``.
    """
    org_ids = list(
        (await session.execute(_purgeable_guest_orgs(older_than, protected_orgs))).scalars()
    )
    if not org_ids:
        return 0, 0, 0

    doc_count = (
        await session.execute(
            select(func.count()).select_from(DocumentModel).where(DocumentModel.org_id.in_(org_ids))
        )
    ).scalar_one()
    hub_count = (
        await session.execute(
            select(func.count()).select_from(HubModel).where(HubModel.org_id.in_(org_ids))
        )
    ).scalar_one()
    if not dry_run:
        for org_id in org_ids:
            await bump_epoch(session, org_id)
        await session.execute(delete(DocumentModel).where(DocumentModel.org_id.in_(org_ids)))
        await session.execute(delete(HubModel).where(HubModel.org_id.in_(org_ids)))
        await session.execute(delete(UserModel).where(UserModel.org_id.in_(org_ids)))
    return len(org_ids), int(hub_count), int(doc_count)


async def backfill_guest_users(
    session: AsyncSession, *, protected_orgs: frozenset[UUID] = frozenset(), dry_run: bool = False
) -> int:
    """Record a guest row for each existing guest org that has no ``users`` row yet.

    Guest sign-in did not write ``users`` before migration 005, so existing guest orgs are
    found by their single hub named ``GUEST_HUB_NAME``. Each gets one row
    ``backfill:<org_id>`` with ``is_guest`` true and the hub's creation time, so retention is
    measured from when the workspace was made. Protected orgs and orgs that already have any
    user row are skipped. Returns the number of orgs (that would be) recorded.
    """
    known = select(UserModel.org_id).scalar_subquery()
    stmt = select(HubModel.org_id, func.min(HubModel.created_at)).where(
        HubModel.name == GUEST_HUB_NAME, HubModel.org_id.not_in(known)
    )
    if protected_orgs:
        stmt = stmt.where(HubModel.org_id.not_in(protected_orgs))
    rows = (await session.execute(stmt.group_by(HubModel.org_id))).all()
    if not dry_run:
        for org_id, created_at in rows:
            session.add(
                UserModel(
                    user_id=f"backfill:{org_id}",
                    org_id=org_id,
                    is_guest=True,
                    created_at=created_at,
                )
            )
        await session.flush()
    return len(rows)


async def soft_delete_all_documents(
    session: AsyncSession, *, org_id: UUID | None = None, dry_run: bool = False
) -> dict[UUID, int]:
    """Soft-delete every active or failed document, in one org or in all of them (D-178).

    Used to clear a corpus before its embedding model changes: retrieval does not filter by
    embedding model, so old and new vectors must never be searched together. Each document goes
    through ``DocumentRepository.soft_delete`` (D-057): superseded, chunks inactive, the org's
    corpus epoch bumped. Rows stay, so the change can be undone and stored conversations keep
    their citations. Returns the number of documents (that would be) deleted per org.
    """
    stmt = select(DocumentModel.id, DocumentModel.org_id).where(
        DocumentModel.status.in_(("active", "failed"))
    )
    if org_id is not None:
        stmt = stmt.where(DocumentModel.org_id == org_id)
    rows = (await session.execute(stmt.order_by(DocumentModel.org_id, DocumentModel.id))).all()
    counts: dict[UUID, int] = {}
    for _doc_id, doc_org in rows:
        counts[doc_org] = counts.get(doc_org, 0) + 1
    if not dry_run:
        repo = DocumentRepository(session)
        for doc_id, _doc_org in rows:
            await repo.soft_delete(doc_id)
    return counts


class DocumentRepository:
    """Repository managing document entities, versions, and hub membership."""

    def __init__(self, session: AsyncSession) -> None:
        """Initialize repository with an active asynchronous session."""
        self.session = session

    async def get_active_by_source(self, org_id: UUID, source_uri: str) -> DocumentModel | None:
        """Retrieve the currently active document for a source URI."""
        stmt = select(DocumentModel).where(
            DocumentModel.org_id == org_id,
            DocumentModel.source_uri == source_uri,
            DocumentModel.status == "active",
        )
        res = await self.session.execute(stmt)
        return res.scalar_one_or_none()

    async def next_version(self, org_id: UUID, source_uri: str) -> int:
        """Calculate the next integer version for a document source across all statuses."""
        stmt = select(func.coalesce(func.max(DocumentModel.version), 0)).where(
            DocumentModel.org_id == org_id,
            DocumentModel.source_uri == source_uri,
        )
        res = await self.session.execute(stmt)
        max_version = res.scalar_one()
        return int(max_version) + 1

    async def create(
        self,
        org_id: UUID,
        source_uri: str,
        title: str,
        content_hash: str,
        scope: str = "hub",
        acl_tags: list[str] | None = None,
        version: int = 1,
        owner_hub_id: UUID | None = None,
        pages_total: int | None = None,
        pages_ingested: int | None = None,
        size_bytes: int | None = None,
    ) -> DocumentModel:
        """Insert and return a new active document version."""
        doc = DocumentModel(
            org_id=org_id,
            source_uri=source_uri,
            title=clip_text(title, TITLE_MAX_LEN),
            content_hash=content_hash,
            version=version,
            status="active",
            scope=scope,
            acl_tags=acl_tags or [],
            owner_hub_id=owner_hub_id,
            pages_total=pages_total,
            pages_ingested=pages_ingested,
            size_bytes=size_bytes,
        )
        self.session.add(doc)
        await self.session.flush()
        await bump_epoch(self.session, org_id)
        return doc

    async def mark_superseded(self, document_id: UUID) -> None:
        """Mark a document version as superseded."""
        stmt = (
            update(DocumentModel).where(DocumentModel.id == document_id).values(status="superseded")
        )
        await self.session.execute(stmt)
        await self.session.flush()
        await bump_epoch_for_document(self.session, document_id)

    async def soft_delete(self, document_id: UUID) -> None:
        """Remove a document from retrieval without deleting any rows.

        The document becomes ``superseded`` and its chunks inactive, so the SQL access filter
        (I1) excludes it from every query. Rows stay, so stored conversations that cited its
        chunks keep their history, and re-uploading the same source creates a new version.
        """
        await self.mark_superseded(document_id)
        await self.session.execute(
            update(ChunkModel).where(ChunkModel.document_id == document_id).values(is_active=False)
        )
        await self.session.flush()
        await bump_epoch_for_document(self.session, document_id)

    async def record_failure(
        self,
        org_id: UUID,
        source_uri: str,
        title: str,
        scope: str,
        acl_tags: list[str] | None,
        reason: str,
    ) -> DocumentModel:
        """Record a failed ingestion attempt as a failed document version."""
        version = await self.next_version(org_id, source_uri)
        doc = DocumentModel(
            org_id=org_id,
            source_uri=source_uri,
            title=clip_text(title, TITLE_MAX_LEN),
            content_hash="",
            version=version,
            status="failed",
            failure_reason=reason,
            scope=scope,
            acl_tags=acl_tags or [],
        )
        self.session.add(doc)
        await self.session.flush()
        return doc

    async def update_metadata(
        self,
        document_id: UUID,
        scope: str | None = None,
        acl_tags: list[str] | None = None,
    ) -> DocumentModel:
        """Update scope and/or ACL tags for an existing document."""
        values: dict[str, Any] = {}
        if scope is not None:
            values["scope"] = scope
        if acl_tags is not None:
            values["acl_tags"] = acl_tags

        if values:
            stmt = (
                update(DocumentModel)
                .where(DocumentModel.id == document_id)
                .values(**values)
                .returning(DocumentModel)
            )
            res = await self.session.execute(stmt)
            await self.session.flush()
            updated = res.scalar_one()
            await bump_epoch(self.session, updated.org_id)
            return updated

        select_stmt = select(DocumentModel).where(DocumentModel.id == document_id)
        select_res = await self.session.execute(select_stmt)
        return select_res.scalar_one()

    async def add_to_hub(self, document_id: UUID, hub_id: UUID) -> None:
        """Associate a document with a hub in hub_documents if not already associated."""
        stmt = select(HubDocumentModel).where(
            HubDocumentModel.hub_id == hub_id,
            HubDocumentModel.document_id == document_id,
        )
        res = await self.session.execute(stmt)
        if res.scalar_one_or_none() is None:
            hd = HubDocumentModel(hub_id=hub_id, document_id=document_id)
            self.session.add(hd)
            await self.session.flush()
            await bump_epoch_for_document(self.session, document_id)

    async def list(
        self,
        org_id: UUID,
        hub_id: UUID | None = None,
        status: str | None = None,
    ) -> list[DocumentModel]:
        """List documents matching org, optional hub, and optional status."""
        stmt = select(DocumentModel).where(DocumentModel.org_id == org_id)
        if status is not None:
            stmt = stmt.where(DocumentModel.status == status)
        if hub_id is not None:
            stmt = stmt.join(
                HubDocumentModel,
                HubDocumentModel.document_id == DocumentModel.id,
            ).where(HubDocumentModel.hub_id == hub_id)

        res = await self.session.execute(stmt.order_by(DocumentModel.created_at.desc()))
        return list(res.scalars().all())


class ChunkRepository:
    """Repository managing document text chunks and vector embeddings."""

    def __init__(self, session: AsyncSession) -> None:
        """Initialize repository with an active asynchronous session."""
        self.session = session

    async def add_many(self, document_id: UUID, chunks: list[NewChunk]) -> list[ChunkModel]:
        """Insert multiple chunk records for a document."""
        chunk_models: list[ChunkModel] = []
        for c in chunks:
            m = ChunkModel(
                document_id=document_id,
                ordinal=c.ordinal,
                text=c.text,
                page=c.page,
                section=clip_text(c.section, SECTION_MAX_LEN) if c.section else c.section,
                token_count=c.token_count,
                content_hash=c.content_hash,
                parent_chunk_id=c.parent_chunk_id,
                metadata_=c.metadata,
                is_active=True,
                embedding=c.embedding,
            )
            chunk_models.append(m)
            self.session.add(m)

        await self.session.flush()
        if chunk_models:
            await bump_epoch_for_document(self.session, document_id)
        return chunk_models

    async def deactivate_for_document(self, document_id: UUID) -> None:
        """Deactivate all active chunks associated with a document ID."""
        stmt = (
            update(ChunkModel).where(ChunkModel.document_id == document_id).values(is_active=False)
        )
        await self.session.execute(stmt)
        await self.session.flush()
        await bump_epoch_for_document(self.session, document_id)

    async def count(self, document_id: UUID, active_only: bool = True) -> int:
        """Count chunks for a given document."""
        stmt = select(func.count(ChunkModel.id)).where(ChunkModel.document_id == document_id)
        if active_only:
            stmt = stmt.where(ChunkModel.is_active.is_(True))
        res = await self.session.execute(stmt)
        return int(res.scalar_one())

    async def embeddings_by_hash(
        self,
        org_id: UUID,
        hashes: list[str],
        embedding_model: str,
    ) -> dict[str, list[float]]:
        """Retrieve cached embeddings for matching content hashes and embedding model."""
        if not hashes:
            return {}

        stmt = (
            select(ChunkModel.content_hash, ChunkModel.embedding)
            .join(DocumentModel, DocumentModel.id == ChunkModel.document_id)
            .where(
                DocumentModel.org_id == org_id,
                ChunkModel.content_hash.in_(hashes),
                ChunkModel.metadata_["embedding_model"].astext == embedding_model,
            )
        )
        res = await self.session.execute(stmt)
        results: dict[str, list[float]] = {}
        for row in res.all():
            content_hash = str(row[0])
            raw_embedding = row[1]
            results[content_hash] = [float(x) for x in raw_embedding]
        return results


class ConversationRepository:
    """Repository managing user- and hub-scoped conversations and messages."""

    def __init__(self, session: AsyncSession) -> None:
        """Initialize repository with an active asynchronous session."""
        self.session = session

    async def create(
        self,
        hub_id: UUID,
        user_id: str,
        title: str | None = None,
        *,
        conversation_id: UUID | None = None,
    ) -> ConversationModel:
        """Create and flush a new conversation.

        Args:
            hub_id: Hub the conversation belongs to.
            user_id: Owning user.
            title: Optional display title.
            conversation_id: Optional pre-generated ID, so a caller can report the ID before
                the row is written (the query endpoint writes the whole turn at the end).
        """
        now = datetime.now(UTC)
        id_kwargs = {"id": conversation_id} if conversation_id is not None else {}
        conv = ConversationModel(
            hub_id=hub_id,
            user_id=user_id,
            title=title,
            updated_at=now,
            **id_kwargs,
        )
        self.session.add(conv)
        await self.session.flush()
        return conv

    async def get_for_user(
        self,
        conversation_id: UUID,
        user_id: str,
        hub_id: UUID | None = None,
    ) -> ConversationModel | None:
        """Fetch a conversation owned by user_id (and optionally scoped to hub_id)."""
        stmt = select(ConversationModel).where(
            ConversationModel.id == conversation_id,
            ConversationModel.user_id == user_id,
        )
        if hub_id is not None:
            stmt = stmt.where(ConversationModel.hub_id == hub_id)
        res = await self.session.execute(stmt)
        return res.scalar_one_or_none()

    async def rename(self, conversation: ConversationModel, title: str) -> ConversationModel:
        """Set the display title and flush. ``updated_at`` is left alone so the list order holds."""
        conversation.title = title
        await self.session.flush()
        return conversation

    async def list_for_user(
        self,
        hub_id: UUID,
        user_id: str,
        *,
        limit: int = 25,
        cursor: tuple[datetime, UUID] | None = None,
    ) -> tuple[list[tuple[ConversationModel, int]], bool]:
        """List conversations for (hub_id, user_id) newest first with message counts."""
        stmt = (
            select(ConversationModel, func.count(MessageModel.id))
            .outerjoin(MessageModel, MessageModel.conversation_id == ConversationModel.id)
            .where(
                ConversationModel.hub_id == hub_id,
                ConversationModel.user_id == user_id,
            )
            .group_by(ConversationModel.id)
        )
        if cursor is not None:
            c_updated, c_id = cursor
            stmt = stmt.where(
                tuple_(ConversationModel.updated_at, ConversationModel.id) < tuple_(c_updated, c_id)
            )
        stmt = stmt.order_by(
            ConversationModel.updated_at.desc(),
            ConversationModel.id.desc(),
        ).limit(limit + 1)
        rows = list((await self.session.execute(stmt)).all())
        has_more = len(rows) > limit
        items = [(row[0], int(row[1])) for row in rows[:limit]]
        return items, has_more

    async def message_count(self, conversation_id: UUID) -> int:
        """Count total messages in a conversation."""
        stmt = select(func.count(MessageModel.id)).where(
            MessageModel.conversation_id == conversation_id
        )
        res = await self.session.execute(stmt)
        return int(res.scalar_one())

    async def recent_messages(self, conversation_id: UUID, n: int) -> list[MessageModel]:
        """Return the last n messages in chronological order (oldest to newest)."""
        if n <= 0:
            return []
        stmt = (
            select(MessageModel)
            .where(MessageModel.conversation_id == conversation_id)
            .order_by(MessageModel.created_at.desc(), MessageModel.id.desc())
            .limit(n)
        )
        rows = list((await self.session.execute(stmt)).scalars().all())
        rows.reverse()
        return rows

    async def all_messages(self, conversation_id: UUID) -> list[MessageModel]:
        """Return all messages in a conversation in chronological order."""
        stmt = (
            select(MessageModel)
            .where(MessageModel.conversation_id == conversation_id)
            .order_by(MessageModel.created_at.asc(), MessageModel.id.asc())
        )
        return list((await self.session.execute(stmt)).scalars().all())

    async def add_message(
        self,
        conversation_id: UUID,
        role: str,
        content: str,
        *,
        citations: dict[str, Any] | list[Any] | None = None,
        prompt_version: str | None = None,
        trace_id: str | None = None,
        meta: dict[str, Any] | None = None,
        created_at: datetime | None = None,
    ) -> MessageModel:
        """Insert a message and bump the parent conversation updated_at timestamp.

        ``created_at`` overrides the database default. The default is the transaction start
        time, so two messages written in one transaction would tie and lose their order;
        callers that write a question/answer pair together pass explicit, ordered times.
        """
        time_kwargs = {"created_at": created_at} if created_at is not None else {}
        msg = MessageModel(
            conversation_id=conversation_id,
            role=role,
            content=content,
            citations=citations,
            prompt_version=prompt_version,
            trace_id=trace_id,
            meta=meta or {},
            **time_kwargs,
        )
        self.session.add(msg)
        await self.session.execute(
            update(ConversationModel)
            .where(ConversationModel.id == conversation_id)
            .values(updated_at=datetime.now(UTC))
        )
        await self.session.flush()
        return msg


class FeedbackRepository:
    """Repository managing per-user message feedback upserts."""

    def __init__(self, session: AsyncSession) -> None:
        """Initialize repository with an active asynchronous session."""
        self.session = session

    async def upsert(
        self,
        message_id: UUID,
        user_id: str,
        rating: int,
        comment: str | None = None,
    ) -> FeedbackModel:
        """Insert or update user feedback for an assistant message."""
        stmt = (
            pg_insert(FeedbackModel)
            .values(
                message_id=message_id,
                user_id=user_id,
                rating=rating,
                comment=comment,
            )
            .on_conflict_do_update(
                constraint="uq_feedback_message_user",
                set_={
                    "rating": rating,
                    "comment": comment,
                },
            )
            .returning(FeedbackModel)
        )
        res = await self.session.execute(stmt)
        await self.session.flush()
        return res.scalar_one()
