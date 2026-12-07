"""Refresh the stored ``metadata["guard"]`` of active chunks in place (D-093).

Only the JSON metadata column is written: text, content hash, version, embedding and search
vector are never touched, so nothing is re-embedded and no document gets a new version (I5).
A dry run (the default) writes nothing. The report holds counts and document IDs, never text.
"""

import uuid
from dataclasses import dataclass, field

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.db.epoch import bump_epoch_for_document
from kb.db.models import ChunkModel, DocumentModel, HubDocumentModel, HubModel
from kb.guardrails.context_guard import guard_metadata, record_version
from kb.guardrails.injection import RuleSet, default_ruleset

DEFAULT_BATCH_SIZE = 200


@dataclass
class ScanReport:
    """Counts from one scan-corpus run."""

    applied: bool
    scanned: int = 0
    skipped: int = 0
    updated: int = 0
    flagged: dict[str, int] = field(default_factory=lambda: {"medium": 0, "high": 0})
    flagged_documents: set[uuid.UUID] = field(default_factory=set)


async def scan_corpus(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    apply: bool = False,
    hub_name: str | None = None,
    rescan_all: bool = False,
    drop_threshold: int = 80,
    flag_threshold: int = 40,
    batch_size: int = DEFAULT_BATCH_SIZE,
    ruleset: RuleSet | None = None,
) -> ScanReport:
    """Score every active chunk and store the result in its metadata.

    Args:
        session_factory: Database access.
        apply: Write the metadata. False only counts.
        hub_name: Limit to the documents of the hub with this name.
        rescan_all: Re-score chunks even when their stored record is from the current rules.
        drop_threshold: Score labelled ``high``.
        flag_threshold: Score labelled ``medium``.
        batch_size: Chunks per transaction.
        ruleset: Rules to use (defaults to the shipped set).
    """
    rules = ruleset or default_ruleset()
    report = ScanReport(applied=apply)
    last_id: uuid.UUID | None = None
    while True:
        stmt = (
            select(
                ChunkModel.id,
                ChunkModel.document_id,
                ChunkModel.text,
                ChunkModel.metadata_,
                DocumentModel.title,
                ChunkModel.section,
            )
            .join(DocumentModel, DocumentModel.id == ChunkModel.document_id)
            .where(ChunkModel.is_active.is_(True), DocumentModel.status == "active")
            .order_by(ChunkModel.id)
            .limit(batch_size)
        )
        if hub_name is not None:
            stmt = (
                stmt.join(HubDocumentModel, HubDocumentModel.document_id == DocumentModel.id)
                .join(HubModel, HubModel.id == HubDocumentModel.hub_id)
                .where(HubModel.name == hub_name)
            )
        if last_id is not None:
            stmt = stmt.where(ChunkModel.id > last_id)
        async with session_factory() as session:
            rows = (await session.execute(stmt)).all()
            if not rows:
                break
            bumped: set[uuid.UUID] = set()
            for chunk_id, document_id, text, metadata, title, section in rows:
                report.scanned += 1
                current = (metadata or {}).get("guard")
                if (
                    not rescan_all
                    and isinstance(current, dict)
                    and current.get("v") == record_version(rules)
                ):
                    record = current
                    report.skipped += 1
                else:
                    record = guard_metadata(
                        text,
                        title=title,
                        section=section,
                        drop=drop_threshold,
                        flag=flag_threshold,
                        ruleset=rules,
                    )
                    report.updated += 1
                    if apply:
                        merged = {**(metadata or {}), "guard": record}
                        await session.execute(
                            update(ChunkModel)
                            .where(ChunkModel.id == chunk_id)
                            .values(metadata_=merged)
                        )
                        # A new guard record can drop or flag the chunk, which changes answers
                        # (D-152): the same transaction raises the org's corpus epoch.
                        if document_id not in bumped:
                            await bump_epoch_for_document(session, document_id)
                            bumped.add(document_id)
                flag = str(record.get("flag", "none"))
                if flag in report.flagged:
                    report.flagged[flag] += 1
                    report.flagged_documents.add(document_id)
            last_id = rows[-1][0]
            if apply:
                await session.commit()
            else:
                await session.rollback()
    return report
