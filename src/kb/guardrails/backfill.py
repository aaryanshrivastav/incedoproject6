"""Redact PII from text stored before the input guard existed (D-090, E5.7).

Covers the user's own text only: user messages, ``meta.original_question`` and
``meta.standalone_question``, conversation titles and feedback comments. Assistant answers are
left alone; the output guard (Phase 5.2) handles those. The run is a dry run unless ``apply`` is
set, works in batches with one transaction each, is idempotent (redacted text has no PII to
find) and reports counts only, never row contents. With ``withhold_from_score`` set, a stored
feedback comment that scores as an injection is replaced by the withheld placeholder, as new
comments are (audit F21).
"""

import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm.attributes import flag_modified

from kb.db.models import ConversationModel, FeedbackModel, MessageModel
from kb.guardrails.injection import RuleSet, default_ruleset, scan_text
from kb.guardrails.input_guard import WITHHELD_TEXT
from kb.guardrails.pii import Redactor

_META_KEYS = ("original_question", "standalone_question")
DEFAULT_BATCH_SIZE = 200


@dataclass
class BackfillReport:
    """Counts from one run. Never holds row contents."""

    applied: bool
    rows_scanned: Counter[str] = field(default_factory=Counter)
    rows_changed: Counter[str] = field(default_factory=Counter)
    entities: Counter[str] = field(default_factory=Counter)
    withheld: int = 0

    @property
    def total_changed(self) -> int:
        """Rows that were (or, in a dry run, would be) rewritten."""
        return sum(self.rows_changed.values())


def _redact(text: str | None, redactor: Redactor, report: BackfillReport) -> str | None:
    """Return the redacted text if it differs from ``text``, else None. Counts entities."""
    if not text:
        return None
    result = redactor.redact(text)
    if result.text == text:
        return None
    for entity in result.entities:
        report.entities[entity.type] += entity.count
    return result.text


async def _batches(
    session: AsyncSession,
    model: type[ConversationModel] | type[FeedbackModel] | type[MessageModel],
    last_id: uuid.UUID | None,
    size: int,
    *conditions: object,
) -> list[object]:
    stmt = select(model).order_by(model.id).limit(size)
    if last_id is not None:
        stmt = stmt.where(model.id > last_id)
    for condition in conditions:
        stmt = stmt.where(condition)  # type: ignore[arg-type]
    return list((await session.execute(stmt)).scalars())


async def _run_target(
    session_factory: async_sessionmaker[AsyncSession],
    redactor: Redactor,
    report: BackfillReport,
    *,
    name: str,
    model: type[ConversationModel] | type[FeedbackModel] | type[MessageModel],
    apply: bool,
    limit: int | None,
    batch_size: int,
    changer: object,
    conditions: tuple[object, ...] = (),
) -> None:
    last_id: uuid.UUID | None = None
    scanned = 0
    while limit is None or scanned < limit:
        size = batch_size if limit is None else min(batch_size, limit - scanned)
        async with session_factory() as session:
            rows = await _batches(session, model, last_id, size, *conditions)
            if not rows:
                return
            for row in rows:
                scanned += 1
                report.rows_scanned[name] += 1
                if changer(row, redactor, report):  # type: ignore[operator]
                    report.rows_changed[name] += 1
            next_last_id: uuid.UUID = rows[-1].id  # type: ignore[attr-defined]
            if apply:
                await session.commit()
            else:
                await session.rollback()
            last_id = next_last_id


def _change_message_content(row: MessageModel, redactor: Redactor, report: BackfillReport) -> bool:
    new = _redact(row.content, redactor, report)
    if new is None:
        return False
    row.content = new
    return True


def _change_message_meta(row: MessageModel, redactor: Redactor, report: BackfillReport) -> bool:
    meta = dict(row.meta or {})
    changed = False
    for key in _META_KEYS:
        value = meta.get(key)
        new = _redact(value, redactor, report) if isinstance(value, str) else None
        if new is not None:
            meta[key] = new
            changed = True
    if changed:
        row.meta = meta
        flag_modified(row, "meta")
    return changed


def _change_title(row: ConversationModel, redactor: Redactor, report: BackfillReport) -> bool:
    new = _redact(row.title, redactor, report)
    if new is None:
        return False
    row.title = new
    return True


def _comment_changer(
    withhold_from_score: int | None, ruleset: RuleSet
) -> Callable[[FeedbackModel, Redactor, BackfillReport], bool]:
    def change(row: FeedbackModel, redactor: Redactor, report: BackfillReport) -> bool:
        current = row.comment
        if not current or current == WITHHELD_TEXT:
            return False
        if withhold_from_score is not None:
            result = scan_text(current, ruleset)
            if max(result.injection_score, result.encoded_score) >= withhold_from_score:
                row.comment = WITHHELD_TEXT
                report.withheld += 1
                return True
        new = _redact(current, redactor, report)
        if new is None:
            return False
        row.comment = new
        return True

    return change


async def backfill_redact(
    session_factory: async_sessionmaker[AsyncSession],
    redactor: Redactor,
    *,
    apply: bool = False,
    limit: int | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    withhold_from_score: int | None = None,
) -> BackfillReport:
    """Redact stored user text in batches.

    Args:
        session_factory: Where the rows live.
        redactor: The PII redactor (the same one the guard uses).
        apply: Write the changes. False leaves every row untouched and only counts.
        limit: Most rows to scan per target (None scans everything).
        batch_size: Rows per transaction.
        withhold_from_score: Injection score from which a feedback comment is withheld
            (the guard's review threshold); None only redacts.

    Returns:
        Counts of rows scanned and changed per target and entities found per type.
    """
    report = BackfillReport(applied=apply)
    common = {
        "redactor": redactor,
        "report": report,
        "apply": apply,
        "limit": limit,
        "batch_size": batch_size,
    }
    await _run_target(
        session_factory,
        name="messages.content",
        model=MessageModel,
        changer=_change_message_content,
        conditions=(MessageModel.role == "user",),
        **common,  # type: ignore[arg-type]
    )
    await _run_target(
        session_factory,
        name="messages.meta",
        model=MessageModel,
        changer=_change_message_meta,
        **common,  # type: ignore[arg-type]
    )
    await _run_target(
        session_factory,
        name="conversations.title",
        model=ConversationModel,
        changer=_change_title,
        **common,  # type: ignore[arg-type]
    )
    await _run_target(
        session_factory,
        name="feedback.comment",
        model=FeedbackModel,
        changer=_comment_changer(withhold_from_score, default_ruleset()),
        **common,  # type: ignore[arg-type]
    )
    return report
