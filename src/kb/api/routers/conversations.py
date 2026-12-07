"""Conversation listing, detail retrieval, and feedback endpoints."""

import base64
import json
from datetime import datetime
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from kb.api.auth import AuthContext, get_auth_context
from kb.api.deps import HubAccess, get_db_session, hub_access, verify_hub_access
from kb.api.errors import ApiError, ErrorCode
from kb.api.ratelimit import rate_limit
from kb.api.schemas import (
    CitationResponse,
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationRenameRequest,
    ConversationRenameResponse,
    ConversationSummaryResponse,
    FeedbackRequest,
    FeedbackResponse,
    MessageResponse,
)
from kb.db.models import ConversationModel, MessageModel
from kb.db.repositories import ConversationRepository, FeedbackRepository
from kb.domain.answers import GuardrailAction, RefusalReason
from kb.guardrails.input_guard import GUARD_PROMPT_VERSION, InputGuard
from kb.observability import metrics as obs_metrics

router = APIRouter(
    prefix="/v1",
    tags=["conversations"],
    dependencies=[Depends(get_auth_context), Depends(rate_limit("default"))],
)


def _encode_conv_cursor(updated_at: datetime, conv_id: UUID) -> str:
    payload = json.dumps({"updated_at": updated_at.isoformat(), "id": str(conv_id)})
    return base64.urlsafe_b64encode(payload.encode("utf-8")).decode("ascii")


def _decode_conv_cursor(cursor: str) -> tuple[datetime, UUID]:
    try:
        raw = base64.urlsafe_b64decode(cursor.encode("ascii")).decode("utf-8")
        obj = json.loads(raw)
        return datetime.fromisoformat(str(obj["updated_at"])), UUID(str(obj["id"]))
    except Exception as exc:
        raise ApiError(
            code=ErrorCode.validation_error,
            status_code=422,
            message="Invalid pagination cursor.",
        ) from exc


def _stored_refusal(meta: object) -> tuple[bool, RefusalReason | None]:
    """Read the refusal flag and reason stored with an assistant message.

    Rows without the keys (user messages, anything unexpected) are not refusals. An unknown
    reason string is dropped rather than failing the whole conversation.
    """
    if not isinstance(meta, dict) or meta.get("refusal") is not True:
        return False, None
    raw_reason = meta.get("refusal_reason")
    try:
        reason = RefusalReason(raw_reason) if isinstance(raw_reason, str) else None
    except ValueError:
        reason = None
    return True, reason


def _sanitize_stored_citations(raw_citations: object) -> list[CitationResponse]:
    if not isinstance(raw_citations, list):
        return []
    out: list[CitationResponse] = []
    for item in raw_citations:
        if not isinstance(item, dict):
            continue
        out.append(
            CitationResponse(
                document_title=str(item.get("document_title", "")),
                page=item.get("page"),
                section=item.get("section"),
                snippet=str(item.get("snippet", "")),
                snippet_truncated=bool(item.get("snippet_truncated", False)),
                chunk_id=UUID(str(item["chunk_id"])),
                document_id=UUID(str(item["document_id"])),
            )
        )
    return out


def _client_prompt_version(m: MessageModel) -> str | None:
    """The guard's prompt version for any blocked answer, whichever stage blocked it (F20)."""
    meta = m.meta if isinstance(m.meta, dict) else {}
    guardrail = meta.get("guardrail")
    if isinstance(guardrail, dict) and guardrail.get("action") == GuardrailAction.blocked.value:
        return GUARD_PROMPT_VERSION
    return m.prompt_version


def _message_response(m: MessageModel) -> MessageResponse:
    refusal, reason = _stored_refusal(m.meta) if m.role == "assistant" else (False, None)
    return MessageResponse(
        id=m.id,
        role=m.role,
        content=m.content,
        citations=_sanitize_stored_citations(m.citations),
        prompt_version=_client_prompt_version(m),
        refusal=refusal,
        refusal_reason=reason,
        created_at=m.created_at,
    )


@router.get(
    "/hubs/{hub_id}/conversations",
    response_model=ConversationListResponse,
    summary="List caller conversations in a hub",
)
async def list_hub_conversations(
    ha: HubAccess = Depends(hub_access(min_role="reader")),  # noqa: B008
    session: AsyncSession = Depends(get_db_session),  # noqa: B008
    limit: int = Query(25, ge=1, le=100),
    cursor: str | None = Query(None),
) -> ConversationListResponse:
    """List the caller's own conversations in the given hub, newest first."""
    decoded = _decode_conv_cursor(cursor) if cursor is not None else None
    repo = ConversationRepository(session)
    rows, has_more = await repo.list_for_user(
        ha.access.hub_id,
        ha.auth.user_id,
        limit=limit,
        cursor=decoded,
    )
    next_cursor = (
        _encode_conv_cursor(rows[-1][0].updated_at, rows[-1][0].id) if has_more and rows else None
    )
    items = [
        ConversationSummaryResponse(
            id=conv.id,
            title=conv.title,
            updated_at=conv.updated_at,
            message_count=cnt,
        )
        for conv, cnt in rows
    ]
    return ConversationListResponse(items=items, next_cursor=next_cursor)


@router.get(
    "/conversations/{conversation_id}",
    response_model=ConversationDetailResponse,
    summary="Get conversation messages and citations",
)
async def get_conversation(
    conversation_id: UUID,
    auth: AuthContext = Depends(get_auth_context),  # noqa: B008
    session: AsyncSession = Depends(get_db_session),  # noqa: B008
) -> ConversationDetailResponse:
    """Fetch a caller's conversation and its messages after verifying hub access."""
    repo = ConversationRepository(session)
    conv = await repo.get_for_user(conversation_id, auth.user_id)
    if conv is None:
        raise ApiError(
            code=ErrorCode.not_found,
            status_code=404,
            message="Conversation not found.",
        )

    await verify_hub_access(
        session,
        auth,
        conv.hub_id,
        min_role="reader",
        not_found_message="Conversation not found.",
    )

    msgs = await repo.all_messages(conv.id)
    return ConversationDetailResponse(
        id=conv.id,
        hub_id=conv.hub_id,
        title=conv.title,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
        messages=[_message_response(m) for m in msgs],
    )


@router.patch(
    "/conversations/{conversation_id}",
    response_model=ConversationRenameResponse,
    summary="Rename a conversation",
)
async def rename_conversation(
    request: Request,
    conversation_id: UUID,
    body: ConversationRenameRequest,
    auth: AuthContext = Depends(get_auth_context),  # noqa: B008
    session: AsyncSession = Depends(get_db_session),  # noqa: B008
) -> ConversationRenameResponse:
    """Change the title of a conversation the caller owns, after verifying hub access.

    Missing, someone else's, and no-longer-accessible conversations all return the same 404.
    The title is never logged (invariant I4).
    """
    repo = ConversationRepository(session)
    conv = await repo.get_for_user(conversation_id, auth.user_id)
    if conv is None:
        raise ApiError(
            code=ErrorCode.not_found,
            status_code=404,
            message="Conversation not found.",
        )

    await verify_hub_access(
        session,
        auth,
        conv.hub_id,
        min_role="reader",
        not_found_message="Conversation not found.",
    )

    guard: InputGuard = request.app.state.input_guard
    title = guard.redact_for_storage(body.title)  # PII never reaches the stored title (D-090)
    await repo.rename(conv, title)
    await session.commit()
    return ConversationRenameResponse(id=conv.id, title=title)


@router.post(
    "/feedback",
    response_model=FeedbackResponse,
    tags=["feedback"],
    summary="Submit or update feedback for an assistant message",
)
async def submit_feedback(
    request: Request,
    body: FeedbackRequest,
    auth: AuthContext = Depends(get_auth_context),  # noqa: B008
    session: AsyncSession = Depends(get_db_session),  # noqa: B008
) -> FeedbackResponse:
    """Upsert thumbs up/down feedback on an assistant message in caller's conversation."""
    stmt = (
        select(MessageModel, ConversationModel)
        .join(ConversationModel, ConversationModel.id == MessageModel.conversation_id)
        .where(
            MessageModel.id == body.message_id,
            MessageModel.role == "assistant",
            ConversationModel.user_id == auth.user_id,
        )
    )
    row = (await session.execute(stmt)).first()
    if row is None:
        raise ApiError(
            code=ErrorCode.not_found,
            status_code=404,
            message="Message not found.",
        )

    msg, conv = row[0], row[1]
    await verify_hub_access(
        session,
        auth,
        conv.hub_id,
        min_role="reader",
        not_found_message="Message not found.",
    )

    rating_int = 1 if body.rating == "up" else -1
    fb_repo = FeedbackRepository(session)
    guard: InputGuard = request.app.state.input_guard
    comment = guard.screen_for_storage(body.comment) if body.comment else body.comment
    fb = await fb_repo.upsert(msg.id, auth.user_id, rating_int, comment)
    await session.commit()
    obs_metrics.feedback(rating_int)

    return FeedbackResponse(
        message_id=msg.id,
        rating=body.rating,
        comment=fb.comment,
    )
