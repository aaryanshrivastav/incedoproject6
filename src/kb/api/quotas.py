"""Abuse controls for open sign-up (Phase 7.3; D-154).

Guest and Google sign-in create an org for anyone who asks, so each org and user is bounded:

* a global cap on guest sign-ups per hour (Redis fixed window, shared by every process);
* per-org quotas read from the database: active documents, total uploaded bytes, conversations
  and messages;
* a per-user daily query budget (Redis, UTC day).

Each refusal is the standard error envelope with code ``quota_exceeded`` (429) or
``payload_too_large`` (413, for upload bytes) and a message naming the limit, and is counted in
``kb_quota_rejections_total{quota}``. A limit of 0 turns that limit off. A token the operator
issued with ``kb auth issue-token --role admin`` is exempt from the per-org and per-user quotas;
nothing else is, and access control is never affected.
"""

import logging
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from kb.api.auth import AuthContext
from kb.api.errors import ApiError, ErrorCode
from kb.config import Settings
from kb.db.models import ConversationModel, DocumentModel, HubModel, MessageModel
from kb.observability import metrics as obs_metrics

logger = logging.getLogger(__name__)

_FIXED_WINDOW = """
local current = redis.call('INCR', KEYS[1])
if current == 1 then
    redis.call('EXPIRE', KEYS[1], tonumber(ARGV[1]))
end
local ttl = redis.call('TTL', KEYS[1])
if ttl < 0 then
    ttl = tonumber(ARGV[1])
end
return {current, ttl}
"""


def _refuse(
    quota: str, message: str, *, status: int = 429, retry_after: int | None = None
) -> ApiError:
    obs_metrics.quota_rejected(quota)
    headers = {"Retry-After": str(retry_after)} if retry_after else None
    code = ErrorCode.quota_exceeded if status == 429 else ErrorCode.payload_too_large
    return ApiError(
        code=code,
        status_code=status,
        message=message,
        details=[{"field": "quota", "issue": quota}],
        headers=headers,
    )


async def _window_count(
    redis_client: Any, settings: Settings, key: str, window_seconds: int
) -> tuple[int, int] | None:
    """INCR a fixed-window counter. None when Redis failed and the policy is to allow."""
    try:
        res = await redis_client.eval(_FIXED_WINDOW, 1, key, window_seconds)
        return int(res[0]), max(1, int(res[1]))
    except Exception as exc:  # noqa: BLE001 - any Redis failure is handled by policy, class logged
        logger.warning("quota counter Redis error (%s)", type(exc).__name__)
        if settings.RATE_LIMIT_ON_ERROR == "allow":
            return None
        raise ApiError(
            code=ErrorCode.service_unavailable,
            status_code=503,
            message="Quota service temporarily unavailable.",
        ) from exc


async def enforce_guest_signup_cap(redis_client: Any, settings: Settings) -> None:
    """Refuse a guest sign-in once the service-wide hourly cap is used up (429)."""
    limit = settings.GUEST_SIGNUPS_PER_HOUR
    if limit <= 0:
        return
    bucket = datetime.now(UTC).strftime("%Y%m%d%H")
    counted = await _window_count(redis_client, settings, f"quota:guest_signups:{bucket}", 3600)
    if counted is not None and counted[0] > limit:
        raise _refuse(
            "guest_signups",
            "Guest sign-ups are temporarily limited. Please try again later.",
            retry_after=counted[1],
        )


async def enforce_upload_quota(
    session: AsyncSession,
    settings: Settings,
    auth: AuthContext,
    *,
    source_uri: str,
    incoming_bytes: int,
) -> None:
    """Refuse an upload that would exceed the org's document count (429) or byte total (413).

    A new version of a source that already has an active document replaces it, so that
    document counts neither toward the document limit nor toward the byte total.
    """
    if auth.quota_exempt:
        return
    max_docs = settings.QUOTA_MAX_DOCUMENTS_PER_ORG
    max_bytes = settings.QUOTA_MAX_UPLOAD_BYTES_PER_ORG
    if max_docs <= 0 and max_bytes <= 0:
        return
    stmt = select(
        func.count(DocumentModel.id), func.coalesce(func.sum(DocumentModel.size_bytes), 0)
    ).where(
        DocumentModel.org_id == auth.org_id,
        DocumentModel.status == "active",
        DocumentModel.source_uri != source_uri,
    )
    count, used = (await session.execute(stmt)).one()
    used = used or 0
    if max_docs > 0 and int(count) >= max_docs:
        raise _refuse("documents", f"This workspace has reached its limit of {max_docs} documents.")
    if max_bytes > 0 and int(used) + incoming_bytes > max_bytes:
        raise _refuse(
            "upload_bytes",
            "This workspace has reached its upload size limit.",
            status=413,
        )


async def _org_count(session: AsyncSession, org_id: UUID, kind: str) -> int:
    if kind == "conversations":
        stmt = (
            select(func.count(ConversationModel.id))
            .join(HubModel, HubModel.id == ConversationModel.hub_id)
            .where(HubModel.org_id == org_id)
        )
    else:
        stmt = (
            select(func.count(MessageModel.id))
            .join(ConversationModel, ConversationModel.id == MessageModel.conversation_id)
            .join(HubModel, HubModel.id == ConversationModel.hub_id)
            .where(HubModel.org_id == org_id)
        )
    return int((await session.execute(stmt)).scalar_one())


async def enforce_query_quotas(
    session: AsyncSession,
    redis_client: Any,
    settings: Settings,
    auth: AuthContext,
    *,
    new_conversation: bool,
) -> None:
    """Refuse a query over the user's daily budget or the org's conversation/message limits (429).

    Run before any model work, so a refused request costs a counter increment and at most two
    count queries.
    """
    if auth.quota_exempt:
        return
    daily = settings.QUOTA_MAX_QUERIES_PER_USER_PER_DAY
    if daily > 0:
        now = datetime.now(UTC)
        midnight = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        seconds_left = max(1, int((midnight - now).total_seconds()))
        counted = await _window_count(
            redis_client, settings, f"quota:q:{auth.user_id}:{now:%Y%m%d}", seconds_left + 3600
        )
        if counted is not None and counted[0] > daily:
            raise _refuse(
                "queries_daily",
                f"You have reached the daily limit of {daily} questions. Try again tomorrow.",
                retry_after=seconds_left,
            )
    max_convs = settings.QUOTA_MAX_CONVERSATIONS_PER_ORG
    if new_conversation and max_convs > 0:
        if await _org_count(session, auth.org_id, "conversations") >= max_convs:
            raise _refuse(
                "conversations",
                f"This workspace has reached its limit of {max_convs} conversations.",
            )
    max_msgs = settings.QUOTA_MAX_MESSAGES_PER_ORG
    if max_msgs > 0 and await _org_count(session, auth.org_id, "messages") >= max_msgs:
        raise _refuse("messages", f"This workspace has reached its limit of {max_msgs} messages.")
