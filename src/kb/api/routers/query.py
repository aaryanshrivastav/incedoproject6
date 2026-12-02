"""Query endpoint supporting both JSON responses and Server-Sent Events (SSE)."""

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import anyio
from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.api.auth import get_auth_context
from kb.api.deps import HubAccess, get_db_session, hub_access
from kb.api.errors import ApiError, ErrorCode, error_envelope
from kb.api.ratelimit import rate_limit
from kb.api.schemas import CitationResponse, QueryRequest, QueryResponse
from kb.config import Settings
from kb.db.repositories import ConversationRepository
from kb.domain.answers import AnswerResult
from kb.rag.service import RagService, RagTrace
from kb.retrieval.rewrite import HistoryTurn, QueryRewriter

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/v1",
    tags=["query"],
    dependencies=[Depends(get_auth_context), Depends(rate_limit("query"))],
)

_LUA_ACQUIRE_STREAM_SLOT = """
local current = redis.call('INCR', KEYS[1])
if current == 1 then
    redis.call('EXPIRE', KEYS[1], tonumber(ARGV[2]))
end
if current > tonumber(ARGV[1]) then
    redis.call('DECR', KEYS[1])
    return -1
end
redis.call('EXPIRE', KEYS[1], tonumber(ARGV[2]))
return current
"""

_LUA_RELEASE_STREAM_SLOT = """
local current = tonumber(redis.call('GET', KEYS[1]) or '0')
if current <= 1 then
    redis.call('DEL', KEYS[1])
    return 0
end
return redis.call('DECR', KEYS[1])
"""


def _remaining_budget(start: float, total_seconds: float) -> float:
    """Return seconds left of the query budget that started at monotonic time ``start``.

    The budget covers the whole generation path (rewrite, retrieval and answer), so each
    stage may only use what the previous stages left. Never negative.
    """
    return max(0.0, total_seconds - (time.monotonic() - start))


def _timeout_error() -> ApiError:
    """Build the uniform 504 raised when the query budget is exhausted."""
    return ApiError(
        code=ErrorCode.timeout,
        status_code=504,
        message="Query generation timed out.",
    )


async def _persist_turn(
    session: AsyncSession,
    *,
    conv_id: UUID,
    is_new_conversation: bool,
    hub_id: UUID,
    user_id: str,
    question: str,
    asked_at: datetime,
    result: AnswerResult,
    standalone_question: str,
) -> UUID:
    """Write a finished turn in one transaction and return the assistant message ID.

    The transaction holds the conversation (if new), the question and the answer. Nothing is
    written before the answer exists, so a timeout, an error or a client disconnect leaves no
    orphan question to pollute later rewrites (audit M11). The question is stamped with the
    time it was asked and the answer strictly later, so the pair keeps its order even though
    both rows share one transaction.
    """
    repo = ConversationRepository(session)
    if is_new_conversation:
        await repo.create(hub_id, user_id, title=question[:60], conversation_id=conv_id)
    await repo.add_message(
        conv_id,
        "user",
        question,
        meta={"original_question": question},
        created_at=asked_at,
    )
    citations_json = [
        CitationResponse.from_domain(c).model_dump(mode="json") for c in result.citations
    ]
    assistant_msg = await repo.add_message(
        conv_id,
        "assistant",
        result.answer,
        citations=citations_json,
        prompt_version=result.prompt_version,
        meta=_assistant_meta(
            result,
            standalone_question=standalone_question,
            original_question=question,
        ),
        created_at=max(datetime.now(UTC), asked_at + timedelta(microseconds=1)),
    )
    await session.commit()
    return assistant_msg.id


def _stream_slot_key(user_id: str) -> str:
    return f"stream_slots:{user_id}"


async def _acquire_stream_slot(
    redis_client: Any,
    user_id: str,
    settings: Settings,
) -> None:
    key = _stream_slot_key(user_id)
    safety_ttl = settings.QUERY_TIMEOUT_SECONDS + 30
    try:
        res = await redis_client.eval(
            _LUA_ACQUIRE_STREAM_SLOT,
            1,
            key,
            settings.MAX_CONCURRENT_STREAMS_PER_USER,
            safety_ttl,
        )
    except Exception as exc:
        logger.warning("Stream slot Redis error: %s", exc)
        if settings.RATE_LIMIT_ON_ERROR == "allow":
            return
        raise ApiError(
            code=ErrorCode.service_unavailable,
            status_code=503,
            message="Streaming service temporarily unavailable.",
        ) from exc

    if int(res) < 0:
        raise ApiError(
            code=ErrorCode.rate_limited,
            status_code=429,
            message="Too many concurrent streams.",
            headers={"Retry-After": "5"},
        )


async def _release_stream_slot(redis_client: Any, user_id: str) -> None:
    try:
        await redis_client.eval(_LUA_RELEASE_STREAM_SLOT, 1, _stream_slot_key(user_id))
    except Exception as exc:
        logger.warning("Failed to release stream slot: %s", exc)


def _assistant_meta(
    result: AnswerResult,
    *,
    standalone_question: str,
    original_question: str,
) -> dict[str, Any]:
    return {
        "refusal": result.refusal,
        "refusal_reason": result.refusal_reason.value if result.refusal_reason else None,
        "usage": result.usage.model_dump(mode="json"),
        "standalone_question": standalone_question,
        "original_question": original_question,
    }


def _build_query_response(
    result: AnswerResult,
    *,
    conversation_id: UUID,
    message_id: UUID,
) -> QueryResponse:
    return QueryResponse(
        answer=result.answer,
        citations=[CitationResponse.from_domain(c) for c in result.citations],
        conversation_id=conversation_id,
        message_id=message_id,
        refusal=result.refusal,
        refusal_reason=result.refusal_reason,
        usage=result.usage,
        prompt_version=result.prompt_version,
    )


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@router.post(
    "/hubs/{hub_id}/query",
    response_model=QueryResponse,
    summary="Query a hub with cited answers (JSON or SSE)",
    description=(
        "Execute retrieval-augmented generation scoped to the caller's hub and ACL tags. "
        "When `stream=true`, returns `text/event-stream` with `meta`, `token` (provisional "
        "answer text deltas that may include unvalidated citation markers), `final` "
        "(authoritative `QueryResponse` replacing streamed text), `error`, and `: keep-alive` "
        "comment lines."
    ),
    responses={
        200: {
            "description": "JSON QueryResponse or text/event-stream SSE stream",
            "content": {
                "application/json": {},
                "text/event-stream": {
                    "schema": {"type": "string"},
                },
            },
        }
    },
)
async def query_hub(
    request: Request,
    body: QueryRequest,
    ha: HubAccess = Depends(hub_access(min_role="reader")),  # noqa: B008
    session: AsyncSession = Depends(get_db_session),  # noqa: B008
) -> QueryResponse | StreamingResponse:
    """Answer a question against a hub, persisting conversation turns."""
    settings: Settings = request.app.state.settings
    rag_service: RagService = request.app.state.rag_service
    rewriter: QueryRewriter = request.app.state.query_rewriter
    session_factory: async_sessionmaker[AsyncSession] = request.app.state.session_factory
    redis_client: Any = request.app.state.redis_client
    request_id: str = getattr(request.state, "request_id", "")

    conv_repo = ConversationRepository(session)
    history_turns: list[HistoryTurn] = []

    if body.conversation_id is not None:
        conv = await conv_repo.get_for_user(
            body.conversation_id,
            ha.auth.user_id,
            ha.access.hub_id,
        )
        if conv is None:
            raise ApiError(
                code=ErrorCode.not_found,
                status_code=404,
                message="Conversation not found.",
            )
        total_msgs = await conv_repo.message_count(conv.id)
        if total_msgs >= settings.MAX_MESSAGES_PER_CONVERSATION:
            raise ApiError(
                code=ErrorCode.conflict,
                status_code=409,
                message="Conversation has reached the maximum message limit.",
            )
        recent = await conv_repo.recent_messages(conv.id, settings.REWRITE_HISTORY_TURNS * 2)
        history_turns = [HistoryTurn(role=m.role, content=m.content) for m in recent]
        conv_id = conv.id
        is_new_conversation = False
    else:
        # The row is created only once the answer exists (see _persist_turn); the ID is
        # chosen now so the SSE `meta` event can already report it.
        conv_id = uuid4()
        is_new_conversation = True

    # Only reads happened so far. End that transaction so the connection is not held idle for
    # the whole generation, which can take minutes on CPU.
    await session.commit()
    asked_at = datetime.now(UTC)

    # The rewrite is an LLM call too, so it spends the same QUERY_TIMEOUT_SECONDS budget as
    # retrieval and generation instead of running outside it.
    budget_start = time.monotonic()
    try:
        rewritten = await asyncio.wait_for(
            rewriter.rewrite(body.question, history_turns),
            timeout=settings.QUERY_TIMEOUT_SECONDS,
        )
    except TimeoutError as exc:
        raise _timeout_error() from exc

    if not body.stream:
        try:
            result, _trace = await asyncio.wait_for(
                rag_service.ask_detailed(rewritten.text, ha.access),
                timeout=_remaining_budget(budget_start, settings.QUERY_TIMEOUT_SECONDS),
            )
        except TimeoutError as exc:
            raise _timeout_error() from exc

        assistant_msg_id = await _persist_turn(
            session,
            conv_id=conv_id,
            is_new_conversation=is_new_conversation,
            hub_id=ha.access.hub_id,
            user_id=ha.auth.user_id,
            question=body.question,
            asked_at=asked_at,
            result=result,
            standalone_question=rewritten.text,
        )
        return _build_query_response(
            result,
            conversation_id=conv_id,
            message_id=assistant_msg_id,
        )

    # Streaming SSE path: acquire concurrency slot before opening stream
    await _acquire_stream_slot(redis_client, ha.auth.user_id, settings)
    user_id = ha.auth.user_id

    async def _event_stream() -> AsyncIterator[str]:
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        start_time = budget_start

        async def _produce() -> None:
            try:
                async for ev_kind, ev_payload in rag_service.ask_stream(rewritten.text, ha.access):
                    await queue.put((ev_kind, ev_payload))
                await queue.put(("done", None))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await queue.put(("error", exc))

        producer = asyncio.create_task(_produce())
        try:
            while True:
                elapsed = time.monotonic() - start_time
                remaining = settings.QUERY_TIMEOUT_SECONDS - elapsed
                if remaining <= 0:
                    yield _format_sse(
                        "error",
                        error_envelope(
                            code=ErrorCode.timeout,
                            message="Query generation timed out.",
                            request_id=request_id,
                        )["error"],
                    )
                    break

                wait_for = min(float(settings.SSE_KEEPALIVE_SECONDS), remaining)
                try:
                    ev_kind, ev_payload = await asyncio.wait_for(queue.get(), timeout=wait_for)
                except TimeoutError:
                    if (time.monotonic() - start_time) >= settings.QUERY_TIMEOUT_SECONDS:
                        yield _format_sse(
                            "error",
                            error_envelope(
                                code=ErrorCode.timeout,
                                message="Query generation timed out.",
                                request_id=request_id,
                            )["error"],
                        )
                        break
                    yield ": keep-alive\n\n"
                    continue

                if ev_kind == "meta":
                    trace: RagTrace = ev_payload
                    yield _format_sse(
                        "meta",
                        {
                            "conversation_id": str(conv_id),
                            "context_chunk_ids": [
                                str(item.chunk_id) for item in trace.bundle.items
                            ],
                        },
                    )
                elif ev_kind == "token":
                    yield _format_sse("token", {"text": str(ev_payload)})
                elif ev_kind == "final":
                    result_obj, _trace = ev_payload
                    assert isinstance(result_obj, AnswerResult)
                    async with session_factory() as persist_session:
                        assistant_msg_id = await _persist_turn(
                            persist_session,
                            conv_id=conv_id,
                            is_new_conversation=is_new_conversation,
                            hub_id=ha.access.hub_id,
                            user_id=user_id,
                            question=body.question,
                            asked_at=asked_at,
                            result=result_obj,
                            standalone_question=rewritten.text,
                        )
                    final_resp = _build_query_response(
                        result_obj,
                        conversation_id=conv_id,
                        message_id=assistant_msg_id,
                    )
                    yield _format_sse("final", final_resp.model_dump(mode="json"))
                elif ev_kind == "error":
                    logger.exception("SSE query stream error", exc_info=ev_payload)
                    yield _format_sse(
                        "error",
                        error_envelope(
                            code=ErrorCode.internal_error,
                            message="An unexpected error occurred during generation.",
                            request_id=request_id,
                        )["error"],
                    )
                    break
                elif ev_kind == "done":
                    break
        finally:
            with anyio.CancelScope(shield=True):
                if not producer.done():
                    producer.cancel()
                await asyncio.gather(producer, return_exceptions=True)
                await _release_stream_slot(redis_client, user_id)

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
