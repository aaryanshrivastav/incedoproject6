"""Query endpoint supporting both JSON responses and Server-Sent Events (SSE)."""

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from uuid import UUID, uuid4

import anyio
from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.api.auth import get_auth_context
from kb.api.deps import HubAccess, get_db_session, hub_access
from kb.api.errors import ApiError, ErrorCode, error_envelope, llm_error_response_parts
from kb.api.quotas import enforce_query_quotas
from kb.api.ratelimit import rate_limit
from kb.api.schemas import CitationResponse, QueryRequest, QueryResponse
from kb.config import Settings
from kb.db.repositories import ConversationRepository
from kb.domain import degradation
from kb.domain.answers import AnswerResult, GuardrailAction, Usage
from kb.generation.refusal_messages import MODEL_DECLINED_MESSAGE
from kb.guardrails.input_guard import GUARD_PROMPT_VERSION, InputGuard, blocked_answer
from kb.guardrails.types import GuardAction, GuardDecision
from kb.llm.client import reset_request_deadline, set_request_deadline
from kb.observability.online_eval import OnlineEvaluator
from kb.observability.tracing import (
    RequestTrace,
    mark_first_token,
    note,
    record_guard,
    span,
)
from kb.rag.service import RagService, RagTrace
from kb.retrieval.rewrite import HistoryTurn, QueryRewriter, RewrittenQuery

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/v1",
    tags=["query"],
    dependencies=[
        Depends(get_auth_context),
        Depends(rate_limit("query")),
        Depends(rate_limit("guest_query")),
    ],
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
    guard: GuardDecision | None = None,
    request_id: str | None = None,
    online_eval: OnlineEvaluator | None = None,
    cache_hit: bool = False,
) -> UUID:
    """Write a finished turn in one transaction and return the assistant message ID.

    The transaction holds the conversation (if new), the question and the answer. Nothing is
    written before the answer exists, so a timeout, an error or a client disconnect leaves no
    orphan question to pollute later rewrites (audit M11). The question is stamped with the
    time it was asked and the answer strictly later, so the pair keeps its order even though
    both rows share one transaction.
    """
    repo = ConversationRepository(session)
    with span("persist"):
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
                guard=guard,
                cache_hit=cache_hit,
            ),
            created_at=max(datetime.now(UTC), asked_at + timedelta(microseconds=1)),
            trace_id=request_id or None,
        )
        await session.commit()
    _note_result(result, conv_id, assistant_msg.id)
    note(cache_hit=cache_hit)
    # A cached answer was already judged (or not) when it was made; replaying it must not add
    # a sample for the same text (D-153).
    if online_eval is not None and not cache_hit:
        online_eval.maybe_enqueue(request_id, assistant_msg.id, hub_id, result)
    return assistant_msg.id


_BLOCKING_REASONS = ("policy_blocked", "out_of_scope", "ungrounded")


def _note_result(result: AnswerResult, conv_id: UUID, message_id: UUID) -> None:
    """Tell the trace how the request ended (IDs and reason codes only).

    The rewrite is noted where it is produced, already redacted (``_trace_rewrite``); it is not
    repeated here, so the raw rewrite or a blocked question cannot overwrite it (audit phase 6,
    F1).
    """
    reason = result.refusal_reason.value if result.refusal_reason else None
    if result.guardrail.action is GuardrailAction.blocked or reason in _BLOCKING_REASONS:
        outcome = "blocked"
    elif result.refusal:
        outcome = "refused"
    else:
        outcome = "answered"
    note(
        outcome=outcome,
        refusal_reason=reason,
        guardrail_action=result.guardrail.action.value,
        conversation_id=str(conv_id),
        message_id=str(message_id),
    )


def _stream_slot_key(user_id: str) -> str:
    return f"stream_slots:{user_id}"


ANSWER_SLOT_KEY = "answer_slots:global"
_ANSWER_SLOT_KEY = ANSWER_SLOT_KEY


async def answers_in_flight(redis_client: Any) -> bool:
    """True while any answer holds a global answer slot (audit phase 6, F3).

    The online judge waits for, and yields to, answers so it never shares the CPU with one.
    Raises whatever the Redis call raises; the caller treats an error as busy.
    """
    value = await redis_client.get(ANSWER_SLOT_KEY)
    return int(value or 0) > 0


SlotResult = Literal["taken", "full", "skipped"]
"""``taken``: a slot is held and must be released. ``full``: no slot. ``skipped``: Redis is down
and ``RATE_LIMIT_ON_ERROR=allow``, so the request proceeds with nothing to release."""


async def _acquire_slot(
    redis_client: Any, key: str, limit: int, settings: Settings, *, unavailable_message: str
) -> SlotResult:
    """Take one slot of a Redis counter; raise 503 if Redis is down and the policy is deny."""
    safety_ttl = settings.QUERY_TIMEOUT_SECONDS + 30
    try:
        res = await redis_client.eval(_LUA_ACQUIRE_STREAM_SLOT, 1, key, limit, safety_ttl)
    except Exception as exc:
        logger.warning("Slot Redis error: %s", exc)
        if settings.RATE_LIMIT_ON_ERROR == "allow":
            return "skipped"
        raise ApiError(
            code=ErrorCode.service_unavailable,
            status_code=503,
            message=unavailable_message,
        ) from exc
    return "taken" if int(res) >= 0 else "full"


async def _release_slot(redis_client: Any, key: str) -> None:
    try:
        await redis_client.eval(_LUA_RELEASE_STREAM_SLOT, 1, key)
    except Exception as exc:
        logger.warning("Failed to release slot: %s", exc)


async def _acquire_stream_slot(redis_client: Any, user_id: str, settings: Settings) -> SlotResult:
    """Take the per-user SSE slot, or answer 429 when the user has too many open streams."""
    result = await _acquire_slot(
        redis_client,
        _stream_slot_key(user_id),
        settings.MAX_CONCURRENT_STREAMS_PER_USER,
        settings,
        unavailable_message="Streaming service temporarily unavailable.",
    )
    if result == "full":
        raise ApiError(
            code=ErrorCode.rate_limited,
            status_code=429,
            message="Too many concurrent streams.",
            headers={"Retry-After": "5"},
        )
    return result


async def _release_stream_slot(redis_client: Any, user_id: str) -> None:
    await _release_slot(redis_client, _stream_slot_key(user_id))


async def _acquire_answer_slot(redis_client: Any, settings: Settings) -> SlotResult:
    """Take one of the ``MAX_INFLIGHT_ANSWERS`` global slots, or answer 503 busy (audit R1).

    The model serves a few answers at a time (30 to 110 s each on CPU), so extra requests are
    turned away at once instead of queueing behind it until their own budget runs out.
    """
    result = await _acquire_slot(
        redis_client,
        _ANSWER_SLOT_KEY,
        settings.MAX_INFLIGHT_ANSWERS,
        settings,
        unavailable_message="Query service temporarily unavailable.",
    )
    if result == "full":
        raise ApiError(
            code=ErrorCode.service_unavailable,
            status_code=503,
            message="The model is busy answering other questions. Please retry shortly.",
            headers={"Retry-After": "5"},
        )
    return result


def _user_answer_slot_key(user_id: str) -> str:
    return f"answer_slots:user:{user_id}"


async def _acquire_user_answer_slot(
    redis_client: Any, user_id: str, settings: Settings
) -> SlotResult:
    """Take one of the user's ``MAX_INFLIGHT_ANSWERS_PER_USER`` slots, or answer 429.

    The global slots are few and an answer takes 30 to 110 s on CPU, so without a per-user cap
    one account could hold all of them and turn every other user away (phase 7 audit F5).
    """
    result = await _acquire_slot(
        redis_client,
        _user_answer_slot_key(user_id),
        settings.MAX_INFLIGHT_ANSWERS_PER_USER,
        settings,
        unavailable_message="Query service temporarily unavailable.",
    )
    if result == "full":
        raise ApiError(
            code=ErrorCode.rate_limited,
            status_code=429,
            message="You already have a question being answered. Wait for it to finish.",
            headers={"Retry-After": "5"},
        )
    return result


async def _acquire_answer_slots(
    redis_client: Any, user_id: str, settings: Settings
) -> tuple[SlotResult, SlotResult]:
    """The user's answer slot, then a global one; both or neither (user first, then global).

    Returns:
        ``(user_slot, global_slot)``, each to be released when ``taken``.

    Raises:
        ApiError: 429 over the per-user cap, 503 when the global slots are full or Redis is down
            with ``RATE_LIMIT_ON_ERROR=deny``. The user slot is given back before a 503.
    """
    user_slot = await _acquire_user_answer_slot(redis_client, user_id, settings)
    try:
        return user_slot, await _acquire_answer_slot(redis_client, settings)
    except ApiError:
        if user_slot == "taken":
            await _release_slot(redis_client, _user_answer_slot_key(user_id))
        raise


async def _release_answer_slots(
    redis_client: Any, user_id: str, user_slot: SlotResult, answer_slot: SlotResult
) -> None:
    """Give back whichever answer slots are ``taken``; the caller shields it from cancellation."""
    if user_slot == "taken":
        await _release_slot(redis_client, _user_answer_slot_key(user_id))
    if answer_slot == "taken":
        await _release_slot(redis_client, _ANSWER_SLOT_KEY)


class _StreamSlots:
    """The stream and answer slots one SSE request holds; released exactly once."""

    def __init__(
        self,
        redis_client: Any,
        user_id: str,
        stream_slot: SlotResult,
        answer_slot: SlotResult,
        user_answer_slot: SlotResult = "skipped",
    ) -> None:
        self._redis = redis_client
        self._user_id = user_id
        self._stream_slot = stream_slot
        self._answer_slot = answer_slot
        self._user_answer_slot = user_answer_slot
        self._released = False

    async def release(self) -> None:
        """Give both slots back. Later calls do nothing; safe to call while being cancelled."""
        if self._released:
            return
        self._released = True
        with anyio.CancelScope(shield=True):
            if self._stream_slot == "taken":
                await _release_stream_slot(self._redis, self._user_id)
            await _release_answer_slots(
                self._redis, self._user_id, self._user_answer_slot, self._answer_slot
            )


class _SlotStreamingResponse(StreamingResponse):
    """An SSE response that always closes its body and returns its slots when it ends.

    Starlette cancels the task that writes the response when the client disconnects, not the
    body generator. A generator paused at ``yield`` (or never started) would then run its
    ``finally`` only when garbage collected, holding the slots until then or until their Redis
    TTL (audit phase 5, F9). Closing the body here runs that ``finally`` at once; releasing
    the slots here covers a body that never started.
    """

    def __init__(self, content: AsyncIterator[str], slots: _StreamSlots, **kwargs: Any) -> None:
        super().__init__(content, **kwargs)
        self._body = content
        self._slots = slots

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    aclose = getattr(self._body, "aclose", None)
                    if aclose is not None:
                        await aclose()
                finally:
                    # A failing body cleanup must never keep the slots (audit phase 7, F4).
                    await self._slots.release()


def _history_turn(message: Any) -> HistoryTurn:
    """A stored message as a rewrite-history turn; a stored refusal replays the fixed text.

    Rows written before refusals carried a fixed message may hold text the model wrote on a
    refusal (D-125). That text is untrusted and must not reach the rewrite prompt, so any
    assistant message flagged as a refusal is replaced here, with no data migration.
    """
    meta = getattr(message, "meta", None)
    if message.role == "assistant" and isinstance(meta, dict) and meta.get("refusal") is True:
        return HistoryTurn(role=message.role, content=MODEL_DECLINED_MESSAGE)
    return HistoryTurn(role=message.role, content=message.content)


def _focus_document_id(recent: list[Any]) -> UUID | None:
    """The one document the latest cited answer in a conversation drew on, if exactly one.

    Lets "summarize it" mean the document just discussed. Reads only the caller's own stored
    messages (the conversation was fetched with the caller's identity); a missing or
    malformed citation list means no focus.
    """
    for message in reversed(recent):
        if message.role != "assistant" or not message.citations:
            continue
        ids: set[UUID] = set()
        for cite in message.citations:
            try:
                ids.add(UUID(str(cite["document_id"])))
            except (KeyError, TypeError, ValueError):
                return None
        return next(iter(ids)) if len(ids) == 1 else None
    return None


def _assistant_meta(
    result: AnswerResult,
    *,
    standalone_question: str,
    original_question: str,
    guard: GuardDecision | None = None,
    cache_hit: bool = False,
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "refusal": result.refusal,
        "kind": result.kind.value,
        "guardrail": {
            "action": result.guardrail.action.value,
            "stages": [
                {
                    "stage": st.stage,
                    "action": st.action.value,
                    "reason_codes": list(st.reason_codes),
                }
                for st in result.guardrail.stages
            ],
        },
        "refusal_reason": result.refusal_reason.value if result.refusal_reason else None,
        "usage": result.usage.model_dump(mode="json"),
        "standalone_question": standalone_question,
        "original_question": original_question,
        # IDs only: lets the online evaluator reload the chunk texts the answer was built from.
        "context_chunk_ids": [str(c) for c in result.context_chunk_ids],
    }
    if guard is not None:
        # Action and reason codes only: never rule IDs, scores or text (D-089).
        meta["guard"] = {"action": guard.action.value, "reason_codes": list(guard.reason_codes)}
    if cache_hit:
        meta["cache_hit"] = True
    return meta


def _build_query_response(
    result: AnswerResult,
    *,
    conversation_id: UUID,
    message_id: UUID,
) -> QueryResponse:
    """The client's view of an answer.

    A blocked answer reports zero usage and the guard's prompt version whichever stage blocked
    it, so the response does not tell an input block from an output block (audit F20). The
    stored row keeps the real values for observability.
    """
    blocked = result.guardrail.action is GuardrailAction.blocked
    return QueryResponse(
        answer=result.answer,
        citations=[CitationResponse.from_domain(c) for c in result.citations],
        conversation_id=conversation_id,
        message_id=message_id,
        refusal=result.refusal,
        refusal_reason=result.refusal_reason,
        kind=result.kind,
        guardrail_action=result.guardrail.action,
        usage=Usage() if blocked else result.usage,
        prompt_version=GUARD_PROMPT_VERSION if blocked else result.prompt_version,
    )


def _trace_rewrite(guard: InputGuard, rewritten: RewrittenQuery) -> None:
    """Put the rewrite on the trace with PII redacted (audit phase 6, F1).

    The rewrite is model output built from history, and an earlier answer may repeat an e-mail
    or phone number from a document, so it is redacted like stored text before it is traced.
    Retrieval still uses the unredacted rewrite.
    """
    note(standalone_query_redacted=guard.redact_for_storage(rewritten.text))


def _safe_rewrite(guard: InputGuard, rewritten: RewrittenQuery, original: str) -> RewrittenQuery:
    """Rewrite output is untrusted: if it reads like an injection, use the guarded original."""
    if guard.screen_rewrite(rewritten.text):
        logger.info("guard_decision stage=rewrite action=fallback reasons=rewrite_suspicious")
        return RewrittenQuery(text=original, used_history=False)
    return rewritten


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def _blocked_response(
    *,
    body: QueryRequest,
    decision: GuardDecision,
    session: AsyncSession,
    conv_id: UUID,
    is_new_conversation: bool,
    ha: HubAccess,
    question: str,
    asked_at: datetime,
    stream_mode: str,
    request_id: str | None = None,
) -> QueryResponse | StreamingResponse:
    """Answer a blocked request without retrieval or any model call, and store the turn.

    The redacted question and a refusal are persisted so the conversation reads naturally.
    The response never names the rule that fired.
    """
    result = blocked_answer(decision)
    assistant_msg_id = await _persist_turn(
        session,
        conv_id=conv_id,
        is_new_conversation=is_new_conversation,
        hub_id=ha.access.hub_id,
        user_id=ha.auth.user_id,
        question=question,
        asked_at=asked_at,
        result=result,
        standalone_question=question,
        guard=decision,
        request_id=request_id,
    )
    response = _build_query_response(result, conversation_id=conv_id, message_id=assistant_msg_id)
    if not body.stream:
        return response

    async def _blocked_stream() -> AsyncIterator[str]:
        yield _format_sse(
            "meta",
            {
                "conversation_id": str(conv_id),
                "context_chunk_ids": [],
                "stream_mode": stream_mode,
            },
        )
        yield _format_sse("final", response.model_dump(mode="json"))

    return StreamingResponse(
        _blocked_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post(
    "/hubs/{hub_id}/query",
    response_model=QueryResponse,
    summary="Query a hub with cited answers (JSON or SSE)",
    description=(
        "Execute retrieval-augmented generation scoped to the caller's hub and ACL tags. "
        "When `stream=true`, returns `text/event-stream` with `status` (stage `retrieving`, "
        "`generating` or `checking`; validated mode only), `meta` (carries `stream_mode`), "
        "`token` (answer text deltas), `final` (authoritative `QueryResponse`), `error`, and "
        "`: keep-alive` comment lines. In `validated` mode (the default) tokens are cut from the "
        "answer after the guards ran and equal `final.answer`. In `provisional` mode tokens are "
        "the model's raw text, may include unvalidated citation markers, and `final` replaces "
        "them."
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
    """Answer a question against a hub, persisting conversation turns.

    The request's trace is opened here. A streamed answer keeps it open: the stream generator ends
    it when the stream ends or is cancelled (rules/08).
    """
    route = getattr(request.scope.get("route"), "path", "/v1/hubs/{hub_id}/query")
    rt = RequestTrace.start(
        request_id=getattr(request.state, "request_id", ""),
        route=route,
        method=request.method,
        hub_id=str(ha.access.hub_id),
        user_id=ha.auth.user_id,
        stream_mode=request.app.state.rag_service.stream_mode,
    )
    try:
        response = await _answer_query(request, body, ha, session, rt)
    except BaseException as exc:
        rt.finish(exc=exc)
        raise
    if rt.state is not None and rt.state.deferred:
        return response
    rt.finish(status_code=200)
    return response


async def _answer_query(
    request: Request,
    body: QueryRequest,
    ha: HubAccess,
    session: AsyncSession,
    rt: RequestTrace,
) -> QueryResponse | StreamingResponse:
    """The body of ``query_hub``: guard, rewrite, retrieve, generate, store."""
    settings: Settings = request.app.state.settings
    rag_service: RagService = request.app.state.rag_service
    rewriter: QueryRewriter = request.app.state.query_rewriter
    guard: InputGuard = request.app.state.input_guard
    session_factory: async_sessionmaker[AsyncSession] = request.app.state.session_factory
    redis_client: Any = request.app.state.redis_client
    online_eval: OnlineEvaluator | None = getattr(request.app.state, "online_eval", None)
    request_id: str = getattr(request.state, "request_id", "")

    # Abuse quotas (D-154): daily budget, then the org's conversation and message limits. Before
    # any model work, so a refused request costs a counter and two count queries.
    await enforce_query_quotas(
        session,
        redis_client,
        settings,
        ha.auth,
        new_conversation=body.conversation_id is None,
    )

    # Every user text passes the guard first. From here on only the redacted text is used:
    # stored, titled, rewritten, retrieved, prompted and logged (D-089, D-090).
    with span("guard_input"):
        decision = await guard.check(body.question, request_id=request_id)
    question = decision.redacted_text
    record_guard(
        "input",
        decision.action.value,
        reason_codes=decision.reason_codes,
        rule_ids=decision.rule_ids,
        latency_ms=decision.latency_ms,
        entities=sum(e.count for e in decision.entities),
    )
    # A blocked question is withheld in traces as it is in storage (D-120, D-131).
    note(
        query_redacted=guard.screen_for_storage(question)
        if decision.action == GuardAction.block
        else question
    )

    conv_repo = ConversationRepository(session)
    history_turns: list[HistoryTurn] = []
    focus_document_id: UUID | None = None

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
        history_turns = [_history_turn(m) for m in recent]
        focus_document_id = _focus_document_id(recent)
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

    if decision.blocked:
        return await _blocked_response(
            body=body,
            decision=decision,
            session=session,
            conv_id=conv_id,
            is_new_conversation=is_new_conversation,
            ha=ha,
            # A blocked question is stored the way feedback comments are: an injection is
            # withheld, so it never becomes a title or history for the next turn's rewrite
            # (audit round 2, F4; D-120).
            question=guard.screen_for_storage(question),
            asked_at=asked_at,
            stream_mode=rag_service.stream_mode,
            request_id=request_id,
        )

    # The rewrite is an LLM call too, so it spends the same QUERY_TIMEOUT_SECONDS budget as
    # retrieval and generation instead of running outside it.
    budget_start = time.monotonic()

    if not body.stream:
        user_slot, answer_slot = await _acquire_answer_slots(
            redis_client, ha.auth.user_id, settings
        )
        # Every model call below shares this one deadline, so retries and fallbacks cannot
        # outlast the query budget (D-148).
        deadline_token = set_request_deadline(settings.QUERY_TIMEOUT_SECONDS)
        degradation.begin()  # a fallback or degraded stage keeps this answer out of the cache
        try:
            with span("rewrite"):
                rewritten = await asyncio.wait_for(
                    rewriter.rewrite(question, history_turns),
                    timeout=settings.QUERY_TIMEOUT_SECONDS,
                )
            rewritten = _safe_rewrite(guard, rewritten, question)
            _trace_rewrite(guard, rewritten)
            result, answer_trace = await asyncio.wait_for(
                rag_service.ask_detailed(
                    rewritten.text, ha.access, focus_document_id=focus_document_id
                ),
                timeout=_remaining_budget(budget_start, settings.QUERY_TIMEOUT_SECONDS),
            )
        except TimeoutError as exc:
            raise _timeout_error() from exc
        finally:
            reset_request_deadline(deadline_token)
            with anyio.CancelScope(shield=True):
                await _release_answer_slots(redis_client, ha.auth.user_id, user_slot, answer_slot)

        assistant_msg_id = await _persist_turn(
            session,
            conv_id=conv_id,
            is_new_conversation=is_new_conversation,
            hub_id=ha.access.hub_id,
            user_id=ha.auth.user_id,
            question=question,
            asked_at=asked_at,
            result=result,
            standalone_question=rewritten.text,
            guard=decision,
            request_id=request_id,
            online_eval=online_eval,
            cache_hit=answer_trace.cache_hit,
        )
        return _build_query_response(
            result,
            conversation_id=conv_id,
            message_id=assistant_msg_id,
        )

    # Streaming SSE path: take the concurrency slot, then open the stream at once. The rewrite
    # runs inside the stream (audit L4), so the response headers and keep-alives go out while a
    # slow follow-up rewrite is still running instead of after it.
    user_id = ha.auth.user_id
    stream_slot = await _acquire_stream_slot(redis_client, user_id, settings)
    try:
        user_answer_slot, answer_slot = await _acquire_answer_slots(redis_client, user_id, settings)
    except ApiError:
        if stream_slot == "taken":
            await _release_stream_slot(redis_client, user_id)
        raise
    slots = _StreamSlots(redis_client, user_id, stream_slot, answer_slot, user_answer_slot)
    if rt.state is not None:
        rt.state.deferred = True  # the stream below ends the trace

    async def _event_stream() -> AsyncIterator[str]:
        rt.activate()
        stream_done = False
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        start_time = budget_start
        standalone: list[str] = []  # set by the producer once the rewrite is done
        first_token: list[float] = []  # seconds from request start to the first token event

        async def _produce() -> None:
            # This task has its own context, so the deadline set here covers only this stream.
            set_request_deadline(_remaining_budget(start_time, settings.QUERY_TIMEOUT_SECONDS))
            degradation.begin()
            try:
                try:
                    with span("rewrite"):
                        rewritten = await asyncio.wait_for(
                            rewriter.rewrite(question, history_turns),
                            timeout=_remaining_budget(start_time, settings.QUERY_TIMEOUT_SECONDS),
                        )
                except TimeoutError:
                    await queue.put(("timeout", None))
                    return
                rewritten = _safe_rewrite(guard, rewritten, question)
                standalone.append(rewritten.text)
                _trace_rewrite(guard, rewritten)
                async for ev_kind, ev_payload in rag_service.ask_stream(
                    rewritten.text, ha.access, focus_document_id=focus_document_id
                ):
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
                    stream_done = True
                    note(outcome="error", error_code="timeout", status_code=504)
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
                        stream_done = True
                        note(outcome="error", error_code="timeout", status_code=504)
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
                            "context_chunk_ids": [str(c) for c in trace.context_chunk_ids()],
                            "stream_mode": rag_service.stream_mode,
                        },
                    )
                elif ev_kind == "status":
                    yield _format_sse("status", {"stage": str(ev_payload)})
                elif ev_kind == "token":
                    if not first_token:
                        mark_first_token()
                        first_token.append(time.monotonic() - start_time)
                        logger.info(
                            "stream first_token mode=%s ttft_ms=%.0f",
                            rag_service.stream_mode,
                            first_token[0] * 1000.0,
                        )
                    yield _format_sse("token", {"text": str(ev_payload)})
                elif ev_kind == "final":
                    result_obj, final_trace = ev_payload
                    assert isinstance(result_obj, AnswerResult)
                    async with session_factory() as persist_session:
                        assistant_msg_id = await _persist_turn(
                            persist_session,
                            conv_id=conv_id,
                            is_new_conversation=is_new_conversation,
                            hub_id=ha.access.hub_id,
                            user_id=user_id,
                            question=question,
                            asked_at=asked_at,
                            result=result_obj,
                            standalone_question=standalone[0],
                            guard=decision,
                            request_id=request_id,
                            online_eval=online_eval,
                            cache_hit=final_trace.cache_hit,
                        )
                    final_resp = _build_query_response(
                        result_obj,
                        conversation_id=conv_id,
                        message_id=assistant_msg_id,
                    )
                    stream_done = True
                    yield _format_sse("final", final_resp.model_dump(mode="json"))
                elif ev_kind == "timeout":
                    stream_done = True
                    note(outcome="error", error_code="timeout", status_code=504)
                    yield _format_sse(
                        "error",
                        error_envelope(
                            code=ErrorCode.timeout,
                            message="Query generation timed out.",
                            request_id=request_id,
                        )["error"],
                    )
                    break
                elif ev_kind == "error":
                    logger.exception("SSE query stream error", exc_info=ev_payload)
                    # Same code as the JSON path: "timeout" for a model timeout,
                    # "upstream_error" for other model failures, else "internal_error".
                    err_code, _status, err_message = llm_error_response_parts(ev_payload)
                    stream_done = True
                    note(outcome="error", error_code=str(err_code.value), status_code=_status)
                    yield _format_sse(
                        "error",
                        error_envelope(
                            code=err_code,
                            message=err_message,
                            request_id=request_id,
                        )["error"],
                    )
                    break
                elif ev_kind == "done":
                    stream_done = True
                    break
        finally:
            with anyio.CancelScope(shield=True):
                if not producer.done():
                    producer.cancel()
                await asyncio.gather(producer, return_exceptions=True)
                await slots.release()
                if not stream_done:
                    # The client went away or the stream was cancelled before it finished.
                    note(outcome="cancelled")
                rt.finish(status_code=200)

    return _SlotStreamingResponse(
        _event_stream(),
        slots,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
