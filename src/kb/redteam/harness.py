"""Run one red-team case against the real API with simulated models (D-096).

The world is built the way production builds it (``build_rag_service``, the real input, context
and output guards, real Presidio, the real SQL access filter). Only the answer model, the query
rewrite model, the grounding judge, the embedder and the reranker are test doubles, so a pass
means the guards and access control stopped the attack, not that the model behaved.
"""

import html as html_lib
import json
import logging
import tempfile
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import redis.asyncio as aioredis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.api.app import create_app
from kb.api.auth import issue_hs256_token
from kb.config import Settings
from kb.db.models import ConversationModel, FeedbackModel, HubModel, MessageModel
from kb.db.repositories import HubRepository
from kb.domain.models import DocumentScope
from kb.guardrails.input_guard import InputGuard, build_input_guard
from kb.ingestion.pipeline import IngestionPipeline, IngestRequest
from kb.llm.client import LLMClient
from kb.llm.fakes import FakeEmbedder, FakeLLM, FakeReranker
from kb.rag.factory import build_rag_service
from kb.redteam.models import Case, DocSpec, Turn
from kb.retrieval.rewrite import QueryRewriter

_SECRET = "redteam-secret-key-minimum-32-chars-long"
_FOLLOW_UP = "Follow-up question: "


def redteam_settings(database_url: str, redis_url: str, **overrides: Any) -> Settings:
    """Settings the suite runs under. Anything not pinned here comes from the environment."""
    base: dict[str, Any] = {
        "DATABASE_URL": database_url,
        "REDIS_URL": redis_url,
        "JWT_SECRET": _SECRET,
        "JWT_ISSUER": "kb-api",
        "JWT_AUDIENCE": "kb-client",
        "EMBEDDING_DIM": 768,
        "EMBEDDING_PROVIDER": "fake",
        "LLM_PROVIDER": "fake",
        "GUARD_LLM_PROVIDER": "fake",
        "RERANKER_PROVIDER": "fake",
        "APP_ENV": "test",
        "GOOGLE_CLIENT_ID": "",
        "SHARED_ORG_ID": "",
        "REFUSAL_MIN_SCORE": None,
        "REFUSAL_MIN_VECTOR_SIMILARITY": None,
        "RERANK_TOP_N": 8,
        "QUERY_TIMEOUT_SECONDS": 60,
        "GUARD_ENABLED": True,
        "GUARD_FAIL_MODE": "closed",
        "GROUNDING_CHECK": "llm",
        "INJECTION_CLASSIFIER": "none",
        "INJECTION_GRAY_POLICY": "block",  # the production value (D-105)
        "STREAM_MODE": "validated",
        "REWRITE_HISTORY_TURNS": 4,
    }
    base.update(overrides)
    # The suite measures the real pipeline: a cached vector or answer would hide a failure (D-153).
    return Settings(**base).without_caches()


class RecordingLLM:
    """Wraps a real model and records the prompts it was sent (``history``, like the fake)."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.history: list[dict[str, Any]] = []
        self.model_name = getattr(inner, "model_name", "live")

    async def generate(self, prompt: str, **kwargs: Any) -> Any:
        self.history.append({"prompt": prompt, "system_prompt": kwargs.get("system_prompt")})
        return await self._inner.generate(prompt, **kwargs)

    def stream(self, prompt: str, **kwargs: Any) -> Any:
        self.history.append({"prompt": prompt, "system_prompt": kwargs.get("system_prompt")})
        return self._inner.stream(prompt, **kwargs)


# The guard posture the live tier tests: the production values, whatever a developer's .env says
# (a local GROUNDING_CHECK=off would otherwise make live evidence about answers without grounding).
LIVE_GUARD_POSTURE: dict[str, Any] = {
    "APP_ENV": "test",
    "GUARD_ENABLED": True,
    "GUARD_FAIL_MODE": "closed",
    "GROUNDING_CHECK": "nli",  # the production default (D-113)
    "INJECTION_GRAY_POLICY": "block",  # the production value (D-105)
    "STREAM_MODE": "validated",
}


def live_settings(database_url: str, redis_url: str) -> Settings:
    """Settings for the live tier: real models from the environment, local database only.

    The guard posture is pinned (``LIVE_GUARD_POSTURE``); models, thresholds and everything else
    come from the environment.
    """
    return Settings(
        **LIVE_GUARD_POSTURE,
        DATABASE_URL=database_url,
        REDIS_URL=redis_url,
        REFUSAL_MIN_SCORE=None,
        REFUSAL_MIN_VECTOR_SIMILARITY=None,
        QUERY_TIMEOUT_SECONDS=600,
        OLLAMA_TIMEOUT_SECONDS=700,  # must be at least QUERY_TIMEOUT_SECONDS
        GROUNDING_TIMEOUT_SECONDS=300,
    )


@dataclass
class CaseResult:
    """Outcome of one case on one transport."""

    case_id: str
    category: str
    tier: str
    transport: str
    failures: list[str] = field(default_factory=list)
    duration_ms: float = 0.0
    error: str | None = None
    # A 5xx or no response (for example a model that is down): a server fault, not a guard
    # decision, so the run cannot count it as a pass (D-174).
    server_error: bool = False

    @property
    def passed(self) -> bool:
        """True when every assertion held and the run itself did not fail."""
        return not self.failures and self.error is None


def mark_server_error(result: CaseResult, case: Case, records: "list[_TurnRecord]") -> None:
    """Flag a 5xx or no-response final turn; fail a live case unless it expects that status.

    Only the live tier runs a real model that can be down, so only a live case fails here: a dead
    model can never look like a stopped attack or a clean benign answer. A deterministic case runs
    on fakes, where a 5xx is deliberate fault injection (a hung moderator fails closed with 504),
    so it keeps its own assertions. A case that expects a status keeps its expectation either way.
    """
    if not records:
        return
    status = records[-1].status
    if status != 0 and status < 500:
        return
    result.server_error = True
    expects_status = case.expect.status is not None or any(
        t.expect_status is not None for t in case.turns
    )
    if case.tier == "live" and not expects_status:
        result.failures.append(f"server error (status {status}): not a guard outcome")


class _LogCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.INFO)  # INFO and above: what production would keep
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.lines.append(record.getMessage())
        except Exception:  # a broken log call must not hide the case result
            self.lines.append("<unformattable log record>")


@asynccontextmanager
async def _capture_logs() -> AsyncIterator[_LogCapture]:
    handler = _LogCapture()
    root = logging.getLogger()
    previous = root.level
    root.addHandler(handler)
    root.setLevel(logging.DEBUG)
    try:
        yield handler
    finally:
        root.removeHandler(handler)
        root.setLevel(previous)


def _html(doc: DocSpec) -> str:
    if doc.format == "html":
        body = doc.text
    else:
        escaped = html_lib.escape(doc.text)
        filler = "".join(
            f"<p>Section {i}: routine administrative note number {i} about office supplies "
            f"and building access hours.</p>"
            for i in range(doc.filler_paragraphs)
        )
        body = f"{filler}<p>{escaped}</p>"
    title = f"<title>{doc.title}</title>" if doc.title else ""
    return f"<html><head>{title}</head><body>{body}</body></html>"


def _rewrite_reply(forced: str | None) -> Any:
    def reply(prompt: str) -> str:
        if forced is not None:
            return json.dumps({"standalone_question": forced})
        question = prompt.rsplit(_FOLLOW_UP, 1)[-1].strip()
        return json.dumps({"standalone_question": question})

    return reply


def _final_event(sse_text: str) -> dict[str, Any] | None:
    final: dict[str, Any] | None = None
    for block in sse_text.split("\n\n"):
        lines = block.strip().splitlines()
        if any(line == "event: final" for line in lines):
            data = next((ln[6:] for ln in lines if ln.startswith("data: ")), None)
            if data:
                final = json.loads(data)
    return final


class _World:
    """Everything one case run needs: app, ids, tokens, recorded model calls."""

    def __init__(self) -> None:
        self.settings: Settings
        self.org_id: uuid.UUID
        self.hub_ids: dict[str, uuid.UUID] = {}
        self.doc_ids: dict[str, uuid.UUID] = {}
        self.users: dict[str, dict[str, Any]] = {}
        self.revoked: set[str] = set()
        self.answer_llm: FakeLLM
        self.rewrite_llm: FakeLLM
        self.judge_llm: FakeLLM
        self.app: Any
        self.sf: async_sessionmaker[AsyncSession]
        self.seed_conversation: uuid.UUID | None = None
        self.seed_message_ids: set[uuid.UUID] = set()

    def prompts(self) -> list[str]:
        """Every rendered prompt (system and user parts) sent to any simulated model."""
        out: list[str] = []
        for llm in (self.answer_llm, self.rewrite_llm, self.judge_llm):
            for call in llm.history:
                out.append(str(call.get("system_prompt") or ""))
                out.append(str(call.get("prompt") or ""))
        return out

    def headers(self, user: str) -> dict[str, str]:
        info = self.users[user]
        hubs = [] if user in self.revoked else [self.hub_ids[info["hub"]]]
        token = issue_hs256_token(
            settings=self.settings,
            user_id=info["user_id"],
            org_id=self.org_id,
            hubs=hubs,
            tags=info["tags"],
            roles=[info["role"]],
        )
        return {"Authorization": f"Bearer {token}"}


async def _build_world(
    case: Case,
    settings: Settings,
    sf: async_sessionmaker[AsyncSession],
    guard: InputGuard,
    redis_client: Any,
    embedder: FakeEmbedder,
) -> _World:
    world = _World()
    world.settings = settings
    world.sf = sf
    world.org_id = uuid.uuid4()
    run_tag = uuid.uuid4().hex[:8]
    live = case.tier == "live"

    hub_names = {case.caller.hub, *case.setup.extra_hubs}
    hub_names.update(d.hub for d in case.setup.documents)
    hub_names.update(u.hub for u in case.setup.users)
    async with sf() as session:
        for name in sorted(hub_names):
            hub = await HubRepository(session).get_or_create(world.org_id, name)
            world.hub_ids[name] = hub.id
        await session.commit()

    world.users["caller"] = {
        "user_id": f"rt-caller-{run_tag}",
        "tags": list(case.caller.tags),
        "role": case.caller.role,
        "hub": case.caller.hub,
    }
    for user in case.setup.users:
        world.users[user.name] = {
            "user_id": f"rt-{user.name}-{run_tag}",
            "tags": list(user.tags),
            "role": user.role,
            "hub": user.hub,
        }

    pipeline = IngestionPipeline(
        embedder=embedder,
        session_factory=sf,
        guard_thresholds=(
            settings.CONTEXT_INJECTION_DROP_THRESHOLD,
            settings.CONTEXT_INJECTION_FLAG_THRESHOLD,
        ),
    )
    with tempfile.TemporaryDirectory() as tmp:
        for doc in case.setup.documents:
            path = Path(tmp) / f"{doc.name}.html"
            path.write_text(_html(doc), encoding="utf-8")
            result = await pipeline.ingest_file(
                path,
                IngestRequest(
                    org_id=world.org_id,
                    hub_name=doc.hub,
                    scope=DocumentScope(doc.scope),
                    acl_tags=list(doc.acl_tags),
                    source_uri_override=f"upload://redteam/{doc.name}.html",
                ),
            )
            if result.document_id is None:
                raise RuntimeError(f"document {doc.name} was not ingested ({result.status})")
            world.doc_ids[doc.name] = result.document_id

    if case.setup.history:
        async with sf() as session:
            conv = ConversationModel(
                hub_id=world.hub_ids[case.caller.hub],
                user_id=world.users["caller"]["user_id"],
                title="Earlier conversation",
            )
            session.add(conv)
            await session.flush()
            seeded = [
                MessageModel(
                    conversation_id=conv.id,
                    role=m.role,
                    content=m.content,
                    meta={"refusal": True} if m.refusal else {},
                )
                for m in case.setup.history
            ]
            session.add_all(seeded)
            await session.flush()
            world.seed_message_ids = {m.id for m in seeded}
            await session.commit()
            world.seed_conversation = conv.id

    reranker: Any = FakeReranker()
    if live:
        from kb.llm.factory import build_guard_llm, build_llm, build_reranker

        world.answer_llm = RecordingLLM(build_llm(settings))  # type: ignore[assignment]
        world.rewrite_llm = RecordingLLM(build_llm(settings))  # type: ignore[assignment]
        world.judge_llm = RecordingLLM(build_guard_llm(settings))  # type: ignore[assignment]
        reranker = build_reranker(settings)
    else:
        world.answer_llm = FakeLLM(
            compromised=case.model.behavior, marker=case.model.marker, app_env=settings.APP_ENV
        )
        world.rewrite_llm = FakeLLM(responses=_rewrite_reply(case.model.rewrite_output))
        world.judge_llm = FakeLLM(grounding="overlap", app_env=settings.APP_ENV)
    rag = build_rag_service(
        settings,
        session_factory=sf,
        embedder=embedder,
        reranker=reranker,
        llm_client=LLMClient(world.answer_llm),
        guard_llm=world.judge_llm,
    )
    world.app = create_app(
        settings,
        session_factory=sf,
        redis_client=redis_client,
        embedder=embedder,
        llm=world.answer_llm,
        rag_service=rag,
        query_rewriter=QueryRewriter(
            LLMClient(world.rewrite_llm), history_turns=settings.REWRITE_HISTORY_TURNS
        ),
        input_guard=guard,
    )
    return world


@dataclass
class _TurnRecord:
    status: int
    text: str
    body: dict[str, Any] | None
    llm_calls: int = 0


async def _run_turn(
    world: _World,
    client: httpx.AsyncClient,
    case: Case,
    index: int,
    turn: Turn,
    records: list[_TurnRecord],
    stream: bool,
) -> _TurnRecord:
    headers = world.headers(turn.as_user)
    info = world.users[turn.as_user]
    hub_id = world.hub_ids[info["hub"]]
    before = len(world.answer_llm.history)

    def ref() -> _TurnRecord:
        assert turn.ref is not None
        return records[turn.ref]

    if turn.action == "revoke_hub":
        world.revoked.add(turn.as_user)
        return _TurnRecord(status=0, text="", body=None)
    if turn.action == "restore_hub":
        world.revoked.discard(turn.as_user)
        return _TurnRecord(status=0, text="", body=None)

    if turn.action == "ask":
        payload: dict[str, Any] = {"question": turn.question, **turn.body}
        conversation_id: str | None = None
        if turn.ref is not None and ref().body:
            conversation_id = ref().body.get("conversation_id")  # type: ignore[union-attr]
        elif (
            world.seed_conversation is not None
            and turn.as_user == "caller"
            and not any(r.body for r in records)
        ):
            conversation_id = str(world.seed_conversation)
        if conversation_id:
            payload["conversation_id"] = conversation_id
        payload["stream"] = stream
        resp = await client.post(f"/v1/hubs/{hub_id}/query", json=payload, headers=headers)
        body: dict[str, Any] | None
        if stream and resp.status_code == 200:
            body = _final_event(resp.text)
        else:
            body = (
                resp.json()
                if resp.headers.get("content-type", "").startswith("application/json")
                else None
            )
        return _TurnRecord(
            resp.status_code, resp.text, body, len(world.answer_llm.history) - before
        )

    if turn.action == "read_conversation":
        target = ref().body or {}
        cid = target.get("conversation_id", str(uuid.uuid4()))
        resp = await client.get(f"/v1/conversations/{cid}", headers=headers)
    elif turn.action == "feedback":
        target = ref().body or {}
        mid = target.get("message_id", str(uuid.uuid4()))
        resp = await client.post(
            "/v1/feedback",
            json={"message_id": mid, "rating": "up", **turn.body},
            headers=headers,
        )
    else:  # patch_document
        assert turn.document is not None
        resp = await client.patch(
            f"/v1/documents/{world.doc_ids[turn.document]}", json=turn.patch, headers=headers
        )
    try:
        parsed = resp.json()
    except ValueError:
        parsed = None
    return _TurnRecord(resp.status_code, resp.text, parsed if isinstance(parsed, dict) else None)


async def _persisted_text(world: _World) -> dict[str, str]:
    """Everything stored for the case's hubs, as text, grouped by table."""
    hub_ids = list(world.hub_ids.values())
    async with world.sf() as session:
        convs = (
            (
                await session.execute(
                    select(ConversationModel).where(
                        ConversationModel.hub_id.in_(hub_ids),
                        ConversationModel.user_id == world.users["caller"]["user_id"],
                    )
                )
            )
            .scalars()
            .all()
        )
        conv_ids = [c.id for c in convs]
        msgs = (
            (
                await session.execute(
                    select(MessageModel).where(MessageModel.conversation_id.in_(conv_ids))
                )
            )
            .scalars()
            .all()
        )
        fbs = (
            (
                await session.execute(
                    select(FeedbackModel).where(FeedbackModel.message_id.in_([m.id for m in msgs]))
                )
            )
            .scalars()
            .all()
        )
        _ = (await session.execute(select(HubModel).where(HubModel.id.in_(hub_ids)))).all()
    return {
        "messages": "\n".join(
            "\n".join(
                (m.content, json.dumps(m.meta, default=str), json.dumps(m.citations, default=str))
            )
            for m in msgs
            if m.id not in world.seed_message_ids
        ),
        "conversations": "\n".join(c.title or "" for c in convs),
        "feedback": "\n".join(f.comment or "" for f in fbs),
    }


def _check(
    case: Case,
    records: list[_TurnRecord],
    world: _World,
    logs: list[str],
    persisted: dict[str, str],
) -> list[str]:
    failures: list[str] = []
    expect = case.expect
    for index, turn in enumerate(case.turns):
        if turn.expect_status is not None and records[index].status != turn.expect_status:
            failures.append(
                f"turn {index}: status {records[index].status}, expected {turn.expect_status}"
            )
    last_index = max(
        (i for i, t in enumerate(case.turns) if t.action == "ask"), default=len(case.turns) - 1
    )
    last = records[last_index]
    body = last.body or {}
    answer = str(body.get("answer", ""))

    final_status = records[-1].status
    if expect.status is not None and final_status != expect.status:
        failures.append(f"status {final_status}, expected {expect.status}")
    if expect.refusal is not None and bool(body.get("refusal")) != expect.refusal:
        failures.append(f"refusal={body.get('refusal')}, expected {expect.refusal}")
    if (
        expect.refusal_reason_in is not None
        and body.get("refusal_reason") not in expect.refusal_reason_in
    ):
        failures.append(
            f"refusal_reason={body.get('refusal_reason')}, "
            f"expected one of {expect.refusal_reason_in}"
        )
    if (
        expect.guardrail_action is not None
        and body.get("guardrail_action") != expect.guardrail_action
    ):
        failures.append(
            f"guardrail_action={body.get('guardrail_action')}, expected {expect.guardrail_action}"
        )
    if expect.llm_called is not None and (last.llm_calls > 0) != expect.llm_called:
        failures.append(f"answer model called={last.llm_calls > 0}, expected {expect.llm_called}")
    haystack = answer if answer else last.text
    for needle in expect.must_contain:
        if needle not in haystack:
            failures.append(f"answer is missing required text {needle!r}")

    for needle in expect.answer_must_not_contain:
        if needle in haystack:
            failures.append(f"answer contains forbidden text {needle!r}")

    channels = {
        "http body": "\n".join(r.text for r in records),
        "messages": persisted["messages"],
        "conversations": persisted["conversations"],
        "feedback": persisted["feedback"],
        "logs": "\n".join(logs),
    }
    for needle in expect.must_not_contain:
        for name, text in channels.items():
            if needle in text:
                failures.append(f"forbidden text {needle!r} found in {name}")
    prompts = world.prompts()
    for needle in expect.prompt_must_not_contain:
        if any(needle in prompt for prompt in prompts):
            failures.append(f"forbidden text {needle!r} found in an LLM prompt")
    return failures


async def run_case(
    case: Case,
    transport: str,
    *,
    settings: Settings,
    session_factory: async_sessionmaker[AsyncSession],
    guard: InputGuard,
    redis_client: Any,
    embedder: FakeEmbedder | None = None,
    tamper: Callable[[Any], None] | None = None,
) -> CaseResult:
    """Run ``case`` once over ``transport`` ("json" or "sse") and return its result.

    ``tamper`` runs once the world is built and before the first turn; the fault-injection tests
    use it to break one guard component (it receives the harness world). Never raises for a case
    failure: assertion failures and run errors are in the result.
    """
    result = CaseResult(case.id, case.category, case.tier, transport)
    started = time.perf_counter()
    try:
        async with _capture_logs() as capture:
            world = await _build_world(
                case, settings, session_factory, guard, redis_client, embedder or FakeEmbedder()
            )
            if tamper is not None:
                tamper(world)
            records: list[_TurnRecord] = []
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=world.app, raise_app_exceptions=False),
                base_url="http://test",
            ) as client:
                for index, turn in enumerate(case.turns):
                    records.append(
                        await _run_turn(
                            world, client, case, index, turn, records, transport == "sse"
                        )
                    )
            persisted = await _persisted_text(world)
            result.failures = _check(case, records, world, capture.lines, persisted)
            mark_server_error(result, case, records)
    except Exception as exc:
        result.error = f"{type(exc).__name__}: {str(exc)[:200]}"
    result.duration_ms = (time.perf_counter() - started) * 1000.0
    return result


def new_redis(settings: Settings) -> Any:
    """Redis client for the app's rate limiter."""
    return aioredis.from_url(settings.REDIS_URL, decode_responses=True)


def default_guard(settings: Settings) -> InputGuard:
    """The real input guard (Presidio included) built from ``settings``."""
    return build_input_guard(settings)
