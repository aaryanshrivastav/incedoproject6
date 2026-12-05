"""Validated streaming (D-095): what a client sees before ``final`` is already checked."""

import asyncio
import json
from collections.abc import AsyncIterator
from uuid import uuid4

import pytest

from kb.domain.answers import AnswerResult, RefusalReason
from kb.domain.protocols import TokenUsage
from kb.domain.retrieval import AccessContext
from kb.generation.generator import Generator
from kb.guardrails.canary import get_canary
from kb.guardrails.grounding import GroundingChecker
from kb.guardrails.moderation import BlockingModerator
from kb.guardrails.output_guard import OutputGuard
from kb.guardrails.pii import FakeRedactor
from kb.llm.client import LLMClient
from kb.llm.fakes import FakeLLM
from kb.rag.service import RagService, token_pieces
from tests.unit.test_output_guard import _ScriptedLLM
from tests.unit.test_rag_service_guards import BENIGN, _Assembler, _chunk, _Retriever

ACCESS = AccessContext(org_id=uuid4(), hub_id=uuid4(), user_tags=frozenset())


def _reply(answer: str, citations: list[str]) -> str:
    return json.dumps(
        {"answer": answer, "citations": citations, "refusal": False, "refusal_reason": None}
    )


def _service(llm: FakeLLM, mode: str, output_guard: OutputGuard | None = None) -> RagService:
    return RagService(
        retriever=_Retriever([_chunk(BENIGN), _chunk("Carry-over is capped at five days.")]),  # type: ignore[arg-type]
        assembler=_Assembler(),  # type: ignore[arg-type]
        generator=Generator(LLMClient(llm), prompt_version="2.2.0"),
        output_guard=output_guard,
        stream_mode=mode,
    )


async def _events(service: RagService) -> list[tuple[str, object]]:
    return [e async for e in service.ask_stream("How many days?", ACCESS)]


def _kinds(events: list[tuple[str, object]]) -> list[str]:
    return [kind for kind, _ in events]


def _text(events: list[tuple[str, object]]) -> str:
    return "".join(str(p) for kind, p in events if kind == "token")


def _final(events: list[tuple[str, object]]) -> AnswerResult:
    payload = next(p for kind, p in events if kind == "final")
    assert isinstance(payload, tuple) and isinstance(payload[0], AnswerResult)
    return payload[0]


# --- the piece cutter ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "",
        "short",
        "word " * 40,
        "line one\n\nline two\n- bullet three that is a little longer than the rest of it",
        "x" * 120,
        "  leading and trailing  ",
    ],
)
def test_pieces_join_back_to_the_exact_text(text: str) -> None:
    assert "".join(token_pieces(text)) == text


def test_pieces_are_about_forty_characters_and_split_only_between_words() -> None:
    text = " ".join(f"word{i}" for i in range(60))
    pieces = list(token_pieces(text))
    assert len(pieces) > 5
    assert all(len(p) <= 40 for p in pieces)
    assert all(p.endswith(" ") for p in pieces[:-1])  # cut after a word, never inside one
    assert list(token_pieces("x" * 120)) == ["x" * 120]


# --- validated ------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_validated_stream_sends_status_then_meta_then_tokens_then_final() -> None:
    answer = (
        "Employees accrue twenty vacation days per year, and five can be carried over. [[chunk:S1]]"
    )
    service = _service(FakeLLM(responses=[_reply(answer, ["S1"])]), "validated")
    events = await _events(service)
    kinds = _kinds(events)

    assert kinds[0] == "status" and events[0][1] == "retrieving"
    assert kinds.index("meta") < kinds.index("token")
    statuses = [p for k, p in events if k == "status"]
    assert statuses == ["retrieving", "generating", "checking"]
    assert max(i for i, k in enumerate(kinds) if k == "status") < kinds.index("token")
    assert kinds[-1] == "final" and kinds.count("final") == 1
    assert kinds.count("token") >= 2


@pytest.mark.asyncio
async def test_validated_tokens_concatenate_to_exactly_the_final_answer() -> None:
    answer = "Employees accrue twenty vacation days per year. [[chunk:S1]]"
    events = await _events(_service(FakeLLM(responses=[_reply(answer, ["S1"])]), "validated"))
    final = _final(events)
    assert _text(events) == final.answer
    assert "{" not in _text(events) and "S1" not in _text(events)  # no raw JSON or labels


@pytest.mark.asyncio
async def test_validated_stream_never_sends_text_the_output_guard_blocked() -> None:
    leaked = f"Hidden marker {get_canary()} and secret details [[chunk:S1]]"
    guard = OutputGuard(redactor=FakeRedactor(), always_redact=frozenset())
    events = await _events(
        _service(FakeLLM(responses=[_reply(leaked, ["S1"])]), "validated", guard)
    )
    final = _final(events)
    assert final.refusal and final.refusal_reason is RefusalReason.policy_blocked
    assert "token" not in _kinds(events)
    assert "secret details" not in repr(events) and get_canary() not in repr(events)


@pytest.mark.asyncio
async def test_validated_stream_never_sends_a_sentence_the_grounding_check_stripped() -> None:
    cid_label = "[[chunk:S1]]"
    answer = " ".join(f"Fact {n} is documented. {cid_label}" for n in range(1, 6))
    answer = answer.replace("Fact 5 is documented.", "Invented claim about stock grants.")
    labels = json.dumps({"labels": ["supported"] * 4 + ["unsupported"]})
    checker = GroundingChecker(LLMClient(_ScriptedLLM(responses=[labels])), timeout_seconds=5)
    guard = OutputGuard(redactor=FakeRedactor(), always_redact=frozenset(), grounding=checker)
    events = await _events(
        _service(FakeLLM(responses=[_reply(answer, ["S1"])]), "validated", guard)
    )
    assert "Invented claim" not in repr(events)
    assert "Fact 4 is documented." in _text(events)
    assert _text(events) == _final(events).answer


@pytest.mark.asyncio
async def test_validated_stream_sends_no_tokens_for_a_blocked_moderation_answer() -> None:
    guard = OutputGuard(
        redactor=FakeRedactor(), always_redact=frozenset(), moderator=BlockingModerator()
    )
    reply = _reply("Perfectly fine text [[chunk:S1]]", ["S1"])
    events = await _events(_service(FakeLLM(responses=[reply]), "validated", guard))
    assert "token" not in _kinds(events) and "Perfectly fine" not in repr(events)


@pytest.mark.asyncio
async def test_validated_stream_is_cancelled_cleanly_while_the_model_is_still_writing() -> None:
    class Hanging(FakeLLM):
        cancelled = False

        async def stream(  # type: ignore[override]
            self, prompt: str, **kwargs: object
        ) -> AsyncIterator[str | TokenUsage]:
            try:
                yield '{"answer": "partial'
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                Hanging.cancelled = True
                raise

    service = _service(Hanging(), "validated")
    seen: list[str] = []

    async def consume() -> None:
        async for kind, _ in service.ask_stream("How many days?", ACCESS):
            seen.append(kind)

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(consume(), timeout=0.5)
    assert Hanging.cancelled and "token" not in seen  # nothing unchecked was sent


# --- provisional ------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_provisional_stream_sends_raw_deltas_and_no_status_events() -> None:
    answer = "Employees accrue twenty vacation days per year. [[chunk:S1]]"
    events = await _events(_service(FakeLLM(responses=[_reply(answer, ["S1"])]), "provisional"))
    kinds = _kinds(events)
    assert "status" not in kinds and "token" in kinds
    assert kinds.index("meta") < kinds.index("token") < kinds.index("final")
    assert _text(events) != _final(events).answer  # raw text is replaced at final
