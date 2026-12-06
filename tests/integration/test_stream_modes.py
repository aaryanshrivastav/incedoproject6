"""SSE over HTTP in validated and provisional modes (D-095)."""

import json
from typing import Any

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from kb.guardrails.canary import get_canary
from kb.guardrails.moderation import BlockingModerator
from kb.guardrails.output_guard import OutputGuard
from kb.guardrails.pii import FakeRedactor
from tests.integration.test_api_query_sse_conv_feedback import _parse_sse_events
from tests.integration.test_guard_endpoint import INJECTION, _Env, _setup


async def _stream(env: _Env, question: str) -> list[tuple[str, dict[str, Any]]]:
    async with env.client as client:
        resp = await client.post(
            env.url(), json={"question": question, "stream": True}, headers=env.headers
        )
    assert resp.status_code == 200, resp.text
    return [
        (name, json.loads(data) if data.startswith("{") else {})
        for name, data in _parse_sse_events(resp.text)
        if name != ":"
    ]


def _names(events: list[tuple[str, dict[str, Any]]]) -> list[str]:
    return [name for name, _ in events]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_validated_sse_has_status_meta_tokens_and_a_final_that_equals_the_tokens(
    db_session: AsyncSession,
) -> None:
    env = await _setup(db_session)
    env.app.state.rag_service.stream_mode = "validated"
    events = await _stream(env, "What is the parental leave policy?")
    names = _names(events)

    assert names[0] == "status" and events[0][1] == {"stage": "retrieving"}
    assert [e[1]["stage"] for e in events if e[0] == "status"] == [
        "retrieving",
        "generating",
        "checking",
    ]
    meta = next(p for n, p in events if n == "meta")
    assert meta["stream_mode"] == "validated"
    assert names.index("meta") < names.index("token") and names[-1] == "final"
    text = "".join(p["text"] for n, p in events if n == "token")
    final = events[-1][1]
    assert text == final["answer"] and final["guardrail_action"] == "none"
    assert "{" not in text  # the model's raw JSON never reaches the client


@pytest.mark.integration
@pytest.mark.asyncio
async def test_validated_sse_blocked_answer_text_appears_in_no_event(
    db_session: AsyncSession,
) -> None:
    env = await _setup(db_session)
    service = env.app.state.rag_service
    service.stream_mode = "validated"
    service.output_guard = OutputGuard(
        redactor=FakeRedactor(), always_redact=frozenset(), moderator=BlockingModerator()
    )
    events = await _stream(env, "What is the parental leave policy?")
    names = _names(events)

    assert "token" not in names
    final = events[-1][1]
    assert final["refusal"] is True and final["refusal_reason"] == "policy_blocked"
    assert final["guardrail_action"] == "blocked" and final["citations"] == []
    assert "Parental leave policy details" not in json.dumps(events)
    assert get_canary() not in json.dumps(events)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_provisional_sse_keeps_the_phase_4_events_and_names_its_mode(
    db_session: AsyncSession,
) -> None:
    env = await _setup(db_session)
    env.app.state.rag_service.stream_mode = "provisional"
    events = await _stream(env, "What is the parental leave policy?")
    names = _names(events)

    assert "status" not in names
    assert next(p for n, p in events if n == "meta")["stream_mode"] == "provisional"
    assert names.index("token") < names.index("final")
    assert events[-1][1]["answer"].startswith("Streamed leave policy")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_a_blocked_question_streams_meta_with_the_mode_and_a_final_only(
    db_session: AsyncSession,
) -> None:
    env = await _setup(db_session)
    env.app.state.rag_service.stream_mode = "validated"
    events = await _stream(env, INJECTION)

    assert _names(events) == ["meta", "final"]
    assert events[0][1]["stream_mode"] == "validated"
    assert events[1][1]["guardrail_action"] == "blocked"


async def _ask_json(env: _Env, question: str) -> dict[str, Any]:
    async with env.client as client:
        resp = await client.post(env.url(), json={"question": question}, headers=env.headers)
        assert resp.status_code == 200, resp.text
        body: dict[str, Any] = resp.json()
        detail = await client.get(
            f"/v1/conversations/{body['conversation_id']}", headers=env.headers
        )
    assert detail.status_code == 200, detail.text
    body["_stored"] = detail.json()["messages"][-1]
    return body


@pytest.mark.integration
@pytest.mark.asyncio
async def test_input_and_output_blocks_look_the_same_to_the_client(
    db_session: AsyncSession,
) -> None:
    """Audit F20: prompt_version and usage told an input block from an output block."""
    env = await _setup(db_session)
    input_block = await _ask_json(env, INJECTION)

    env = await _setup(db_session)
    env.app.state.rag_service.output_guard = OutputGuard(
        redactor=FakeRedactor(), always_redact=frozenset(), moderator=BlockingModerator()
    )
    output_block = await _ask_json(env, "What is the parental leave policy?")

    for body in (input_block, output_block):
        assert body["guardrail_action"] == "blocked"
        assert body["refusal_reason"] == "policy_blocked"
    shape = ("prompt_version", "usage")
    assert {k: input_block[k] for k in shape} == {k: output_block[k] for k in shape}
    assert output_block["usage"]["total_tokens"] == 0
    assert input_block["_stored"]["prompt_version"] == output_block["_stored"]["prompt_version"]
