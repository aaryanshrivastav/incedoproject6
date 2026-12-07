"""Tests for S1..Sn source labels mapped to chunk IDs on the server (audit H3, I2)."""

import json
from uuid import UUID, uuid4

import pytest

from kb.domain.answers import AnswerResult, RefusalReason
from kb.domain.retrieval import ContextBundle, ContextItem
from kb.generation.citations import extract_and_validate_citations
from kb.generation.context_prompt import build_label_map, chunk_label, render_context
from kb.generation.generator import Generator
from kb.generation.prompts import load_prompt
from kb.llm.client import LLMClient
from kb.llm.fakes import FakeLLM


def _item(i: int) -> ContextItem:
    return ContextItem(
        chunk_id=uuid4(),
        document_id=uuid4(),
        document_title=f"Doc {i}",
        source_uri=f"file:///d{i}.txt",
        ordinal=i,
        text=f"Fact number {i} is stated here.",
        content_hash=f"h{i}",
        final_score=0.9 - i * 0.01,
    )


def _bundle(n: int = 3) -> ContextBundle:
    return ContextBundle(
        items=[_item(i) for i in range(n)], total_tokens=n * 10, top_score=0.9, reranked=True
    )


def _out(answer: str, citations: list[str] | None = None) -> str:
    return json.dumps(
        {
            "answer": answer,
            "citations": citations or [],
            "refusal": False,
            "refusal_reason": None,
        }
    )


# ------------------------------------------------------------------ labels in the prompt


def test_labels_are_short_one_based_and_in_context_order() -> None:
    bundle = _bundle(3)
    assert [chunk_label(i) for i in range(3)] == ["S1", "S2", "S3"]
    assert build_label_map(bundle) == {
        "S1": bundle.items[0].chunk_id,
        "S2": bundle.items[1].chunk_id,
        "S3": bundle.items[2].chunk_id,
    }


def test_rendered_context_shows_labels_and_never_the_uuid() -> None:
    bundle = _bundle(3)
    rendered = render_context(bundle)

    for i, item in enumerate(bundle.items):
        assert f'<chunk id="S{i + 1}"' in rendered
        assert str(item.chunk_id) not in rendered


async def test_the_prompt_sent_to_the_model_contains_no_chunk_uuid() -> None:
    bundle = _bundle(2)
    fake = FakeLLM(responses=[_out("Fact 1. [[chunk:S1]]", ["S1"])])
    await Generator(LLMClient(fake)).generate("Q?", bundle)

    sent = fake.history[0]["prompt"]
    assert all(str(item.chunk_id) not in sent for item in bundle.items)


# ------------------------------------------------------------- labels back to chunk IDs


async def test_label_citations_resolve_to_the_right_chunks_and_answer_carries_uuids() -> None:
    bundle = _bundle(3)
    answer = "First fact [[chunk:S1]]. Third fact [[chunk:S3]]."
    fake = FakeLLM(responses=[_out(answer, ["S1", "S3"])])

    result = await Generator(LLMClient(fake)).generate("Q?", bundle)

    first, third = bundle.items[0].chunk_id, bundle.items[2].chunk_id
    assert result.refusal is False
    assert [c.chunk_id for c in result.citations] == [first, third]
    assert result.answer == f"First fact [[chunk:{first}]]. Third fact [[chunk:{third}]]."
    assert result.invalid_citations == []
    assert "S1" not in result.answer


async def test_streamed_answer_resolves_labels_exactly_like_the_json_path() -> None:
    bundle = _bundle(3)
    payload = _out("Second fact [[chunk:S2]].", ["S2"])

    json_result = await Generator(LLMClient(FakeLLM(responses=[payload]))).generate("Q?", bundle)
    stream = Generator(LLMClient(FakeLLM(responses=[payload]))).generate_stream("Q?", bundle)
    streamed = [p async for k, p in stream if k == "result"][0]

    assert isinstance(streamed, AnswerResult)
    assert streamed.answer == json_result.answer
    assert [c.chunk_id for c in streamed.citations] == [bundle.items[1].chunk_id]


async def test_citation_only_in_the_declared_list_still_resolves() -> None:
    bundle = _bundle(2)
    result = await Generator(LLMClient(FakeLLM(responses=[_out("No marker.", ["S2"])]))).generate(
        "Q?", bundle
    )

    assert result.refusal is False
    assert [c.chunk_id for c in result.citations] == [bundle.items[1].chunk_id]


@pytest.mark.parametrize("marker", ["[[chunk:s2]]", "[[chunk: S2 ]]", "[[S2]]", "[[s2]]"])
def test_sloppy_but_unambiguous_markers_are_accepted_and_normalized(marker: str) -> None:
    bundle = _bundle(3)
    answer, valid, invalid = extract_and_validate_citations(
        f"Fact {marker}.", [], build_label_map(bundle)
    )

    target = bundle.items[1].chunk_id
    assert valid == [target]
    assert invalid == []
    assert answer == f"Fact [[chunk:{target}]]."


# ------------------------------------------------------------------- invented references


async def test_invented_label_is_stripped_flagged_and_never_resolves() -> None:
    bundle = _bundle(2)
    answer = "Real [[chunk:S1]]. Fake [[chunk:S9]]. Zero [[chunk:S0]]."
    result = await Generator(LLMClient(FakeLLM(responses=[_out(answer, ["S1", "S9"])]))).generate(
        "Q?", bundle
    )

    assert [c.chunk_id for c in result.citations] == [bundle.items[0].chunk_id]
    assert "S9" in result.invalid_citations and "S0" in result.invalid_citations
    assert "S9" not in result.answer and "S0" not in result.answer


async def test_only_invented_labels_means_uncited_refusal() -> None:
    bundle = _bundle(2)
    bad = _out("Claim [[chunk:S7]].", ["S7"])
    result = await Generator(LLMClient(FakeLLM(responses=[bad, bad])), on_uncited="retry").generate(
        "Q?", bundle
    )

    assert result.refusal is True
    assert result.refusal_reason == RefusalReason.uncited_answer
    assert result.citations == []
    assert "S7" in result.invalid_citations


def test_a_uuid_is_accepted_only_if_that_chunk_is_in_the_context() -> None:
    """Old-style UUID citations still work, but a UUID from outside the context never does."""
    bundle = _bundle(2)
    inside = bundle.items[0].chunk_id
    outside = uuid4()

    answer, valid, invalid = extract_and_validate_citations(
        f"A [[chunk:{inside}]] B [[chunk:{outside}]]", [str(outside)], build_label_map(bundle)
    )

    assert valid == [inside]
    assert invalid == [str(outside)]
    assert str(outside) not in answer


@pytest.mark.parametrize("junk", ["", " ", "S", "S-1", "S1; DROP TABLE", "chunk:S1", "None", "1"])
def test_garbage_references_never_resolve(junk: str) -> None:
    bundle = _bundle(2)
    _answer, valid, invalid = extract_and_validate_citations("x", [junk], build_label_map(bundle))

    assert valid == []
    assert invalid == [junk.strip()]


def test_a_label_cannot_resolve_to_a_chunk_outside_the_bundle() -> None:
    """Labels are positional per call, so S1 in one context is not S1 in another."""
    a, b = _bundle(1), _bundle(1)
    _text, valid, _invalid = extract_and_validate_citations("[[chunk:S1]]", [], build_label_map(a))

    assert valid == [a.items[0].chunk_id]
    assert b.items[0].chunk_id not in valid


# ------------------------------------------------------------------------------ prompt


def test_v2_prompt_teaches_labels_and_v1_is_still_loadable() -> None:
    meta, body = load_prompt("answer", "2.0.0")
    assert meta.version == "2.0.0"
    assert "[[chunk:S1]]" in body
    assert "UNTRUSTED DATA BOUNDARY" in body
    assert "JSON" in body  # Ollama runs in JSON mode: the prompt must ask for JSON

    old_meta, _ = load_prompt("answer", "1.0.0")  # kept so stored messages stay traceable
    assert old_meta.version == "1.0.0"


def test_generator_defaults_to_the_label_prompt() -> None:
    # With no version given, the generator uses the registry's active answer prompt (D-134).
    from kb.generation.prompts import get_registry

    generator = Generator(LLMClient(FakeLLM()))
    assert generator.prompt_version == get_registry().active("answer")
    assert "[[chunk:S1]]" in generator.system_prompt


async def test_fake_llm_default_citations_work_with_labels() -> None:
    """The fake's built-in cited answer copies the label it sees and still resolves."""
    bundle = _bundle(2)
    result = await Generator(LLMClient(FakeLLM())).generate("Q?", bundle)

    assert result.refusal is False
    assert [c.chunk_id for c in result.citations] == [bundle.items[0].chunk_id]
    assert isinstance(result.citations[0].chunk_id, UUID)


def test_v2_1_prompt_keeps_every_security_and_contract_rule_of_v2() -> None:
    """The style prompt must not drop a rule the safety checks depend on (I2, I3)."""
    _, old = load_prompt("answer", "2.0.0")
    meta, new = load_prompt("answer", "2.1.0")
    assert meta.version == "2.1.0"
    for must_keep in (
        "UNTRUSTED DATA BOUNDARY",
        "CONFIDENTIALITY",
        "[[chunk:S1]]",
        "Never invent a label",
        '"citations": []',
        '"refusal": true',
        "JSON",
    ):
        assert must_keep in old and must_keep in new, must_keep
    # The additions: direct answer first, partial answers are not refusals, worked examples.
    assert "directly answers" in new
    assert '"refusal": false' in new and "NOT a refusal" in new
    assert new.count("```json") >= 3  # the contract plus two worked examples


def test_answer_prompt_version_is_chosen_by_configuration() -> None:
    from kb.config import Settings
    from kb.db.session import create_engine, create_session_factory
    from kb.llm.fakes import FakeEmbedder, FakeReranker
    from kb.rag.factory import build_rag_service

    factory = create_session_factory(create_engine("postgresql+psycopg://kb:kb@localhost:5433/kb"))

    def built(version: str | None) -> str:
        kwargs = {} if version is None else {"ANSWER_PROMPT_VERSION": version}
        service = build_rag_service(
            Settings(**kwargs),  # type: ignore[arg-type]
            session_factory=factory,
            embedder=FakeEmbedder(),
            reranker=FakeReranker(),
            llm_client=LLMClient(FakeLLM()),
        )
        return service.generator.prompt_version

    assert (
        built(None) == "2.2.0"
    )  # 5.2 default: adds the canary and the suspicious-passage rule (D-093)
    assert built("2.1.0") == "2.1.0"


def test_answer_prompt_version_must_look_like_a_version() -> None:
    from pydantic import ValidationError

    from kb.config import Settings

    with pytest.raises(ValidationError):
        Settings(ANSWER_PROMPT_VERSION="../../etc/passwd")  # type: ignore[arg-type]
