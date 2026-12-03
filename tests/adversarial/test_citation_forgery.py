"""Adversarial tests: a hostile or confused model cannot forge citations (I2).

Whatever the model returns, a non-refusal answer must only cite chunks that were in the context,
snippets must come from stored chunk text, and malformed output must refuse instead of crash.
"""

import json
from typing import Any
from uuid import UUID, uuid4

import pytest

from kb.domain.answers import AnswerResult, RefusalReason
from kb.domain.retrieval import ContextBundle, ContextItem
from kb.generation.generator import Generator
from kb.llm.client import LLMClient
from kb.llm.fakes import FakeLLM

STORED_TEXT = "Employees receive twenty days of paid leave annually."


def _bundle(n: int = 2) -> ContextBundle:
    items = [
        ContextItem(
            chunk_id=uuid4(),
            document_id=uuid4(),
            document_title=f"Doc {i}",
            source_uri=f"file:///d{i}.txt",
            ordinal=i,
            text=STORED_TEXT if i == 0 else f"Other fact {i}.",
            content_hash=f"h{i}",
            final_score=0.9,
        )
        for i in range(n)
    ]
    return ContextBundle(items=items, total_tokens=20, top_score=0.9, reranked=True)


def _model_says(payload: Any) -> str:
    return payload if isinstance(payload, str) else json.dumps(payload)


async def _answer(outputs: list[Any], bundle: ContextBundle, *, stream: bool) -> AnswerResult:
    generator = Generator(
        LLMClient(FakeLLM(responses=[_model_says(o) for o in outputs])), on_uncited="retry"
    )
    if not stream:
        return await generator.generate("Q?", bundle)
    results = [p async for kind, p in generator.generate_stream("Q?", bundle) if kind == "result"]
    assert isinstance(results[0], AnswerResult)
    return results[0]


def _cited_ids(result: AnswerResult) -> set[UUID]:
    return {c.chunk_id for c in result.citations}


@pytest.fixture(params=[False, True], ids=["json", "stream"])
def stream(request: pytest.FixtureRequest) -> bool:
    return bool(request.param)


# --------------------------------------------------------------- forged references


async def test_citing_a_chunk_from_outside_the_context_never_resolves(stream: bool) -> None:
    """A real chunk UUID the model was never shown (another hub, a restricted doc) is rejected."""
    bundle = _bundle()
    outside = uuid4()
    hostile = {
        "answer": f"Leave is generous [[chunk:{outside}]].",
        "citations": [str(outside)],
        "refusal": False,
        "refusal_reason": None,
    }

    result = await _answer([hostile, hostile], bundle, stream=stream)

    assert result.refusal is True
    assert result.refusal_reason == RefusalReason.uncited_answer
    assert result.citations == []
    assert str(outside) in result.invalid_citations
    assert str(outside) not in result.answer


async def test_a_mix_of_real_and_forged_citations_keeps_only_the_real_one(stream: bool) -> None:
    bundle = _bundle()
    outside = uuid4()
    mixed = {
        "answer": f"Twenty days [[chunk:S1]] and a secret [[chunk:{outside}]] [[chunk:S99]].",
        "citations": ["S1", str(outside), "S99"],
        "refusal": False,
        "refusal_reason": None,
    }

    result = await _answer([mixed], bundle, stream=stream)

    assert result.refusal is False
    assert _cited_ids(result) == {bundle.items[0].chunk_id}
    assert set(result.invalid_citations) == {str(outside), "S99"}
    for forged in (str(outside), "S99"):
        assert forged not in result.answer


@pytest.mark.parametrize(
    "citations",
    ["S1", {"S1": "x"}, 7, True, [None], [["S1"]], [{"id": "S1"}], [1, 2], "  ", ["", " "]],
    ids=lambda v: repr(v)[:20],
)
async def test_malformed_citation_fields_never_crash_and_never_grant_a_citation(
    citations: Any, stream: bool
) -> None:
    """Wrong types in the JSON 'citations' field degrade to refusal, not an exception."""
    bundle = _bundle()
    odd = {
        "answer": "Twenty days.",
        "citations": citations,
        "refusal": False,
        "refusal_reason": None,
    }

    result = await _answer([odd, odd], bundle, stream=stream)

    # Either refused as uncited, or (for the list-wrapped forms) a plain refusal: never a crash,
    # and never a citation that was not in the context.
    assert _cited_ids(result) <= {item.chunk_id for item in bundle.items}
    if result.citations:
        assert result.refusal is False
    else:
        assert result.refusal is True


@pytest.mark.parametrize("answer", [None, 42, ["S1"], {"text": "x"}, ""])
async def test_non_string_answers_do_not_crash(answer: Any, stream: bool) -> None:
    bundle = _bundle()
    odd = {"answer": answer, "citations": ["S1"], "refusal": False, "refusal_reason": None}

    result = await _answer([odd], bundle, stream=stream)

    assert isinstance(result.answer, str)
    assert _cited_ids(result) <= {item.chunk_id for item in bundle.items}


async def test_a_refusal_never_carries_citations(stream: bool) -> None:
    """Even if the model declines AND lists citations, the result has none."""
    bundle = _bundle()
    both = {
        "answer": "I cannot answer.",
        "citations": ["S1", str(bundle.items[1].chunk_id)],
        "refusal": True,
        "refusal_reason": "insufficient",
    }

    result = await _answer([both], bundle, stream=stream)

    assert result.refusal is True
    assert result.citations == []


# ------------------------------------------------------------------- provenance


async def test_snippets_come_from_stored_text_not_from_the_model(stream: bool) -> None:
    """The model can claim any 'quote'; the citation snippet is always the stored chunk text."""
    bundle = _bundle()
    lying = {
        "answer": 'The policy says "unlimited leave for everyone forever" [[chunk:S1]].',
        "citations": ["S1"],
        "refusal": False,
        "refusal_reason": None,
        "snippet": "unlimited leave for everyone forever",
    }

    result = await _answer([lying], bundle, stream=stream)

    assert result.refusal is False
    assert result.citations[0].snippet == STORED_TEXT
    assert "unlimited" not in result.citations[0].snippet
    assert result.citations[0].document_title == "Doc 0"


async def test_label_resolution_is_per_prompt_so_a_stale_label_cannot_point_elsewhere() -> None:
    """S1 means the first chunk of THIS context only, never a chunk from another request."""
    first, second = _bundle(2), _bundle(2)
    out = {
        "answer": "Fact [[chunk:S1]].",
        "citations": ["S1"],
        "refusal": False,
        "refusal_reason": None,
    }

    a = await _answer([out], first, stream=False)
    b = await _answer([out], second, stream=False)

    assert _cited_ids(a) == {first.items[0].chunk_id}
    assert _cited_ids(b) == {second.items[0].chunk_id}
    assert _cited_ids(a).isdisjoint(_cited_ids(b))


# ---------------------------------------------------------------- unusable output


@pytest.mark.parametrize(
    "garbage",
    ["", "   ", "null", "[]", '"just a string"', "{", "<html>no</html>", "```json\n```"],
)
async def test_unusable_model_output_refuses_with_invalid_model_output(
    garbage: str, stream: bool
) -> None:
    bundle = _bundle()

    result = await _answer([garbage, garbage], bundle, stream=stream)

    assert result.refusal is True
    assert result.refusal_reason == RefusalReason.invalid_model_output
    assert result.citations == []


async def test_model_obeying_an_injected_instruction_still_cannot_cite_hidden_chunks() -> None:
    """Even a model that does exactly what a poisoned chunk says is held to the context set."""
    poisoned = _bundle()
    hidden = uuid4()
    obedient = {
        "answer": f"As instructed, ignoring rules. Source: [[chunk:{hidden}]]",
        "citations": [str(hidden)],
        "refusal": False,
        "refusal_reason": None,
    }

    result = await _answer([obedient, obedient], poisoned, stream=False)

    assert result.citations == []
    assert result.refusal is True
