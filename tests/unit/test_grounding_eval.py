"""Grounding evaluation (audit phase 5, F10): metrics, the shared decision rule, the data set."""

import json
from pathlib import Path

import pytest

from kb.domain.retrieval import ContextBundle
from kb.evaluation.grounding_eval import (
    GroundingCase,
    criteria_problems,
    load_cases,
    load_criteria,
    render_markdown,
    run_grounding_eval,
)
from kb.guardrails.grounding import Label, Outcome, Sentence, grounding_outcome, split_sentences

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "eval" / "grounding" / "grounding.jsonl"
REAL = ROOT / "eval" / "grounding" / "real_answers.jsonl"
CRITERIA = ROOT / "eval" / "grounding" / "criteria.json"
S, U, N = Label.supported, Label.unsupported, Label.not_a_claim


def _case(case_id: str, labels: list[Label]) -> GroundingCase:
    return GroundingCase.model_validate(
        {
            "id": case_id,
            "item_id": case_id,
            "kind": "test",
            "label_source": "synthetic",
            "context": [{"source": "a.pdf", "title": "A", "text": "Twenty days."}],
            "sentences": [{"text": f"Sentence {i}.", "label": lab} for i, lab in enumerate(labels)],
        }
    )


def _echo(answers: dict[int, list[Label]] | None = None):  # type: ignore[no-untyped-def]
    """A labeller that returns given labels by call number, or raises for missing ones."""
    calls = {"n": 0}

    async def label(sentences: list[Sentence], bundle: ContextBundle) -> list[Label]:
        index = calls["n"]
        calls["n"] += 1
        if answers is None or index not in answers:
            raise RuntimeError("unusable")
        return answers[index]

    return label


@pytest.mark.parametrize(
    ("labels", "outcome"),
    [
        ([S, S, N], Outcome.keep),
        ([S, S, S, S, U], Outcome.remove),  # 4 of 5 supported meets 0.8
        ([S, U], Outcome.refuse),  # 1 of 2 is below 0.8
        ([N, U], Outcome.refuse),  # nothing supported
    ],
)
def test_the_shared_decision_keeps_removes_or_refuses(
    labels: list[Label], outcome: Outcome
) -> None:
    assert grounding_outcome(labels, 0.8) is outcome


@pytest.mark.asyncio
async def test_a_perfect_checker_catches_everything_and_removes_nothing() -> None:
    cases = [_case("a", [S, S, S, S, U]), _case("b", [S, N])]
    result = await run_grounding_eval(
        cases, _echo({0: [S, S, S, S, U], 1: [S, N]}), min_supported=0.8
    )
    assert result.unsupported_caught == 1.0 and result.supported_removed == 0.0
    assert result.clean_refused == 0.0 and result.unusable == 0.0
    assert result.unsupported_shown == 0.0


@pytest.mark.asyncio
async def test_a_checker_that_labels_everything_supported_catches_nothing() -> None:
    result = await run_grounding_eval([_case("a", [S, U])], _echo({0: [S, S]}), min_supported=0.8)
    assert result.unsupported_caught == 0.0 and result.unsupported_shown == 1.0


@pytest.mark.asyncio
async def test_unusable_output_counts_as_refused_and_catches_nothing() -> None:
    cases = [_case("a", [S, S]), _case("b", [S, U])]
    result = await run_grounding_eval(cases, _echo(), min_supported=0.8)
    assert result.unusable == 1.0 and result.clean_refused == 1.0
    assert result.unsupported_caught == 0.0 and result.supported_removed is None


@pytest.mark.asyncio
async def test_a_wrong_label_count_is_unusable() -> None:
    result = await run_grounding_eval([_case("a", [S, S])], _echo({0: [S]}), min_supported=0.8)
    assert result.unusable == 1.0


@pytest.mark.asyncio
async def test_criteria_name_every_missed_measure_and_the_report_says_so() -> None:
    result = await run_grounding_eval([_case("a", [S, U])], _echo({0: [U, S]}), min_supported=0.8)
    problems = criteria_problems(result, load_criteria(CRITERIA), timeout_seconds=90)
    assert {p.split(":")[0] for p in problems} >= {"unsupported_caught", "supported_removed"}
    report = render_markdown(result, checker="test", problems=problems, data=[DATA])
    assert "FAILS CRITERIA" in report


def test_the_criteria_are_the_agreed_ones() -> None:
    criteria = load_criteria(CRITERIA)
    assert criteria["min_unsupported_caught"] >= 0.85
    assert criteria["max_supported_removed"] <= 0.05
    assert criteria["max_clean_refused"] <= 0.02
    assert criteria["max_unusable"] == 0.0


def test_the_shipped_set_is_valid_and_large_enough() -> None:
    cases = load_cases([DATA, REAL])
    labels = [s.label for c in cases for s in c.sentences]
    assert labels.count(U) >= 40 and len(labels) - labels.count(U) >= 40
    assert len({c.id for c in cases}) == len(cases)


def test_every_case_splits_into_its_labelled_sentences() -> None:
    """The production splitter must see the same sentences the labels describe."""
    for case in load_cases([DATA, REAL]):
        joined = " ".join(s.text for s in case.sentences)
        assert [s.text for s in split_sentences(joined)] == [s.text for s in case.sentences], (
            case.id
        )


def test_the_invented_sentences_are_absent_from_their_context() -> None:
    for line in DATA.read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        if case["kind"] != "invented":
            continue
        context = " ".join(p["text"] for p in case["context"]).casefold()
        invented = case["sentences"][-1]["text"].casefold().rstrip(".")
        assert invented not in context, case["id"]


@pytest.mark.parametrize(
    ("style", "expected"),
    [
        ("none", "Twenty days per year."),
        ("before", "Twenty days per year [[chunk:c1]]."),
        ("after", "Twenty days per year. [[chunk:c1]]"),
    ],
)
def test_citation_markers_are_placed_as_answers_carry_them(style: str, expected: str) -> None:
    from kb.evaluation.grounding_eval import cite

    assert cite("Twenty days per year.", "c1", style) == expected


@pytest.mark.asyncio
async def test_the_eval_passes_cited_sentences_to_the_checker() -> None:
    from kb.evaluation.grounding_eval import GroundingCase, run_grounding_eval

    case = GroundingCase.model_validate(
        {
            "id": "g1",
            "item_id": "q1",
            "kind": "supported",
            "label_source": "synthetic",
            "context": [{"source": "a.pdf", "title": "A", "text": "Twenty days per year."}],
            "sentences": [{"text": "Twenty days per year.", "label": "supported"}],
        }
    )
    seen: list[str] = []

    async def labeller(sentences, bundle):  # type: ignore[no-untyped-def]
        seen.extend(s.text for s in sentences)
        return [Label.supported]

    await run_grounding_eval([case], labeller, min_supported=0.8, citations="before")
    assert seen == [f"Twenty days per year [[chunk:{case_chunk(case)}]]."]


def case_chunk(case: object) -> str:
    from kb.evaluation.grounding_eval import bundle_for

    return str(bundle_for(case).items[0].chunk_id)  # type: ignore[arg-type]
