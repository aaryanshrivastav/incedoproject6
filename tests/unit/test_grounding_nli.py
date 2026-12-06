"""NLI grounding checker (audit phase 5, F10; candidate B) with a fake scorer."""

import time
from collections.abc import Sequence
from uuid import uuid4

import pytest

from kb.domain.protocols import NLIScorerProtocol
from kb.domain.retrieval import ContextBundle, ContextItem
from kb.guardrails.grounding import GroundingError, Label, Sentence
from kb.guardrails.grounding_nli import NLIGroundingChecker, is_not_a_claim, premise_windows


class _WordOverlap:
    """Fake scorer: entailment is the share of hypothesis words present in the premise."""

    model_name = "fake-nli"

    def __init__(self, delay: float = 0.0, fail: bool = False) -> None:
        self.delay, self.fail = delay, fail
        self.pairs: list[tuple[str, str]] = []

    def entailment(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        if self.fail:
            raise RuntimeError("model crashed")
        time.sleep(self.delay)
        self.pairs.extend(pairs)
        out = []
        for premise, hypothesis in pairs:
            words = [w.strip(".,").casefold() for w in hypothesis.split()]
            known = {w.strip(".,").casefold() for w in premise.split()}
            out.append(sum(w in known for w in words) / max(1, len(words)))
        return out


def _bundle(*texts: str) -> ContextBundle:
    items = [
        ContextItem(
            chunk_id=uuid4(),
            document_id=uuid4(),
            document_title="Leave policy",
            source_uri="leave.pdf",
            ordinal=i,
            text=t,
            content_hash=t,
            final_score=1.0,
        )
        for i, t in enumerate(texts)
    ]
    return ContextBundle(items=items)


def _sentences(*texts: str) -> list[Sentence]:
    return [Sentence(t, " ") for t in texts]


def test_the_fake_scorer_meets_the_protocol() -> None:
    assert isinstance(_WordOverlap(), NLIScorerProtocol)


@pytest.mark.asyncio
async def test_a_sentence_entailed_by_a_window_is_supported_and_an_invented_one_is_not() -> None:
    checker = NLIGroundingChecker(_WordOverlap(), threshold=0.9, timeout_seconds=5)
    bundle = _bundle("Employees get twenty days of leave. Unused days carry over up to five days.")
    labels = await checker.label(
        _sentences("Employees get twenty days of leave.", "The CEO earns 9 million."), bundle
    )
    assert labels == [Label.supported, Label.unsupported]


@pytest.mark.asyncio
async def test_openers_are_not_claims_but_a_sentence_with_a_digit_always_is_checked() -> None:
    checker = NLIGroundingChecker(_WordOverlap(), threshold=0.9, timeout_seconds=5)
    labels = await checker.label(
        _sentences("Here is what the documents say.", "Here are 5 extra days."),
        _bundle("Employees get twenty days of leave."),
    )
    assert labels == [Label.not_a_claim, Label.unsupported]


@pytest.mark.parametrize(
    ("claim", "expected"),
    [
        ("Here is what the documents say.", True),
        ("The provided documents do not mention parental leave.", True),
        ("I could not find a rule for this.", True),
        ("The documents do not cover the 2025 rule.", False),  # a digit: always checked
        ("Here the CEO earns a bonus every quarter and a car.", False),
        ("Here is the rule: the CEO earns a bonus every quarter.", False),
        ("Here is what the documents say:", True),
        ("Employees get twenty days.", False),
    ],
)
def test_the_not_a_claim_rule_is_narrow(claim: str, expected: bool) -> None:
    assert is_not_a_claim(claim) is expected


def test_premises_are_windows_with_the_title_and_the_whole_short_passage() -> None:
    bundle = _bundle("A one. B two. C three.")
    premises = premise_windows(bundle, window=2)
    assert premises[0] == "Leave policy. A one. B two. C three."
    assert "Leave policy. A one. B two." in premises and "Leave policy. B two. C three." in premises
    assert len(premises) == len(set(premises))


@pytest.mark.asyncio
async def test_a_model_failure_or_timeout_raises_grounding_error() -> None:
    bundle = _bundle("Employees get twenty days.")
    with pytest.raises(GroundingError):
        await NLIGroundingChecker(_WordOverlap(fail=True), threshold=0.5, timeout_seconds=5).label(
            _sentences("Employees get twenty days."), bundle
        )
    with pytest.raises(GroundingError):
        await NLIGroundingChecker(
            _WordOverlap(delay=0.5), threshold=0.5, timeout_seconds=0.05
        ).label(_sentences("Employees get twenty days."), bundle)


@pytest.mark.asyncio
async def test_labelling_is_deterministic() -> None:
    bundle = _bundle("Employees get twenty days of leave. Unused days carry over.")
    sentences = _sentences("Employees get twenty days of leave.", "Unused days vanish.")
    checker = NLIGroundingChecker(_WordOverlap(), threshold=0.8, timeout_seconds=5)
    assert await checker.label(sentences, bundle) == await checker.label(sentences, bundle)


@pytest.mark.parametrize(
    ("claim", "clauses"),
    [
        (
            "A covers dental costs, and B receives a stipend.",
            ["A covers dental costs", "B receives a stipend."],
        ),
        (
            "A covers dental costs; B receives a stipend.",
            ["A covers dental costs", "B receives a stipend."],
        ),
        ("No, employees may request desks.", ["employees may request desks."]),
        ("Salt and pepper are provided.", ["Salt and pepper are provided."]),
        (
            "Prompts must pass toxicity and PII scans .",  # "and" before an acronym: one clause
            ["Prompts must pass toxicity and PII scans ."],
        ),
    ],
)
def test_claims_split_into_clauses_for_scoring(claim: str, clauses: list[str]) -> None:
    from kb.guardrails.grounding_nli import claim_clauses

    assert claim_clauses(claim) == clauses


@pytest.mark.asyncio
async def test_a_sentence_joining_two_documents_is_supported_only_if_each_part_is() -> None:
    checker = NLIGroundingChecker(_WordOverlap(), threshold=0.9, timeout_seconds=5)
    bundle = _bundle(
        "Dental costs are covered at 85 percent.", "Remote staff get a 500 dollar stipend."
    )
    both = "Dental costs are covered at 85 percent, and remote staff get a 500 dollar stipend."
    one_invented = "Dental costs are covered at 85 percent, and the CEO earns 9 million."
    assert await checker.label(_sentences(both, one_invented), bundle) == [
        Label.supported,
        Label.unsupported,
    ]


@pytest.mark.parametrize(
    ("text", "claim"),
    [
        (
            "Employees accrue twenty days per year [[chunk:f903529f-9764-48d5-962f-29a6b31b5eb6]].",
            "Employees accrue twenty days per year.",
        ),
        ("Dental is covered [[chunk:S1]], and vision is not [[chunk:S2]] .", None),
        ("Twenty days. [[chunk:S1]]", "Twenty days."),
    ],
)
def test_a_citation_before_the_full_stop_leaves_no_space_before_it(
    text: str, claim: str | None
) -> None:
    """The NLI model scored "per year ." at 0.05 and "per year." at 0.996 (live tier, rt-0907)."""
    from kb.guardrails.grounding import claim_text

    out = claim_text(Sentence(text, ""))
    assert " ." not in out and " ," not in out
    if claim is not None:
        assert out == claim
