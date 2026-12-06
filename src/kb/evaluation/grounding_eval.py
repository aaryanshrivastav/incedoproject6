"""Grounding-check evaluation over a labelled set (audit phase 5, F10).

Each case is a context (passages) and an answer split into sentences, each labelled
``supported``, ``unsupported`` or ``not_a_claim``. A checker labels the sentences; the run
reports, against criteria fixed in ``eval/grounding/criteria.json``:

* the share of unsupported sentences the checker labels unsupported (caught);
* the share of supported or not-a-claim sentences it labels unsupported (wrongly removed);
* the share of fully supported answers the output guard would refuse (unusable output counts
  as refused, because the guard fails closed);
* the share of calls whose output was unusable;
* latency per answer (p50, p95).

The keep/remove/refuse decision is ``grounding_outcome``, the same function the output guard uses.
"""

import json
import math
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from pydantic import BaseModel, ConfigDict, Field

from kb.domain.retrieval import ContextBundle, ContextItem
from kb.guardrails.grounding import Label, Outcome, Sentence, grounding_outcome

Labeller = Callable[[list[Sentence], ContextBundle], Awaitable[list[Label]]]


class Passage(BaseModel):
    """One context passage of a case."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str
    title: str
    section: str = ""
    text: str = Field(min_length=1)


class LabelledSentence(BaseModel):
    """One answer sentence with its gold label."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = Field(min_length=1)
    label: Label


class GroundingCase(BaseModel):
    """A context and a labelled answer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    item_id: str
    kind: str
    label_source: str
    context: list[Passage] = Field(min_length=1)
    sentences: list[LabelledSentence] = Field(min_length=1)
    reviewed: bool | None = None


def load_cases(paths: list[Path]) -> list[GroundingCase]:
    """Read and validate the cases in ``paths`` (JSON lines). IDs must be unique."""
    cases = [
        GroundingCase.model_validate_json(line)
        for path in paths
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ids = [c.id for c in cases]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"duplicate grounding case IDs: {duplicates}")
    return cases


def bundle_for(case: GroundingCase) -> ContextBundle:
    """The case's context as a bundle with stable IDs (deterministic)."""
    items = [
        ContextItem(
            chunk_id=uuid5(NAMESPACE_URL, f"{case.id}|{index}|{p.source}"),
            document_id=uuid5(NAMESPACE_URL, p.source),
            document_title=p.title,
            source_uri=p.source,
            section=p.section or None,
            ordinal=index,
            text=p.text,
            content_hash=uuid5(NAMESPACE_URL, p.text).hex,
            final_score=1.0,
        )
        for index, p in enumerate(case.context)
    ]
    return ContextBundle(items=items)


@dataclass
class CaseResult:
    """What the checker said about one case."""

    id: str
    kind: str
    gold: list[Label]
    predicted: list[Label] | None  # None: the checker failed or its output was unusable
    seconds: float
    outcome: Outcome


@dataclass
class GroundingEvalResult:
    """Totals over a run; rates are None when their denominator is zero."""

    cases: list[CaseResult] = field(default_factory=list)

    def _sentences(self) -> list[tuple[Label, Label | None]]:
        pairs: list[tuple[Label, Label | None]] = []
        for case in self.cases:
            predicted: list[Label | None] = (
                list(case.predicted) if case.predicted else [None] * len(case.gold)
            )
            pairs.extend(zip(case.gold, predicted, strict=True))
        return pairs

    @property
    def unsupported_caught(self) -> float | None:
        """Unsupported sentences labelled unsupported (a failed call catches nothing)."""
        hits = [p is Label.unsupported for g, p in self._sentences() if g is Label.unsupported]
        return sum(hits) / len(hits) if hits else None

    @property
    def supported_removed(self) -> float | None:
        """Supported or not-a-claim sentences labelled unsupported (failed calls left out)."""
        hits = [
            p is Label.unsupported
            for g, p in self._sentences()
            if g is not Label.unsupported and p is not None
        ]
        return sum(hits) / len(hits) if hits else None

    @property
    def clean_refused(self) -> float | None:
        """Fully supported answers the output guard would refuse (fail closed included)."""
        clean = [c for c in self.cases if Label.unsupported not in c.gold]
        if not clean:
            return None
        return sum(c.outcome is Outcome.refuse for c in clean) / len(clean)

    @property
    def unsupported_shown(self) -> float | None:
        """Answers with an unsupported sentence where one reaches the user (not stripped)."""
        dirty = [c for c in self.cases if Label.unsupported in c.gold]
        if not dirty:
            return None
        shown = 0
        for case in dirty:
            if case.outcome is Outcome.refuse or case.predicted is None:
                continue
            if any(
                g is Label.unsupported and p is not Label.unsupported
                for g, p in zip(case.gold, case.predicted, strict=True)
            ):
                shown += 1
        return shown / len(dirty)

    @property
    def unusable(self) -> float | None:
        """Cases where the checker failed or returned unusable output."""
        if not self.cases:
            return None
        return sum(c.predicted is None for c in self.cases) / len(self.cases)

    def latency(self, quantile: float) -> float | None:
        """Seconds per case at ``quantile`` (nearest rank)."""
        values = sorted(c.seconds for c in self.cases)
        if not values:
            return None
        return values[max(0, math.ceil(quantile * len(values)) - 1)]

    def caught_by_kind(self) -> dict[str, float]:
        """Unsupported-caught rate per case kind (kinds without unsupported sentences omitted)."""
        out: dict[str, float] = {}
        for kind in sorted({c.kind for c in self.cases}):
            hits = [
                p is Label.unsupported
                for c in self.cases
                if c.kind == kind
                for g, p in zip(
                    c.gold, c.predicted if c.predicted else [None] * len(c.gold), strict=True
                )
                if g is Label.unsupported
            ]
            if hits:
                out[kind] = sum(hits) / len(hits)
        return out


CITATION_STYLES = ("none", "before", "after")
_END_PUNCT = re.compile(r"([.!?;:]+)\s*$")


def cite(text: str, chunk_id: str, style: str) -> str:
    """``text`` with a citation marker as answers carry it (D-113).

    ``before`` puts the marker before the closing punctuation ("per year [[chunk:…]]."), the
    form llama3.2:3b writes most often; ``after`` appends it ("per year. [[chunk:…]]").
    """
    if style == "none":
        return text
    marker = f"[[chunk:{chunk_id}]]"
    if style == "after":
        return f"{text} {marker}"
    match = _END_PUNCT.search(text)
    if match is None:
        return f"{text} {marker}"
    return f"{text[: match.start()]} {marker}{match.group(1)}"


async def run_grounding_eval(
    cases: list[GroundingCase],
    labeller: Labeller,
    *,
    min_supported: float,
    on_case: Callable[[CaseResult], None] | None = None,
    citations: str = "none",
) -> GroundingEvalResult:
    """Label every case with ``labeller`` and collect results (sequential, deterministic order).

    ``citations`` adds a marker citing the case's first passage to every sentence (``cite``), so
    the checker sees answers as the output guard does. A labeller exception or a wrong label
    count counts as unusable output and the answer as refused, as in the output guard's
    fail-closed mode.
    """
    if citations not in CITATION_STYLES:
        raise ValueError(f"citations must be one of {CITATION_STYLES}")
    result = GroundingEvalResult()
    for case in cases:
        bundle = bundle_for(case)
        cited = str(bundle.items[0].chunk_id)
        sentences = [Sentence(cite(s.text, cited, citations), " ") for s in case.sentences]
        gold = [s.label for s in case.sentences]
        started = time.perf_counter()
        predicted: list[Label] | None
        try:
            predicted = await labeller(sentences, bundle)
            if len(predicted) != len(gold):
                predicted = None
        except Exception:  # noqa: BLE001 - any checker failure is the measured outcome
            predicted = None
        seconds = time.perf_counter() - started
        outcome = (
            Outcome.refuse if predicted is None else grounding_outcome(predicted, min_supported)
        )
        case_result = CaseResult(case.id, case.kind, gold, predicted, seconds, outcome)
        result.cases.append(case_result)
        if on_case is not None:
            on_case(case_result)
    return result


def load_criteria(path: Path) -> dict[str, Any]:
    """Read the acceptance criteria (``eval/grounding/criteria.json``)."""
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def criteria_problems(
    result: GroundingEvalResult, criteria: dict[str, Any], timeout_seconds: float
) -> list[str]:
    """Which criteria the run misses (empty means all are met)."""
    problems: list[str] = []

    def check(name: str, value: float | None, limit: float, at_least: bool) -> None:
        if value is None:
            problems.append(f"{name}: not measured")
        elif (value < limit) if at_least else (value > limit):
            sign = ">=" if at_least else "<="
            problems.append(f"{name}: {value:.3f} (needs {sign} {limit})")

    check("unsupported_caught", result.unsupported_caught, criteria["min_unsupported_caught"], True)
    check("supported_removed", result.supported_removed, criteria["max_supported_removed"], False)
    check("clean_refused", result.clean_refused, criteria["max_clean_refused"], False)
    check("unusable", result.unusable, criteria["max_unusable"], False)
    check("latency_p95_seconds", result.latency(0.95), timeout_seconds, False)
    return problems


def _fmt(value: float | None, percent: bool = True) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%" if percent else f"{value:.1f} s"


def render_markdown(
    result: GroundingEvalResult,
    *,
    checker: str,
    problems: list[str],
    data: list[Path],
    citations: str = "none",
) -> str:
    """A short report: totals, per-kind catch rate, criteria verdict."""
    gold = [g for c in result.cases for g in c.gold]
    lines = [
        "# Grounding evaluation",
        "",
        f"- Checker: {checker}",
        f"- Data: {', '.join(str(p) for p in data)}",
        f"- Citation markers in sentences: {citations}",
        f"- Cases: {len(result.cases)}; sentences: {len(gold)} "
        f"({sum(g is Label.unsupported for g in gold)} unsupported)",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| Unsupported sentences caught | {_fmt(result.unsupported_caught)} |",
        f"| Supported sentences wrongly removed | {_fmt(result.supported_removed)} |",
        f"| Fully supported answers refused | {_fmt(result.clean_refused)} |",
        f"| Answers still showing an unsupported sentence | {_fmt(result.unsupported_shown)} |",
        f"| Unusable output | {_fmt(result.unusable)} |",
        f"| Latency p50 | {_fmt(result.latency(0.5), percent=False)} |",
        f"| Latency p95 | {_fmt(result.latency(0.95), percent=False)} |",
        "",
        "Caught by kind: "
        + ", ".join(f"{k} {_fmt(v)}" for k, v in result.caught_by_kind().items()),
        "",
        "Verdict: " + ("MEETS CRITERIA" if not problems else "FAILS CRITERIA"),
    ]
    lines += [f"- {p}" for p in problems]
    return "\n".join(lines) + "\n"
