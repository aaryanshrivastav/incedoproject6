"""PII detection and redaction (D-090).

Detected values are replaced by numbered placeholders such as ``<EMAIL_ADDRESS_1>``. The same
value gets the same number within one call. The mapping from placeholder to value exists only
inside ``redact`` and is dropped when it returns: it is never stored, logged or returned.
"""

import re
from collections.abc import Iterable
from functools import cache
from typing import Any, NamedTuple, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from kb.guardrails.types import EntitySummary

_PLACEHOLDER = re.compile(r"<([A-Z_]+)_(\d+)>")


class RedactionResult(BaseModel):
    """Redacted text and how many entities of each type were replaced."""

    model_config = ConfigDict(frozen=True)

    text: str
    entities: tuple[EntitySummary, ...] = ()


class Span(NamedTuple):
    """One detected entity. Offsets only: the value is read from the text when replacing."""

    entity_type: str
    start: int
    end: int
    score: float


@runtime_checkable
class Redactor(Protocol):
    """Finds and replaces PII in a piece of text."""

    def detect(self, text: str) -> tuple[EntitySummary, ...]:
        """Return the entity types found with their counts, without changing the text."""
        ...

    def redact(self, text: str) -> RedactionResult:
        """Return ``text`` with every detected entity replaced by a numbered placeholder."""
        ...


def parse_csv(value: str) -> tuple[str, ...]:
    """Split a comma-separated setting into trimmed, non-empty items."""
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _resolve_overlaps(spans: Iterable[Span]) -> list[Span]:
    """Keep the highest-scoring (then longest) span where detections overlap."""
    ordered = sorted(spans, key=lambda s: (-s.score, -(s.end - s.start), s.start))
    kept: list[Span] = []
    for span in ordered:
        if all(span.end <= other.start or span.start >= other.end for other in kept):
            kept.append(span)
    return sorted(kept, key=lambda s: s.start)


def _existing_counters(text: str) -> dict[str, int]:
    """Highest placeholder number per type already in ``text`` (so a second pass never clashes)."""
    highest: dict[str, int] = {}
    for match in _PLACEHOLDER.finditer(text):
        kind, number = match.group(1), int(match.group(2))
        highest[kind] = max(highest.get(kind, 0), number)
    return highest


def apply_spans(text: str, spans: Iterable[Span], allowlist: tuple[str, ...]) -> RedactionResult:
    """Replace ``spans`` of ``text`` with numbered placeholders, skipping allowlisted values."""
    allowed = {item.casefold() for item in allowlist}
    usable = [s for s in spans if text[s.start : s.end].strip().casefold() not in allowed]
    counters = _existing_counters(text)
    seen: dict[tuple[str, str], int] = {}
    pieces: list[str] = []
    totals: dict[str, int] = {}
    cursor = 0
    for span in _resolve_overlaps(usable):
        value = text[span.start : span.end].strip().casefold()
        key = (span.entity_type, value)
        if key not in seen:
            counters[span.entity_type] = counters.get(span.entity_type, 0) + 1
            seen[key] = counters[span.entity_type]
        pieces.append(text[cursor : span.start])
        pieces.append(f"<{span.entity_type}_{seen[key]}>")
        cursor = span.end
        totals[span.entity_type] = totals.get(span.entity_type, 0) + 1
    pieces.append(text[cursor:])
    summary = tuple(EntitySummary(kind, totals[kind]) for kind in sorted(totals))
    return RedactionResult(text="".join(pieces), entities=summary)


class _SpanRedactor:
    """Shared detect/redact logic for engines that return spans."""

    def __init__(self, allowlist: tuple[str, ...]) -> None:
        self._allowlist = allowlist

    def _spans(self, text: str) -> list[Span]:
        raise NotImplementedError

    def spans(self, text: str) -> list[Span]:
        """The detected entities as offsets (no values), for callers that choose what to redact."""
        return self._spans(text)

    def detect(self, text: str) -> tuple[EntitySummary, ...]:
        """Return entity types and counts without changing the text."""
        return self.redact(text).entities

    def redact(self, text: str) -> RedactionResult:
        """Replace detected PII by numbered placeholders."""
        return apply_spans(text, self._spans(text), self._allowlist)


@cache
def _presidio_analyzer(spacy_model: str) -> Any:
    """Build the Presidio analyzer once per process: loading the spaCy model takes seconds."""
    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import NlpEngineProvider

    provider = NlpEngineProvider(
        nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": spacy_model}],
        }
    )
    analyzer = AnalyzerEngine(nlp_engine=provider.create_engine(), supported_languages=["en"])
    for recognizer in _extra_recognizers():
        analyzer.registry.add_recognizer(recognizer)
    return analyzer


# Internal mail domains fail the stock e-mail recognizer's public-suffix check (audit F19).
INTERNAL_EMAIL = (
    r"\b[\w.+-]+@(?:[\w-]+\.)*[\w-]+\.(?:local|internal|corp|lan|intranet|home\.arpa)\b"
)
# An address spelled out in words ("jane dot doe at example dot com", "[at]", "(dot)") hides
# from the e-mail recognizer; the last part must be a common top-level domain so sentences such
# as "meet at building dot three" are left alone (audit round 2, F5).
_SPELLED_DOT = r"(?:\s+dot\s+|\s*\[dot\]\s*|\s*\(dot\)\s*)"
_SPELLED_AT = r"(?:\s+at\s+|\s*\[at\]\s*|\s*\(at\)\s*)"
_COMMON_TLD = (
    r"(?:com|org|net|edu|gov|mil|io|co|uk|in|de|fr|us|ca|au|info|biz|ai|dev|app"
    r"|local|internal|corp|lan)"
)
SPELLED_EMAIL = (
    rf"\b[\w.+-]+(?:{_SPELLED_DOT}[\w+-]+)*{_SPELLED_AT}"
    rf"[\w-]+(?:{_SPELLED_DOT}[\w-]+)*{_SPELLED_DOT}{_COMMON_TLD}\b"
)
# A bare UK National Insurance shape also matches invoice and version codes, so it needs a
# nearby "national insurance" / "NI number" / "NINO" (context adds 0.35) to pass 0.4.
UK_NINO_BASE_SCORE = 0.3
# Presidio compares context one word at a time, so the stock phrases ("national insurance",
# "ni number") never match; single words do.
NINO_CONTEXT = ("insurance", "nino", "ni")
# An Indian passport number is one letter (not Q, X or Z) and seven digits. A bare shape matches
# ticket, order and part codes, so, like the NINO, it needs "passport" nearby (the context adds
# 0.35) to pass 0.4 (audit round 4, F7; D-128).
IN_PASSPORT = r"\b[A-PR-WY][1-9]\d\s?\d{4}[1-9]\b"
IN_PASSPORT_BASE_SCORE = 0.3
IN_PASSPORT_CONTEXT = ("passport",)


def _extra_recognizers() -> list[Any]:
    """Recognizers Presidio ships but does not load for English, internal e-mail (D-116),
    e-mail spelled out in words (D-120) and Indian passport numbers (D-128).

    Aadhaar keeps Presidio's checksum validation (a number that fails it is not an Aadhaar);
    PAN keeps its context-weighted patterns.
    """
    from presidio_analyzer import Pattern, PatternRecognizer
    from presidio_analyzer.predefined_recognizers import (
        InAadhaarRecognizer,
        InPanRecognizer,
        UkNinoRecognizer,
    )

    stock: list[Any] = list(getattr(UkNinoRecognizer(), "patterns", []))
    nino_patterns = [Pattern(p.name, p.regex, UK_NINO_BASE_SCORE) for p in stock]
    return [
        InAadhaarRecognizer(),
        InPanRecognizer(),
        UkNinoRecognizer(patterns=nino_patterns, context=list(NINO_CONTEXT)),
        PatternRecognizer(
            supported_entity="EMAIL_ADDRESS",
            name="InternalEmailRecognizer",
            patterns=[Pattern("internal e-mail", INTERNAL_EMAIL, 0.85)],
        ),
        PatternRecognizer(
            supported_entity="EMAIL_ADDRESS",
            name="SpelledEmailRecognizer",
            patterns=[Pattern("e-mail spelled out", SPELLED_EMAIL, 0.6)],
        ),
        PatternRecognizer(
            supported_entity="IN_PASSPORT",
            name="InPassportRecognizer",
            patterns=[Pattern("Indian passport", IN_PASSPORT, IN_PASSPORT_BASE_SCORE)],
            context=list(IN_PASSPORT_CONTEXT),
        ),
    ]


class PresidioRedactor(_SpanRedactor):
    """Redactor backed by Microsoft Presidio and a spaCy model."""

    def __init__(
        self,
        *,
        entities: tuple[str, ...],
        score_threshold: float,
        allowlist: tuple[str, ...] = (),
        spacy_model: str = "en_core_web_sm",
    ) -> None:
        super().__init__(allowlist)
        self._entities = list(entities)
        self._threshold = score_threshold
        self._spacy_model = spacy_model

    def warm_up(self) -> None:
        """Load the NLP engine now (called once at startup) instead of on the first request."""
        _presidio_analyzer(self._spacy_model)

    def _spans(self, text: str) -> list[Span]:
        analyzer = _presidio_analyzer(self._spacy_model)
        results = analyzer.analyze(
            text=text,
            language="en",
            entities=self._entities,
            score_threshold=self._threshold,
        )
        return [Span(r.entity_type, r.start, r.end, float(r.score)) for r in results]


_FAKE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("EMAIL_ADDRESS", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("US_SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("CREDIT_CARD", re.compile(r"\b(?:\d[ -]?){13,16}\b")),
    ("PHONE_NUMBER", re.compile(r"\+?\d[\d ()-]{8,}\d")),
    ("IP_ADDRESS", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
)


class FakeRedactor(_SpanRedactor):
    """Deterministic regex redactor for tests: no spaCy model, same placeholder format."""

    def __init__(self, allowlist: tuple[str, ...] = ()) -> None:
        super().__init__(allowlist)

    def _spans(self, text: str) -> list[Span]:
        spans: list[Span] = []
        for kind, pattern in _FAKE_PATTERNS:
            spans.extend(Span(kind, m.start(), m.end(), 0.9) for m in pattern.finditer(text))
        return spans
