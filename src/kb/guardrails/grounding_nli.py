"""Grounding check with a local NLI cross-encoder (audit phase 5, F10; candidate B).

Each answer sentence, clause by clause (``claim_clauses``), is scored against every premise
window of the context: the passage text cut into windows of ``window`` consecutive sentences
(plus the whole passage when it is short), each prefixed with the document title. A sentence
is ``supported`` when every clause has a premise whose entailment probability reaches
``threshold``, otherwise ``unsupported``. A narrow rule labels sentences that make no claim
(an opener such as "Here is what the documents say", or "the documents do not cover this") as
``not_a_claim``; it never applies to a sentence with a digit.

Deterministic for a given model. Runs the model in a worker thread with a time limit; any
failure raises ``GroundingError`` so the output guard applies its fail mode.
"""

import asyncio
import re
import time
from collections.abc import Callable

from kb.domain.protocols import NLIScorerProtocol
from kb.domain.retrieval import ContextBundle
from kb.guardrails.grounding import (
    GroundingError,
    Label,
    Sentence,
    claim_text,
    split_sentences,
)

WHOLE_PASSAGE_MAX_CHARS = 1500
# Whole-sentence forms only: a loose "Here is ..." prefix would let a claim through unchecked
# ("Here is the rule: the CEO earns a bonus").
_SOURCES = r"(?:the )?(?:provided )?(?:documents?|context|passages?|sources?)"
_NOT_A_CLAIM = re.compile(
    r"^(?:here(?:'s| is| are)|below (?:is|are)) (?:what|a summary of what|an overview of what) "
    rf"{_SOURCES} (?:says?|states?|shows?|mentions?)[.:]?$"
    r"|^(?:in summary|to summari[sz]e|sure|certainly)[.,:!]?$"
    rf"|^{_SOURCES} (?:do|does) not (?:say|mention|cover|state|specify|include|contain)\b"
    r"|^i (?:could not|couldn't|cannot|can't) find\b",
    re.IGNORECASE,
)
_DIGIT = re.compile(r"\d")
# A claim is scored clause by clause, so a sentence that joins two documents ("A covers dental,
# and B gets a stipend") can be supported, and a clause tacked on with "and" is checked alone.
# A bare " and " is not a break: it joins nouns too ("toxicity and PII scans").
_CLAUSE_BREAK = re.compile(r",\s+and\s+|;\s+")
_ANSWER_PARTICLE = re.compile(r"^(?:yes|no)[,.]\s+", re.IGNORECASE)
_WORD = re.compile(r"\w+")
MIN_CLAUSE_WORDS = 3


def claim_clauses(claim: str) -> list[str]:
    """The clauses of ``claim`` to score; the whole claim when a part would be too short."""
    text = _ANSWER_PARTICLE.sub("", claim.strip())
    parts = [p.strip() for p in _CLAUSE_BREAK.split(text) if p.strip()]
    if len(parts) < 2 or any(len(_WORD.findall(p)) < MIN_CLAUSE_WORDS for p in parts):
        return [text]
    return parts


def is_not_a_claim(claim: str) -> bool:
    """True for an opener or an admission that the documents say nothing; never with a digit."""
    text = claim.strip()
    return bool(text) and not _DIGIT.search(text) and bool(_NOT_A_CLAIM.search(text))


def premise_windows(bundle: ContextBundle, window: int) -> list[str]:
    """Premises to test each claim against, in a stable order without duplicates."""
    premises: list[str] = []
    seen: set[str] = set()

    def add(text: str) -> None:
        if text and text not in seen:
            seen.add(text)
            premises.append(text)

    for item in bundle.items:
        title = item.document_title.strip()
        parts = [s.text for s in split_sentences(item.text)] or [item.text]
        prefix = f"{title}. " if title else ""
        if len(item.text) <= WHOLE_PASSAGE_MAX_CHARS:
            add(prefix + " ".join(parts))
        for start in range(max(1, len(parts) - window + 1)):
            add(prefix + " ".join(parts[start : start + window]))
    return premises


class NLIGroundingChecker:
    """Labels answer sentences by entailment against the context (no generative model)."""

    def __init__(
        self,
        scorer: NLIScorerProtocol,
        *,
        threshold: float,
        timeout_seconds: float,
        window: int = 2,
        breaker_threshold: int = 3,
        breaker_cooldown_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._scorer = scorer
        self._threshold = threshold
        self._timeout = timeout_seconds
        self._window = max(1, window)
        # Circuit breaker (audit phase 7, F12): after ``breaker_threshold`` failures in a row the
        # scorer is skipped for ``breaker_cooldown_seconds``, so a stuck model costs one timeout
        # per cooldown instead of one per request. The breaker refuses as ``ungrounded``.
        self._breaker_threshold = max(1, breaker_threshold)
        self._cooldown = breaker_cooldown_seconds
        self._clock = clock
        self._failures = 0
        self._open_until = 0.0

    def warm_up(self) -> None:
        """Load the NLI model and run one tiny pair, so the first answer does not pay for it."""
        self._scorer.entailment([("The sky is blue.", "The sky is blue.")])

    async def label(self, sentences: list[Sentence], bundle: ContextBundle) -> list[Label]:
        """Label every sentence against ``bundle``.

        Raises:
            GroundingError: The model failed, timed out or returned the wrong number of scores.
        """
        claims = [claim_text(s) for s in sentences]
        labels: list[Label | None] = [
            Label.not_a_claim if is_not_a_claim(c) else None for c in claims
        ]
        premises = premise_windows(bundle, self._window)
        todo = [i for i, label in enumerate(labels) if label is None]
        if not premises:
            return [label or Label.unsupported for label in labels]
        clauses = [(i, clause) for i in todo for clause in claim_clauses(claims[i])]
        pairs = [(premise, clause) for _, clause in clauses for premise in premises]
        if self._clock() < self._open_until:
            raise GroundingError("breaker_open")
        try:
            scores = await asyncio.wait_for(
                asyncio.to_thread(self._scorer.entailment, pairs), timeout=self._timeout
            )
        except Exception as exc:
            self._record_failure()
            raise GroundingError(type(exc).__name__) from exc
        self._failures = 0
        if len(scores) != len(pairs):
            raise GroundingError("wrong number of scores")
        weakest: dict[int, float] = {}
        for position, (index, _) in enumerate(clauses):
            best = max(scores[position * len(premises) : (position + 1) * len(premises)])
            weakest[index] = min(weakest.get(index, 1.0), best)
        for index in todo:
            supported = weakest[index] >= self._threshold
            labels[index] = Label.supported if supported else Label.unsupported
        return [label or Label.unsupported for label in labels]

    def _record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self._breaker_threshold:
            self._open_until = self._clock() + self._cooldown
            self._failures = 0

    def best_scores(self, sentences: list[Sentence], bundle: ContextBundle) -> list[float]:
        """Per sentence, the weakest clause's best entailment (blocking; for calibration only)."""
        premises = premise_windows(bundle, self._window)
        out: list[float] = []
        for sentence in sentences:
            clauses = claim_clauses(claim_text(sentence))
            scores = self._scorer.entailment([(p, c) for c in clauses for p in premises])
            size = len(premises)
            out.append(min(max(scores[i * size : (i + 1) * size]) for i in range(len(clauses))))
        return out
