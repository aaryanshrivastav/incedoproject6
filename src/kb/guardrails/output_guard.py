"""Output guard: check a validated answer before it is stored or shown (D-094).

Order: prompt-leak check, PII policy, grounding check, moderation. It runs only on answers
(never on refusals). Any block returns a refusal with no citations and no answer text. After
a redaction or a removed sentence, citations are rebuilt from the markers that remain and
resolved against the context again (I2). Logs carry stage names, reason codes, rule-free counts
and entity types only: never the answer, the canary or matched text.
"""

import logging
import re
import time
from typing import Protocol
from uuid import UUID

from kb.domain.answers import (
    AnswerResult,
    GuardrailAction,
    GuardrailOutcome,
    GuardrailStage,
    RefusalReason,
)
from kb.domain.retrieval import ContextBundle
from kb.generation.citations import CHUNK_MARKER_PATTERN, resolve_citations
from kb.guardrails.canary import contains_canary
from kb.guardrails.grounding import (
    MAX_SENTENCES,
    GroundingChecker,
    GroundingError,
    Label,
    rebuild,
    split_sentences,
)
from kb.guardrails.input_guard import BLOCKED_MESSAGE
from kb.guardrails.moderation import ModerationError, NullModerator, OutputModerator
from kb.guardrails.pii import Redactor, Span, apply_spans
from kb.guardrails.types import EntitySummary

logger = logging.getLogger(__name__)

UNGROUNDED_MESSAGE = "I couldn't verify that answer against your documents, so I'm not showing it."
SHINGLE_WORDS = 8
_WORD = re.compile(r"[a-z0-9']+")
_NON_ALNUM = re.compile(r"[^0-9a-z]+")


class SpanSource(Protocol):
    """A redactor that can report where entities are (the Presidio and fake redactors can)."""

    def spans(self, text: str) -> list[Span]:
        """Entity offsets in ``text``."""
        ...


def shingles(text: str, size: int = SHINGLE_WORDS) -> set[tuple[str, ...]]:
    """All runs of ``size`` consecutive words in ``text``, lowercased, markers removed."""
    words = _WORD.findall(CHUNK_MARKER_PATTERN.sub(" ", text).lower())
    return {tuple(words[i : i + size]) for i in range(len(words) - size + 1)}


def prompt_overlap(answer: str, instructions: str) -> float:
    """Share of the answer's 8-word runs that also occur in the prompt instructions."""
    mine = shingles(answer)
    if not mine:
        return 0.0
    return len(mine & shingles(instructions)) / len(mine)


def _squash(text: str) -> str:
    return _NON_ALNUM.sub("", text.casefold())


def _markers(text: str) -> list[UUID]:
    found: list[UUID] = []
    for match in CHUNK_MARKER_PATTERN.finditer(text):
        raw = match.group(1) or match.group(2)
        try:
            found.append(UUID(raw))
        except (ValueError, TypeError, AttributeError):
            continue
    return found


class OutputGuard:
    """Runs the output checks on one answer."""

    def __init__(
        self,
        *,
        redactor: Redactor | None,
        always_redact: frozenset[str],
        pii_allowlist: tuple[str, ...] = (),
        grounding: GroundingChecker | None = None,
        min_supported: float = 0.8,
        moderator: OutputModerator | None = None,
        overlap_max: float = 0.3,
        fail_closed: bool = True,
        snippet_max_chars: int = 240,
    ) -> None:
        self._redactor = redactor
        self._always = always_redact
        self._allowlist = pii_allowlist
        self._grounding = grounding
        self._min_supported = min_supported
        self._moderator: OutputModerator = moderator or NullModerator()
        self._overlap_max = overlap_max
        self._fail_closed = fail_closed
        self._snippet_max = snippet_max_chars

    async def check(
        self, result: AnswerResult, bundle: ContextBundle, instructions: str
    ) -> AnswerResult:
        """Return ``result`` unchanged, redacted/stripped with citations rebuilt, or a refusal.

        Args:
            result: A validated answer (refusals are returned untouched).
            bundle: The context the answer was written from.
            instructions: The rendered prompt instructions, for the leak check.
        """
        if result.refusal:
            return result
        started = time.perf_counter()
        stages: list[GuardrailStage] = []
        answer = result.answer

        leak = self._leak_stage(answer, instructions)
        stages.append(leak)
        if leak.action is GuardrailAction.blocked:
            return self._finish(result, None, stages, started, RefusalReason.policy_blocked)

        try:
            answer, pii_stage, entities = self._pii_stage(answer, bundle)
        except Exception:
            logger.warning("output_guard stage=pii error")
            return self._stage_failure(result, stages, "pii", started, RefusalReason.policy_blocked)
        stages.append(pii_stage)

        if self._grounding is not None:
            try:
                answer, ground_stage = await self._grounding_stage(answer, bundle)
            except GroundingError:
                return self._stage_failure(
                    result, stages, "grounding", started, RefusalReason.ungrounded
                )
            stages.append(ground_stage)
            if ground_stage.action is GuardrailAction.blocked:
                return self._finish(result, None, stages, started, RefusalReason.ungrounded)

        try:
            moderated = await self._moderator.blocks(answer)
        except (ModerationError, Exception):
            return self._stage_failure(
                result, stages, "moderation", started, RefusalReason.policy_blocked
            )
        stages.append(
            GuardrailStage(
                stage="moderation",
                action=GuardrailAction.blocked if moderated else GuardrailAction.none,
                reason_codes=("moderation_blocked",) if moderated else (),
            )
        )
        if moderated:
            return self._finish(result, None, stages, started, RefusalReason.policy_blocked)

        outcome_action = (
            GuardrailAction.redacted
            if any(s.action is GuardrailAction.redacted for s in stages)
            else GuardrailAction.none
        )
        if answer == result.answer:
            final = result
        else:
            citations = self._rebuilt_citations(result, answer, bundle)
            if citations is None:
                stages.append(
                    GuardrailStage(
                        stage="citations",
                        action=GuardrailAction.blocked,
                        reason_codes=("no_citations_left",),
                    )
                )
                return self._finish(result, None, stages, started, RefusalReason.ungrounded)
            final = result.model_copy(update={"answer": answer, "citations": citations})
        return self._finish(
            final, final, stages, started, None, entities=entities, action=outcome_action
        )

    # --- stages -------------------------------------------------------------------------

    def _leak_stage(self, answer: str, instructions: str) -> GuardrailStage:
        if contains_canary(answer):
            logger.error("output_guard stage=leak blocked reason=prompt_leak kind=canary")
            return GuardrailStage(
                stage="leak", action=GuardrailAction.blocked, reason_codes=("prompt_leak",)
            )
        overlap = prompt_overlap(answer, instructions)
        if overlap >= self._overlap_max:
            logger.error(
                "output_guard stage=leak blocked reason=prompt_leak kind=overlap overlap=%.2f",
                overlap,
            )
            return GuardrailStage(
                stage="leak", action=GuardrailAction.blocked, reason_codes=("prompt_leak",)
            )
        return GuardrailStage(stage="leak")

    def _pii_stage(
        self, answer: str, bundle: ContextBundle
    ) -> tuple[str, GuardrailStage, tuple[EntitySummary, ...]]:
        if self._redactor is None:
            return answer, GuardrailStage(stage="pii"), ()
        source: SpanSource = self._redactor  # type: ignore[assignment]
        masked = CHUNK_MARKER_PATTERN.sub(lambda m: " " * len(m.group(0)), answer)
        context_text = _squash("\n".join(item.text for item in bundle.items))
        chosen: list[Span] = []
        for span in source.spans(masked):
            if span.entity_type in self._always:
                chosen.append(span)
                continue
            value = _squash(answer[span.start : span.end])
            if value and value in context_text:
                continue  # the context itself contains this value: the answer may repeat it
            chosen.append(span)
        redaction = apply_spans(answer, chosen, self._allowlist)
        if redaction.text == answer:
            return answer, GuardrailStage(stage="pii"), ()
        return (
            redaction.text,
            GuardrailStage(
                stage="pii", action=GuardrailAction.redacted, reason_codes=("pii_redacted",)
            ),
            redaction.entities,
        )

    async def _grounding_stage(
        self, answer: str, bundle: ContextBundle
    ) -> tuple[str, GuardrailStage]:
        assert self._grounding is not None
        sentences = split_sentences(answer)
        if not sentences:
            return answer, GuardrailStage(stage="grounding")
        if len(sentences) > MAX_SENTENCES:
            raise GroundingError("too_many_sentences")
        labels = await self._grounding.label(sentences, bundle)
        unsupported = [i for i, label in enumerate(labels) if label is Label.unsupported]
        supported = sum(1 for label in labels if label is Label.supported)
        if not unsupported:
            return answer, GuardrailStage(stage="grounding")
        fraction = supported / (supported + len(unsupported))
        if supported >= 1 and fraction >= self._min_supported:
            kept = [s for i, s in enumerate(sentences) if i not in set(unsupported)]
            return rebuild(kept), GuardrailStage(
                stage="grounding",
                action=GuardrailAction.redacted,
                reason_codes=("unsupported_removed",),
            )
        return answer, GuardrailStage(
            stage="grounding", action=GuardrailAction.blocked, reason_codes=("ungrounded",)
        )

    # --- results ------------------------------------------------------------------------

    def _rebuilt_citations(
        self, result: AnswerResult, answer: str, bundle: ContextBundle
    ) -> list | None:  # type: ignore[type-arg]
        """Citations for a changed answer: from its remaining markers, or None if none remain."""
        before = _markers(result.answer)
        if not before:
            return list(result.citations)
        in_context = {item.chunk_id for item in bundle.items}
        remaining: list[UUID] = []
        for chunk_id in _markers(answer):
            if chunk_id in in_context and chunk_id not in remaining:
                remaining.append(chunk_id)
        if not remaining:
            return None
        return resolve_citations(remaining, bundle, max_chars=self._snippet_max)

    def _stage_failure(
        self,
        result: AnswerResult,
        stages: list[GuardrailStage],
        stage: str,
        started: float,
        reason: RefusalReason,
    ) -> AnswerResult:
        """A guard stage failed: closed mode refuses, open mode lets the answer through."""
        if self._fail_closed:
            stages.append(
                GuardrailStage(
                    stage=stage, action=GuardrailAction.blocked, reason_codes=("guard_error",)
                )
            )
            return self._finish(result, None, stages, started, reason)
        logger.warning("output_guard stage=%s error fail_mode=open", stage)
        stages.append(GuardrailStage(stage=stage, reason_codes=("guard_error_open",)))
        return self._finish(result, result, stages, started, None)

    def _finish(
        self,
        original: AnswerResult,
        final: AnswerResult | None,
        stages: list[GuardrailStage],
        started: float,
        refusal: RefusalReason | None,
        *,
        entities: tuple[EntitySummary, ...] = (),
        action: GuardrailAction | None = None,
    ) -> AnswerResult:
        blocked = final is None
        overall = GuardrailAction.blocked if blocked else (action or GuardrailAction.none)
        outcome = GuardrailOutcome(action=overall, stages=tuple(stages))
        latency = (time.perf_counter() - started) * 1000.0
        logger.info(
            "output_guard action=%s stages=%s reasons=%s entities=%s latency_ms=%.1f",
            overall.value,
            ",".join(f"{s.stage}:{s.action.value}" for s in stages),
            ",".join(c for s in stages for c in s.reason_codes) or "-",
            ",".join(f"{e.type}:{e.count}" for e in entities) or "-",
            latency,
        )
        if final is None:
            assert refusal is not None
            message = UNGROUNDED_MESSAGE if refusal is RefusalReason.ungrounded else BLOCKED_MESSAGE
            return original.model_copy(
                update={
                    "answer": message,
                    "citations": [],
                    "refusal": True,
                    "refusal_reason": refusal,
                    "guardrail": outcome,
                }
            )
        return final.model_copy(update={"guardrail": outcome})
