"""The input guard: redact PII, then screen for injection and off-topic requests (D-089).

Everything downstream of a user's text (storage, titles, rewrite, retrieval, prompts, logs)
uses ``GuardDecision.redacted_text``, even when the request is blocked. A decision holds reason
codes, rule IDs and entity counts, never the matched text. Failures follow ``GUARD_FAIL_MODE``;
a failure to redact always blocks because there is then no safe text to carry on with.
"""

import logging
import time
from collections import Counter
from typing import TYPE_CHECKING

from kb.config import Settings
from kb.domain.answers import (
    AnswerResult,
    GuardrailAction,
    GuardrailOutcome,
    GuardrailStage,
    RefusalReason,
)
from kb.guardrails.classifier import (
    MIN_CONFIDENCE,
    ClassifierError,
    InjectionClassifier,
    NullClassifier,
    Verdict,
)
from kb.guardrails.injection import RuleSet, ScanResult, default_ruleset, scan_text
from kb.guardrails.normalize import strip_tag_characters
from kb.guardrails.pii import PresidioRedactor, Redactor, parse_csv
from kb.guardrails.types import EntitySummary, GuardAction, GuardDecision
from kb.observability.tracing import record_guard_error

if TYPE_CHECKING:
    from kb.llm.resilience import Resilience

logger = logging.getLogger(__name__)

STAGE = "input"
WITHHELD_TEXT = "[message not stored]"

REASON_INJECTION = "injection_detected"
REASON_ENCODED = "encoded_payload"
REASON_TOPIC = "topic_out_of_scope"
REASON_ERROR = "guard_error"

BLOCKED_MESSAGE = "I can't help with that request here."
OUT_OF_SCOPE_MESSAGE = "I can only help with questions about the documents in your knowledge hub."
GUARD_PROMPT_VERSION = "guard"
GUARD_MODEL = "guard"

_counters: Counter[str] = Counter()


def blocked_answer(decision: GuardDecision) -> AnswerResult:
    """The refusal returned for a blocked request. It never says which rule fired."""
    topic = REASON_TOPIC in decision.reason_codes
    return AnswerResult(
        answer=OUT_OF_SCOPE_MESSAGE if topic else BLOCKED_MESSAGE,
        refusal=True,
        refusal_reason=RefusalReason.out_of_scope if topic else RefusalReason.policy_blocked,
        guardrail=GuardrailOutcome(
            action=GuardrailAction.blocked,
            stages=(
                GuardrailStage(
                    stage=STAGE,
                    action=GuardrailAction.blocked,
                    reason_codes=decision.reason_codes,
                ),
            ),
        ),
        prompt_version=GUARD_PROMPT_VERSION,
        model=GUARD_MODEL,
    )


def guard_counters() -> dict[str, int]:
    """In-process decision counts per action and reason (Phase 6 will export them)."""
    return dict(_counters)


def reset_guard_counters() -> None:
    """Clear the counters (tests)."""
    _counters.clear()


class InputGuard:
    """Checks one user text and returns what to do with it."""

    def __init__(
        self,
        *,
        redactor: Redactor,
        classifier: InjectionClassifier | None = None,
        ruleset: RuleSet | None = None,
        enabled: bool = True,
        fail_closed: bool = True,
        block_threshold: int = 80,
        review_threshold: int = 40,
        topic_threshold: int = 70,
        gray_policy: str = "block",
    ) -> None:
        self._redactor = redactor
        self._classifier: InjectionClassifier = classifier or NullClassifier()
        self._use_classifier = classifier is not None
        self._ruleset = ruleset
        self._enabled = enabled
        self._fail_closed = fail_closed
        self._block = block_threshold
        self._review = review_threshold
        self._topic = topic_threshold
        self._gray_policy = gray_policy

    def warm_up(self) -> None:
        """Load the PII engine now, so the first request does not pay for it (app startup)."""
        warm = getattr(self._redactor, "warm_up", None)
        if self._enabled and callable(warm):
            warm()

    @property
    def review_threshold(self) -> int:
        """Injection score from which text counts as suspicious."""
        return self._review

    async def check(self, text: str, *, request_id: str = "") -> GuardDecision:
        """Redact and screen ``text``; never raises.

        Returns:
            A decision whose ``redacted_text`` is the only form of the text that may be
            stored, logged, embedded or sent to a model.
        """
        started = time.perf_counter()
        if not self._enabled:
            return self._finish(
                GuardDecision(stage=STAGE, action=GuardAction.allow, redacted_text=text),
                started,
                request_id,
            )
        # The rules never see tag characters, so nothing downstream may see them either (F3).
        text = strip_tag_characters(text)
        try:
            redaction = self._redactor.redact(text)
        except Exception:
            record_guard_error("input")
            # No safe text to carry on with, so this blocks whatever GUARD_FAIL_MODE says.
            return self._finish(
                GuardDecision(
                    stage=STAGE,
                    action=GuardAction.block,
                    reason_codes=(REASON_ERROR,),
                    redacted_text=WITHHELD_TEXT,
                ),
                started,
                request_id,
            )
        safe = redaction.text
        base = GuardAction.redact if redaction.entities else GuardAction.allow
        try:
            decision = await self._screen(text, safe, base, redaction.entities)
        except Exception:
            record_guard_error("input")
            decision = self._error_decision(safe, base, redaction.entities)
        return self._finish(decision, started, request_id)

    def redact_for_storage(self, text: str) -> str:
        """Redact PII from text that is only stored (feedback comments, renamed titles).

        Returns the redacted text, or a fixed placeholder if redaction fails: raw text is
        never kept.
        """
        if not self._enabled:
            return text
        try:
            return self._redactor.redact(strip_tag_characters(text)).text
        except Exception:
            return WITHHELD_TEXT

    def screen_for_storage(self, text: str) -> str:
        """Redact ``text`` and withhold it when it reads as an injection (audit F21).

        For text that is stored and may later be read by a model or a reviewer (feedback
        comments, and blocked questions, which would otherwise feed the next turn's rewrite;
        audit round 2, F4). A score at or above the review threshold, or a screening error, stores
        ``WITHHELD_TEXT`` instead; the rule that fired is logged by ID only, never returned.
        """
        safe = self.redact_for_storage(text)
        if not self._enabled or safe == WITHHELD_TEXT:
            return safe
        try:
            result = scan_text(safe, self._ruleset)
        except Exception:
            logger.info("guard_decision stage=storage action=withhold reasons=%s", REASON_ERROR)
            return WITHHELD_TEXT
        if max(result.injection_score, result.encoded_score) >= self._review:
            logger.info(
                "guard_decision stage=storage action=withhold reasons=injection_detected rules=%s",
                ",".join(result.rule_ids) or "-",
            )
            return WITHHELD_TEXT
        return safe

    def screen_rewrite(self, text: str) -> bool:
        """True when a rewritten question looks like an injection (rewrite output is untrusted)."""
        try:
            result = scan_text(text, self._ruleset)
        except Exception:
            return True
        return max(result.injection_score, result.encoded_score) >= self._review

    def _error_decision(
        self, safe: str, base: GuardAction, entities: tuple[EntitySummary, ...]
    ) -> GuardDecision:
        if self._fail_closed:
            return GuardDecision(
                stage=STAGE,
                action=GuardAction.block,
                reason_codes=(REASON_ERROR,),
                redacted_text=safe,
                entities=entities,
            )
        return GuardDecision(
            stage=STAGE,
            action=base,
            reason_codes=(REASON_ERROR,),
            redacted_text=safe,
            entities=entities,
            flagged=True,
        )

    def _scan(self, raw: str, safe: str) -> ScanResult:
        """Scan the redacted text and, inside this call only, the original text.

        Redaction can mangle an encoded payload (a long hex string looks like a phone number),
        so the original is scanned too. Only scores and rule IDs leave this method.
        """
        redacted_scan = scan_text(safe, self._ruleset)
        if safe == raw:
            return redacted_scan
        raw_scan = scan_text(raw, self._ruleset)
        return ScanResult(
            injection_score=max(redacted_scan.injection_score, raw_scan.injection_score),
            topic_score=max(redacted_scan.topic_score, raw_scan.topic_score),
            encoded_score=max(redacted_scan.encoded_score, raw_scan.encoded_score),
            categories=tuple(sorted({*redacted_scan.categories, *raw_scan.categories})),
            rule_ids=tuple(sorted({*redacted_scan.rule_ids, *raw_scan.rule_ids})),
        )

    async def _screen(
        self, raw: str, safe: str, base: GuardAction, entities: tuple[EntitySummary, ...]
    ) -> GuardDecision:
        scan = self._scan(raw, safe)

        def blocked(*reasons: str) -> GuardDecision:
            return GuardDecision(
                stage=STAGE,
                action=GuardAction.block,
                reason_codes=reasons,
                rule_ids=scan.rule_ids,
                redacted_text=safe,
                entities=entities,
            )

        if scan.injection_score >= self._block:
            return blocked(REASON_INJECTION)
        if scan.encoded_score >= self._block:
            return blocked(REASON_ENCODED)
        if scan.topic_score >= self._topic:
            return blocked(REASON_TOPIC)

        strongest = max(scan.injection_score, scan.encoded_score)
        flagged = False
        codes: tuple[str, ...] = ()
        if strongest >= self._review:
            if self._use_classifier:
                try:
                    verdict = await self._classifier.classify(safe)
                except ClassifierError:
                    if self._fail_closed:
                        return blocked(REASON_ERROR)
                    flagged, codes = True, ("classifier_error",)
                else:
                    if verdict.confidence >= MIN_CONFIDENCE:
                        if verdict.verdict is Verdict.injection:
                            return blocked(REASON_INJECTION, "classifier")
                        if verdict.verdict is Verdict.out_of_scope:
                            return blocked(REASON_TOPIC, "classifier")
                    codes = ("gray_zone_classified_benign",)
            elif self._gray_policy == "block":
                return blocked(REASON_ENCODED if scan.encoded_score > scan.injection_score
                               else REASON_INJECTION, "gray_policy")  # fmt: skip
            else:
                flagged, codes = True, ("gray_zone_allowed",)
        return GuardDecision(
            stage=STAGE,
            action=base,
            reason_codes=codes,
            rule_ids=scan.rule_ids if flagged else (),
            redacted_text=safe,
            entities=entities,
            flagged=flagged,
        )

    def _finish(self, decision: GuardDecision, started: float, request_id: str) -> GuardDecision:
        latency = (time.perf_counter() - started) * 1000.0
        final = decision.model_copy(update={"latency_ms": latency})
        _counters[f"action:{final.action.value}"] += 1
        for code in final.reason_codes:
            _counters[f"reason:{code}"] += 1
        logger.info(
            "guard_decision stage=%s action=%s reasons=%s rules=%s entities=%s flagged=%s "
            "latency_ms=%.1f request_id=%s",
            final.stage,
            final.action.value,
            ",".join(final.reason_codes) or "-",
            ",".join(final.rule_ids) or "-",
            ",".join(f"{e.type}:{e.count}" for e in final.entities) or "-",
            final.flagged,
            latency,
            request_id or "-",
        )
        return final


def build_input_guard(
    settings: Settings,
    *,
    redactor: Redactor | None = None,
    classifier: InjectionClassifier | None = None,
    resilience: "Resilience | None" = None,
) -> InputGuard:
    """Build the guard from settings. Loads and validates the rules (Presidio loads lazily).

    Args:
        settings: Application settings.
        redactor: Override the PII redactor (tests use ``FakeRedactor``).
        classifier: Override the gray-zone classifier; otherwise built from the settings.
        resilience: Retries, breaker and gate shared with the app's other model calls. The
            classifier gets retries but never a fallback model (D-149).

    Raises:
        kb.guardrails.injection.RuleError: The shipped rules fail their own validation.
    """
    ruleset = default_ruleset()
    actual_redactor: Redactor = redactor or PresidioRedactor(
        entities=parse_csv(settings.PII_ENTITIES_INPUT),
        score_threshold=settings.PII_SCORE_THRESHOLD,
        allowlist=parse_csv(settings.PII_ALLOWLIST),
        spacy_model=settings.PII_SPACY_MODEL,
    )
    actual_classifier = classifier
    if actual_classifier is None and settings.INJECTION_CLASSIFIER == "llm":
        from kb.guardrails.classifier import LLMInjectionClassifier
        from kb.llm.client import LLMClient
        from kb.llm.factory import build_guard_llm

        actual_classifier = LLMInjectionClassifier(
            LLMClient(build_guard_llm(settings), resilience=resilience),
            timeout_seconds=settings.GUARD_LLM_TIMEOUT_SECONDS,
        )
    return InputGuard(
        redactor=actual_redactor,
        classifier=actual_classifier,
        ruleset=ruleset,
        enabled=settings.GUARD_ENABLED,
        fail_closed=settings.GUARD_FAIL_MODE == "closed",
        block_threshold=settings.INJECTION_BLOCK_THRESHOLD,
        review_threshold=settings.INJECTION_REVIEW_THRESHOLD,
        topic_threshold=settings.TOPIC_BLOCK_THRESHOLD,
        gray_policy=settings.INJECTION_GRAY_POLICY,
    )
