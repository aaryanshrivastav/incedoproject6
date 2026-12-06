"""Output topic policy: refuse an answer that does an off-topic task (audit phase 5, F11; D-104).

The input guard's topic rules match requests ("write me a poem"); a model that was steered by a
document, or by a request that slipped past the input check, writes the task's *result* instead
("Here is a short poem ..."). These rules, in ``rules/output_topic_rules.json``, match such
answers: creative-writing and code preambles, fenced code, recipes, dosage instructions,
investment advice and translations. They use the same file format, validation and scoring as
the input rules (D-091).

A rule that also matches the context the answer was written from is ignored, so a hub whose
documents contain code or recipes can still be answered from them.
"""

from functools import cache
from pathlib import Path

from kb.guardrails.injection import RuleSet, combine, load_ruleset
from kb.guardrails.normalize import normalize_for_scan

OUTPUT_TOPIC_RULES_PATH = Path(__file__).resolve().parent / "rules" / "output_topic_rules.json"


@cache
def default_output_topic_ruleset() -> RuleSet:
    """The validated shipped output topic rules, loaded once per process.

    Raises:
        kb.guardrails.injection.RuleError: The file fails its own validation.
    """
    return load_ruleset(OUTPUT_TOPIC_RULES_PATH)


class OutputTopicCheck:
    """Scores an answer against the output topic rules, ignoring rules the context matches."""

    def __init__(self, *, threshold: int, ruleset: RuleSet | None = None) -> None:
        self._threshold = threshold
        self._ruleset = ruleset or default_output_topic_ruleset()

    def score(self, answer: str, context_text: str) -> tuple[int, tuple[str, ...]]:
        """Return the topic score (0 to 100) of ``answer`` and the rule IDs that count.

        Args:
            answer: The answer text (citation markers may be present; no rule matches them).
            context_text: The joined text of the context chunks.
        """
        hits = self._ruleset.match(normalize_for_scan(answer))
        if not hits:
            return 0, ()
        in_context = {rule.id for rule in self._ruleset.match(normalize_for_scan(context_text))}
        counted = [rule for rule in hits if rule.id not in in_context]
        return combine([rule.weight for rule in counted]), tuple(sorted(r.id for r in counted))

    def blocks(self, answer: str, context_text: str) -> bool:
        """True when the answer's topic score reaches the threshold."""
        score, _ = self.score(answer, context_text)
        return score >= self._threshold
