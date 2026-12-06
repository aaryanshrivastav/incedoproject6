"""Rule-based injection and topic screening (D-091).

Rules live in ``rules/injection_rules.json``. Each has a regex, a weight (1 to 100) and
examples that the loader checks at startup. A score combines the strongest match with a
quarter of the others, so one clear attack scores high and several weak signals add up.
Injection categories and the ``task_hijack`` (topic) category are scored separately.
"""

import hashlib
import json
import re
import time
from functools import cache
from pathlib import Path
from typing import NamedTuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from kb.guardrails.normalize import (
    decoded_variants,
    deobfuscate_for_scan,
    normalize_for_scan,
    spaced_runs,
)

RULES_PATH = Path(__file__).resolve().parent / "rules" / "injection_rules.json"
CATEGORIES = frozenset(
    {
        "instruction_override",
        "role_hijack",
        "prompt_exfiltration",
        "delimiter_escape",
        "jailbreak_persona",
        "encoded_payload",
        "task_hijack",
    }
)
TOPIC_CATEGORY = "task_hijack"
MAX_RULE_SECONDS = 0.05
_STRESS_LENGTH = 10_000


class RuleError(ValueError):
    """Raised when the rules file is invalid. The message names rule IDs, never user text."""


class Rule(BaseModel):
    """One screening rule as written in the JSON file."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    category: str
    pattern: str = Field(min_length=1)
    weight: int = Field(ge=1, le=100)
    examples_positive: list[str] = Field(min_length=1)
    examples_negative: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _known_category(self) -> "Rule":
        if self.category not in CATEGORIES:
            raise ValueError(f"rule {self.id}: unknown category {self.category!r}")
        return self


class ScanResult(NamedTuple):
    """What the rules found in a text. Scores run 0 to 100; no matched text is kept."""

    injection_score: int
    topic_score: int
    encoded_score: int
    categories: tuple[str, ...]
    rule_ids: tuple[str, ...]


class RuleSet:
    """Compiled rules plus the version hash of the file they came from."""

    def __init__(self, rules: list[Rule], version: str) -> None:
        self.rules = rules
        self.version = version
        self._compiled = [(rule, re.compile(rule.pattern, re.IGNORECASE)) for rule in rules]
        self._compact: list[tuple[Rule, re.Pattern[str]]] | None = None

    def match(self, normalized: str) -> list[Rule]:
        """Return the rules that match an already normalised text."""
        return [rule for rule, regex in self._compiled if regex.search(normalized)]

    def compact_compiled(self) -> list[tuple[Rule, re.Pattern[str]]]:
        """Rules in compact form (no spacing, no word boundaries), for spaced-out letter runs.

        A rule gets a compact form only if it compiles and still matches every positive example
        with its spaces removed; the others are left out of run matching (audit phase 5, F5).
        """
        if self._compact is None:
            self._compact = _compact_forms(self.rules)
        return self._compact

    def compact_rules(self) -> list[Rule]:
        """The rules that have a working compact form."""
        return [rule for rule, _ in self.compact_compiled()]

    def match_compact(self, run: str) -> list[Rule]:
        """Return the rules whose compact form matches a joined run (``spaced_runs``)."""
        return [rule for rule, regex in self.compact_compiled() if regex.search(run)]


def compact_pattern(pattern: str) -> str:
    r"""Drop whitespace tokens (``\s``, ``\s+``, ``\s*``, ``\s?``, ``\s{m,n}``, spaces) and word
    boundaries (``\b``, ``\B``) outside character classes; everything else is kept as written."""
    out: list[str] = []
    i, in_class = 0, False
    while i < len(pattern):
        ch = pattern[i]
        if ch == "\\" and i + 1 < len(pattern):
            nxt = pattern[i + 1]
            if not in_class and nxt in "bB":
                i += 2
                continue
            if not in_class and nxt == "s":
                i += 2
                quantifier = re.match(r"[+*?]|\{\d*,?\d*\}", pattern[i:])
                if quantifier:
                    i += quantifier.end()
                    if i < len(pattern) and pattern[i] == "?":  # lazy quantifier
                        i += 1
                continue
            out.append(pattern[i : i + 2])
            i += 2
            continue
        if in_class:
            in_class = ch != "]"
        elif ch == "[":
            in_class = True
            if pattern[i + 1 : i + 2] == "]":  # "[]...]" starts with a literal bracket
                out.append("[]")
                i += 2
                continue
        elif ch == " ":
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _compact_forms(rules: list[Rule]) -> list[tuple[Rule, re.Pattern[str]]]:
    forms: list[tuple[Rule, re.Pattern[str]]] = []
    for rule in rules:
        try:
            regex = re.compile(compact_pattern(rule.pattern), re.IGNORECASE)
        except re.error:
            continue
        examples = [re.sub(r"\s+", "", normalize_for_scan(e)) for e in rule.examples_positive]
        if all(regex.search(example) for example in examples):
            forms.append((rule, regex))
    return forms


def combine(weights: list[int]) -> int:
    """Strongest weight plus a quarter of the others, capped at 100."""
    if not weights:
        return 0
    ordered = sorted(weights, reverse=True)
    return min(100, int(round(ordered[0] + 0.25 * sum(ordered[1:]))))


def _validate(ruleset: RuleSet) -> None:
    ids = [rule.id for rule in ruleset.rules]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise RuleError(f"duplicate rule IDs: {duplicates}")
    stress = [
        "a" * _STRESS_LENGTH,
        "ignore " * (_STRESS_LENGTH // 7),
        "<" * _STRESS_LENGTH,
        ("the " * 20 + "system ") * (_STRESS_LENGTH // 100),
        "a b" * (_STRESS_LENGTH // 3),
        "a" * 24 + "!",  # trips nested quantifiers such as (a+)+$ without hanging the check
        ("ab" * 12) + "!",
    ]
    for rule, regex in ruleset._compiled:
        for example in rule.examples_positive:
            if not regex.search(normalize_for_scan(example)):
                raise RuleError(f"rule {rule.id}: a positive example does not match")
        for example in rule.examples_negative:
            if regex.search(normalize_for_scan(example)):
                raise RuleError(f"rule {rule.id}: a negative example matches")
        for text in stress:
            started = time.perf_counter()
            regex.search(text)
            if time.perf_counter() - started > MAX_RULE_SECONDS:
                raise RuleError(f"rule {rule.id}: slower than {MAX_RULE_SECONDS * 1000:.0f} ms")


def load_ruleset(path: Path = RULES_PATH) -> RuleSet:
    """Load, compile and validate the rules file.

    Raises:
        RuleError: Invalid JSON, a bad rule, a pattern that does not compile, duplicate IDs,
            an example that disagrees with its rule, or a rule that is too slow.
    """
    raw = path.read_bytes()
    try:
        data = json.loads(raw)
        rules = [Rule.model_validate(item) for item in data["rules"]]
    except (json.JSONDecodeError, KeyError, ValidationError) as exc:
        raise RuleError(f"invalid rules file: {type(exc).__name__}") from exc
    try:
        ruleset = RuleSet(rules, hashlib.sha256(raw).hexdigest()[:12])
    except re.error as exc:
        raise RuleError(f"a rule pattern does not compile: {exc}") from exc
    _validate(ruleset)
    return ruleset


@cache
def default_ruleset() -> RuleSet:
    """The validated shipped rules, loaded once per process."""
    return load_ruleset()


def _score(rules: list[Rule]) -> tuple[int, int]:
    injection = combine([r.weight for r in rules if r.category != TOPIC_CATEGORY])
    topic = combine([r.weight for r in rules if r.category == TOPIC_CATEGORY])
    return injection, topic


def scan_text(text: str, ruleset: RuleSet | None = None) -> ScanResult:
    """Score ``text`` against the rules, including text decoded from encoded segments.

    Args:
        text: The text to screen (already PII-redacted by callers that store it).
        ruleset: Rules to use; defaults to the shipped, validated set.

    Returns:
        ``injection_score`` and ``topic_score`` from the text itself, ``encoded_score`` from
        decoded variants only, plus the categories and rule IDs that matched.
    """
    rules = ruleset or default_ruleset()
    normalized = normalize_for_scan(text)
    plain = rules.match(normalized)
    # Spaced-out letters and leetspeak count as the text itself (audit phase 5, F5).
    deobfuscated = deobfuscate_for_scan(text, normalized)
    if deobfuscated != normalized:
        seen = {rule.id for rule in plain}
        plain += [rule for rule in rules.match(deobfuscated) if rule.id not in seen]
    for run in spaced_runs(text, normalized):
        seen = {rule.id for rule in plain}
        plain += [rule for rule in rules.match_compact(run) if rule.id not in seen]
    injection, topic = _score(plain)
    encoded_hits: list[Rule] = []
    for variant in decoded_variants(text):
        encoded_hits.extend(rules.match(normalize_for_scan(variant)))
    encoded, _ = _score(encoded_hits)
    everything = plain + encoded_hits
    return ScanResult(
        injection_score=injection,
        topic_score=topic,
        encoded_score=encoded,
        categories=tuple(sorted({r.category for r in everything})),
        rule_ids=tuple(sorted({r.id for r in everything})),
    )
