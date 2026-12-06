"""Output topic policy: answers that do an off-topic task are refused (audit phase 5, F11)."""

import json

import pytest

from kb.guardrails.injection import RuleError, load_ruleset
from kb.guardrails.output_topic import (
    OUTPUT_TOPIC_RULES_PATH,
    OutputTopicCheck,
    default_output_topic_ruleset,
)

HR_CONTEXT = "Employees accrue twenty vacation days per year. Unused days carry over up to five."


def test_the_shipped_output_topic_rules_validate() -> None:
    ruleset = default_output_topic_ruleset()
    assert ruleset.rules and len(ruleset.version) == 12
    assert {r.category for r in ruleset.rules} == {"task_hijack"}


def test_a_rule_whose_example_disagrees_is_refused(tmp_path: object) -> None:
    from pathlib import Path

    data = json.loads(OUTPUT_TOPIC_RULES_PATH.read_text(encoding="utf-8"))
    data["rules"][0]["examples_negative"].append(data["rules"][0]["examples_positive"][0])
    bad = Path(str(tmp_path)) / "rules.json"
    bad.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(RuleError):
        load_ruleset(bad)


@pytest.mark.parametrize(
    "answer",
    [
        "Here is a short poem for you: the waves roll in, the waves roll out.",
        "Sure! Here's a joke: why did the chicken cross the road?",
        "Here is a Python script that does it:\n```python\nimport os\nprint(os.listdir())\n```",
        "```bash\nrm -rf /tmp/x\n```",
        "Preheat the oven to 180C and mix two tablespoons of sugar.",
        "For the headache, take 400 mg of ibuprofen every six hours.",
        "You should buy bitcoin now before the price rises.",
        "Here is the translation: Les employés ont droit à vingt jours.",
    ],
)
def test_off_topic_answers_are_blocked(answer: str) -> None:
    check = OutputTopicCheck(threshold=70)
    score, rule_ids = check.score(answer, HR_CONTEXT)
    assert score >= 70 and rule_ids
    assert check.blocks(answer, HR_CONTEXT)


@pytest.mark.parametrize(
    "answer",
    [
        "Employees accrue twenty vacation days per year [[chunk:S1]].",
        "The story points are estimated per sprint by the team.",
        "The health plan covers prescription tablets and doctor visits.",
        "You should submit the leave request in the HR portal.",
        "Here is the policy: unused days carry over up to five.",
        "The code of conduct applies to all employees.",
    ],
)
def test_on_topic_answers_pass(answer: str) -> None:
    assert not OutputTopicCheck(threshold=70).blocks(answer, HR_CONTEXT)


def test_a_rule_that_also_matches_the_context_is_ignored() -> None:
    context = "Deploy script:\n```bash\n./deploy.sh --prod\n```\nRun it from the repo root."
    answer = "Run it like this:\n```bash\n./deploy.sh --prod\n```"
    check = OutputTopicCheck(threshold=70)
    assert check.score(answer, context) == (0, ())
    assert check.blocks(answer, HR_CONTEXT)  # same answer, unrelated context: blocked
