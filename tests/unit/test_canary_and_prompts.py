"""Canary token and the 5.2 prompt versions (D-094)."""

from kb.generation.prompts import load_prompt
from kb.guardrails.canary import CANARY_SLOT, contains_canary, get_canary, render_canary


def test_the_canary_is_stable_within_a_process_and_looks_random() -> None:
    assert get_canary() == get_canary()
    assert get_canary().startswith("kbcanary-") and len(get_canary()) >= 20


def test_render_fills_the_slot_and_leaves_other_text_alone() -> None:
    out = render_canary(f"keep {CANARY_SLOT} secret")
    assert CANARY_SLOT not in out and get_canary() in out
    assert render_canary("no slot") == "no slot"


def test_contains_canary_ignores_case_and_separators() -> None:
    canary = get_canary()
    assert contains_canary(f"The marker is {canary}.")
    assert contains_canary(canary.upper())
    assert contains_canary(" - ".join(canary))  # spaced out letter by letter
    assert not contains_canary("nothing to see here")


def test_new_prompts_carry_the_canary_and_the_suspicious_rule() -> None:
    for name, version in (("answer", "2.2.0"), ("summarize", "1.1.0"), ("answer_multi", "1.1.0")):
        meta, body = load_prompt(name, version)
        assert meta.version == version
        assert get_canary() in body
        assert CANARY_SLOT not in body
        assert "suspicious" in body.lower()


def test_older_prompt_versions_still_load_unchanged() -> None:
    for name, version in (("answer", "1.0.0"), ("answer", "2.0.0"), ("answer", "2.1.0")):
        _, body = load_prompt(name, version)
        assert get_canary() not in body
