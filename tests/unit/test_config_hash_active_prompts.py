"""Phase 6 minor F5: the trace config hash follows the active prompt, not the folder listing."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from kb.api.app import _active_prompts, _config_hash
from kb.config import Settings
from kb.generation.prompts import reset_registries, sha256_of
from kb.observability.cost import PricingTable

ANSWER_V200 = Path(__file__).resolve().parents[2] / "prompts" / "answer.v2.0.0.md"


def _write_two_versions(root: Path) -> None:
    """Two valid answer versions: the released 2.0.0 and a draft 2.1.0 with the same body."""
    text = ANSWER_V200.read_text(encoding="utf-8")
    (root / "answer.v2.0.0.md").write_text(text, encoding="utf-8")
    (root / "answer.v2.1.0.md").write_text(re.sub(r"2\.0\.0", "2.1.0", text), encoding="utf-8")
    (root / "registry.json").write_text(
        '{"prompts": {"answer": {"active": "2.0.0", "history": []}}}', encoding="utf-8"
    )
    # Both versions are locked: the registry requires every active version to be released.
    (root / "registry.lock").write_text(
        f"{sha256_of(root / 'answer.v2.0.0.md')}  answer.v2.0.0.md\n"
        f"{sha256_of(root / 'answer.v2.1.0.md')}  answer.v2.1.0.md\n",
        encoding="utf-8",
    )


def _hash(cfg: Settings) -> str:
    return _config_hash(cfg, PricingTable.load(cfg.PRICING_FILE))


def test_switching_the_active_prompt_changes_the_config_hash(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _write_two_versions(tmp_path)
    monkeypatch.setattr("kb.generation.prompts.get_prompts_dir", lambda: tmp_path)
    reset_registries()
    cfg = Settings()

    before = _hash(cfg)
    assert _active_prompts()["answer"].startswith("2.0.0:")

    (tmp_path / "registry.json").write_text(
        '{"prompts": {"answer": {"active": "2.1.0", "history": []}}}', encoding="utf-8"
    )
    reset_registries()

    assert _active_prompts()["answer"].startswith("2.1.0:")
    assert _hash(cfg) != before


def test_an_unchanged_active_prompt_keeps_the_config_hash(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _write_two_versions(tmp_path)
    monkeypatch.setattr("kb.generation.prompts.get_prompts_dir", lambda: tmp_path)
    reset_registries()
    cfg = Settings()

    assert _hash(cfg) == _hash(cfg)


def test_an_unreadable_active_prompt_is_recorded_as_invalid_not_raised(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _write_two_versions(tmp_path)
    (tmp_path / "answer.v2.0.0.md").write_text("not a prompt file", encoding="utf-8")
    monkeypatch.setattr("kb.generation.prompts.get_prompts_dir", lambda: tmp_path)
    reset_registries()

    assert _active_prompts()["answer"] == "invalid"


def test_changed_file_content_changes_the_config_hash_when_the_lock_is_bypassed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """P6-F5 (7.1): the hash follows the active file's sha256, not just its version string.

    The scratch copy re-writes the lock after the edit, which is what bypassing it means; the
    real registry would refuse the edited file at startup.
    """
    _write_two_versions(tmp_path)
    monkeypatch.setattr("kb.generation.prompts.get_prompts_dir", lambda: tmp_path)
    reset_registries()
    cfg = Settings()
    before = _hash(cfg)
    version_before = _active_prompts()["answer"].split(":")[0]

    active = tmp_path / "answer.v2.0.0.md"
    active.write_text(active.read_text(encoding="utf-8") + "\nAn added line.\n", encoding="utf-8")
    (tmp_path / "registry.lock").write_text(
        f"{sha256_of(active)}  answer.v2.0.0.md\n"
        f"{sha256_of(tmp_path / 'answer.v2.1.0.md')}  answer.v2.1.0.md\n",
        encoding="utf-8",
    )
    reset_registries()

    assert _active_prompts()["answer"].split(":")[0] == version_before  # same version string
    assert _hash(cfg) != before  # different file content


def test_the_hash_covers_every_registry_prompt_not_only_the_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kb.generation.prompts import get_registry

    reset_registries()
    assert set(_active_prompts()) == set(get_registry().names())
