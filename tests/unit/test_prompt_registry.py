"""6.2 (E6.3): prompt registry header rules, lock, active pointer, rendering, overrides."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from kb.config import Settings
from kb.generation.prompts import (
    PromptLoadError,
    PromptRegistry,
    PromptRenderError,
    prompt_overrides,
    sha256_of,
)

ROOT = Path(__file__).resolve().parents[2]


def _file(root: Path, fname: str, fver: str, *, body: str = "Hello.", **over: str | None) -> Path:
    fields: dict[str, str | None] = {
        "name": fname,
        "version": fver,
        "purpose": "Test prompt",
        "variables": "[]",
        "changelog": f"{fver}: first",
    }
    fields.update(over)
    head = "\n".join(f"{k}: {v}" for k, v in fields.items() if v is not None)
    path = root / f"{fname}.v{fver}.md"
    path.write_text(f"---\n{head}\n---\n\n{body}\n", encoding="utf-8")
    return path


def _registry(root: Path, name: str = "demo", active: str = "1.0.0", released: bool = True):
    reg = PromptRegistry(root)
    reg.write_registry(
        {
            "schema": 1,
            "prompts": {
                name: {
                    "active": active,
                    "history": [
                        {
                            "action": "bootstrap",
                            "from": None,
                            "to": active,
                            "date": "2026-01-01T00:00:00Z",
                            "report": None,
                            "operator": "t",
                        }
                    ],
                }
            },
        }
    )
    reg.write_lock({})
    if released:
        reg.release(name, active)
    return reg


@pytest.fixture
def root(tmp_path: Path) -> Path:
    _file(tmp_path, "demo", "1.0.0")
    _registry(tmp_path)
    return tmp_path


def test_valid_folder_has_no_problems(root: Path) -> None:
    assert PromptRegistry(root).validate() == []


@pytest.mark.parametrize(
    ("override", "fragment"),
    [
        ({"purpose": None}, "'purpose' is missing"),
        ({"variables": None}, "'variables' is missing"),
        ({"changelog": None}, "'changelog' is missing"),
        ({"name": "other"}, "does not match the file name"),
        ({"version": "1.0"}, "not semver"),
        ({"version": "1.0.1", "changelog": "1.0.0: x"}, "does not match the file name"),
        ({"changelog": "something else"}, "changelog must mention version"),
        ({"purpose": ""}, "purpose is empty"),
        ({"variables": "[extra]"}, "declared but never used"),
    ],
)
def test_header_rule_is_enforced(
    tmp_path: Path, override: dict[str, str | None], fragment: str
) -> None:
    _file(tmp_path, "demo", "1.0.0", **override)
    _registry(tmp_path, released=False)
    problems = PromptRegistry(tmp_path).validate()
    assert any(fragment in p for p in problems), problems


def test_slot_without_declared_variable_is_a_problem(tmp_path: Path) -> None:
    _file(tmp_path, "demo", "1.0.0", body="Use {{topic}} here.")
    _registry(tmp_path, released=False)
    assert any("not in variables" in p for p in PromptRegistry(tmp_path).validate())


def test_file_name_mismatch_is_a_problem(tmp_path: Path) -> None:
    (tmp_path / "bad name.md").write_text("x", encoding="utf-8")
    _file(tmp_path, "demo", "1.0.0")
    _registry(tmp_path)
    assert any("not a <name>.vX.Y.Z.md" in p for p in PromptRegistry(tmp_path).validate())


def test_edited_released_file_fails_lock_and_startup_check(root: Path) -> None:
    path = root / "demo.v1.0.0.md"
    path.write_text(path.read_text(encoding="utf-8") + "\nextra line\n", encoding="utf-8")
    reg = PromptRegistry(root)
    with pytest.raises(PromptLoadError, match="immutable"):
        reg.check()
    with pytest.raises(PromptLoadError, match="immutable"):
        reg.get("demo")


def test_released_file_missing_from_lock_fails(tmp_path: Path) -> None:
    _file(tmp_path, "demo", "1.0.0")
    _registry(tmp_path, released=False)
    with pytest.raises(PromptLoadError, match="missing from"):
        PromptRegistry(tmp_path).get("demo")


def test_active_pointer_resolves_and_explicit_version_wins(root: Path) -> None:
    _file(root, "demo", "1.0.1", changelog="1.0.1: next")
    reg = PromptRegistry(root)
    assert reg.get("demo").meta.version == "1.0.0"
    assert reg.get("demo", "1.0.1").meta.version == "1.0.1"  # a draft is loadable by version
    assert reg.drafts() == [("demo", "1.0.1")]


def test_override_beats_active_but_explicit_beats_override(root: Path) -> None:
    _file(root, "demo", "1.0.1", changelog="1.0.1: next")
    reg = PromptRegistry(root)
    with prompt_overrides({"demo": "1.0.1"}):
        assert reg.get("demo").meta.version == "1.0.1"
        assert reg.get("demo", "1.0.0").meta.version == "1.0.0"
    assert reg.get("demo").meta.version == "1.0.0"


def test_missing_variable_fails_render_and_unknown_is_rejected(tmp_path: Path) -> None:
    _file(tmp_path, "demo", "1.0.0", body="Topic: {{topic}}", variables="[topic]")
    reg = _registry(tmp_path)
    with pytest.raises(PromptRenderError, match="missing variables"):
        reg.render("demo")
    with pytest.raises(PromptRenderError, match="unknown variables"):
        reg.render("demo", topic="x", other="y")
    _, text = reg.render("demo", topic="cats")
    assert "Topic: cats" in text


def test_hash_ignores_line_endings(tmp_path: Path) -> None:
    lf = tmp_path / "a.md"
    crlf = tmp_path / "b.md"
    lf.write_bytes(b"a\nb\n")
    crlf.write_bytes(b"a\r\nb\r\n")
    assert sha256_of(lf) == sha256_of(crlf)


def test_overrides_are_rejected_outside_local_and_test() -> None:
    base = {"APP_ENV": "production"}
    for field, value in (("ANSWER_PROMPT_VERSION", "2.0.0"), ("PROMPTS_DIR", "/tmp/x")):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, **{**base, field: value})  # type: ignore[arg-type]


def test_repository_prompts_validate() -> None:
    assert PromptRegistry(ROOT / "prompts").validate() == []


def test_only_the_registry_reads_prompt_files() -> None:
    """No module outside generation/prompts.py opens prompts/*.md or builds prompt paths (I9)."""
    pattern = re.compile(
        r"/ [\"']prompts[\"']|[\"']prompts[\"'] /|\.v\d+\.\d+\.\d+\.md|DEFAULT_PROMPTS_DIR"
    )
    allowed = {
        ROOT / "src" / "kb" / "generation" / "prompts.py",
        ROOT / "src" / "kb" / "prompts_cli.py",
        ROOT / "src" / "kb" / "config.py",
    }
    offenders: list[str] = []
    for base in (ROOT / "src", ROOT / "scripts"):
        for path in base.rglob("*.py"):
            if path in allowed:
                continue
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                code = line.split("#", 1)[0]
                if pattern.search(code):
                    offenders.append(f"{path.relative_to(ROOT)}:{lineno}")
    assert offenders == []


def test_registry_json_is_well_formed() -> None:
    data = json.loads((ROOT / "prompts" / "registry.json").read_text(encoding="utf-8"))
    assert data["prompts"]
    for entry in data["prompts"].values():
        assert entry["active"] and entry["history"]
