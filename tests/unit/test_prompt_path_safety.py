"""Phase 6 minor F8: a prompt name or version cannot point outside ``prompts/``."""

from __future__ import annotations

from pathlib import Path

import pytest

from kb.generation.prompts import PromptLoadError, PromptRegistry, prompt_file_name


@pytest.mark.parametrize(
    "version",
    [
        "../../../outside",
        "..\\..\\outside",
        "2.2.0/../../x",
        "2.2",
        "2.2.0.1",
        "2.2.0 ",
        "",
    ],
)
def test_a_version_that_is_not_semver_is_refused_before_any_path_is_built(version: str) -> None:
    with pytest.raises(PromptLoadError, match="Invalid prompt version"):
        prompt_file_name("answer", version)


@pytest.mark.parametrize("name", ["../answer", "answer/../x", "Answer", "1answer", "", "a-b"])
def test_a_name_that_is_not_a_lowercase_identifier_is_refused(name: str) -> None:
    with pytest.raises(PromptLoadError, match="Invalid prompt name"):
        prompt_file_name(name, "1.0.0")


def test_a_valid_name_and_version_still_produce_the_usual_file_name() -> None:
    assert prompt_file_name("answer", "2.2.0") == "answer.v2.2.0.md"


def test_show_with_a_traversal_version_reads_nothing_outside_the_prompts_folder(
    tmp_path: Path,
) -> None:
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    outside = tmp_path / "answer.v9.9.9.md"
    outside.write_text("---\nname: answer\nversion: 9.9.9\n---\nSECRET BODY\n", encoding="utf-8")
    registry = PromptRegistry(prompts)

    with pytest.raises(PromptLoadError, match="Invalid prompt version"):
        registry.get("answer", "../../answer.v9.9.9")


# P6-F8 (7.1): every CLI --version / --prompt argument is validated before a path is built.
HOSTILE_VERSIONS = [
    "..",
    "../x",
    "..\\..\\x",
    "/etc/passwd",
    "C:\\Windows\\win.ini",
    "2.2.0\x00",
    "2.2.0\x00../../x",
    "2.2.0\n",
    "\u0662.\u0662.\u0660",  # Arabic-Indic digits: \d would accept them
    "9" * 5000 + ".0.0",
    "A" * 100_000,
]
VALID_VERSIONS = ["0.0.1", "1.0.0", "2.2.0", "10.20.30"]


@pytest.mark.parametrize("version", HOSTILE_VERSIONS)
def test_hostile_versions_are_refused_with_one_message_whether_or_not_a_file_exists(
    version: str, tmp_path: Path
) -> None:
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "answer.v1.0.0.md").write_text("x", encoding="utf-8")
    registry = PromptRegistry(prompts)
    messages = set()
    for name in ("answer", "no_such_prompt"):  # an existing prompt and one that does not exist
        with pytest.raises(PromptLoadError) as exc:
            registry.get(name, version)
        messages.add(str(exc.value).replace(name, "<n>"))
    assert len(messages) == 1
    assert "Invalid prompt version" in messages.pop()
    assert len(str(exc.value)) < 200  # an overlong argument is not echoed back whole


@pytest.mark.parametrize("version", HOSTILE_VERSIONS)
def test_path_for_and_parse_overrides_refuse_hostile_versions(version: str, tmp_path: Path) -> None:
    from kb.generation.prompts import parse_prompt_overrides

    with pytest.raises(PromptLoadError):
        PromptRegistry(tmp_path).path_for("answer", version)
    _overrides_refuse_or_strip_to_a_clean_value("answer", version, parse_prompt_overrides)


@pytest.mark.parametrize(
    "name", ["answer\n", "answer\x00", "a" * 200, "ans/wer", "ans" + chr(92) + "wer"]
)
def test_hostile_prompt_names_are_refused(name: str, tmp_path: Path) -> None:
    from kb.generation.prompts import parse_prompt_overrides

    with pytest.raises(PromptLoadError):
        PromptRegistry(tmp_path).path_for(name, "1.0.0")
    _overrides_refuse_or_strip_to_a_clean_value(name, "1.0.0", parse_prompt_overrides)


@pytest.mark.parametrize("version", VALID_VERSIONS)
def test_valid_versions_resolve_inside_the_prompts_folder(version: str, tmp_path: Path) -> None:
    registry = PromptRegistry(tmp_path)
    path = registry.path_for("answer", version)
    assert path.parent == tmp_path.resolve() and path.name == f"answer.v{version}.md"


def test_a_symlink_that_leaves_the_prompts_folder_is_refused(tmp_path: Path) -> None:
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text("SECRET", encoding="utf-8")
    link = prompts / "answer.v1.0.0.md"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available here (Windows without developer mode)")
    with pytest.raises(PromptLoadError, match="Invalid prompt"):
        PromptRegistry(prompts).path_for("answer", "1.0.0")


def test_cli_show_refuses_a_traversal_version() -> None:
    from typer.testing import CliRunner

    from kb.cli import app

    result = CliRunner().invoke(app, ["prompts", "show", "answer", "--version", "../../x"])
    assert result.exit_code != 0
    assert "Invalid prompt version" in result.output


def _overrides_refuse_or_strip_to_a_clean_value(name: str, version: str, parse: object) -> None:
    """``--prompt`` trims surrounding whitespace; what remains must still be a valid reference.

    Only whitespace is trimmed, so a trailing newline from a shell variable is tolerated while
    anything else hostile is refused.
    """
    assert callable(parse)
    if name.strip() == name and version.strip() == version:
        with pytest.raises(ValueError):
            parse([f"{name}={version}"])
        return
    try:
        parsed = parse([f"{name}={version}"])
    except ValueError:
        return
    ((n, v),) = parsed.items()
    assert (n, v) == (name.strip(), version.strip())
    prompt_file_name(n, v)  # the trimmed value is valid
