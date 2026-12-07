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
