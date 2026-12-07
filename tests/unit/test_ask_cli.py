"""Unit tests for the 'kb ask' command line interface."""

import re

from typer.testing import CliRunner

from kb.cli import app

runner = CliRunner()

# Rich colours help text when GITHUB_ACTIONS is set (as on the CI runner), which splits option
# names with escape codes. The test checks the words, not the styling, so strip the codes first.
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def test_ask_cli_help() -> None:
    """Verify kb ask --help displays options and trusted dev tool disclaimer."""
    result = runner.invoke(app, ["ask", "--help"])
    assert result.exit_code == 0
    text = _ANSI.sub("", result.stdout)
    assert "--hub" in text
    assert "--user-tag" in text
    assert "--show-context" in text
    assert "--json" in text
    assert "trusted development tool" in text


def test_ask_cli_missing_question_fails() -> None:
    """Verify invoking ask without question argument fails with usage error."""
    result = runner.invoke(app, ["ask"])
    assert result.exit_code != 0
    output = result.output or ""
    assert "Missing argument" in output or "Usage:" in output or result.exit_code == 2
