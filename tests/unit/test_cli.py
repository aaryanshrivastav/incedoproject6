"""Unit tests for the CLI entry points."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import UUID

import pytest
from typer.testing import CliRunner

import kb.cli as cli_module
from kb import __version__
from kb.cli import app
from kb.ingestion.pipeline import DIRECTORY_SUFFIXES

runner = CliRunner()


@asynccontextmanager
async def _fake_session_scope() -> AsyncIterator[object]:
    yield object()


def test_kb_version_command() -> None:
    """The kb version command prints the correct version."""
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert f"kb version {__version__}" in result.stdout


def test_directory_ingest_does_not_collect_txt() -> None:
    """Directory ingest only collects formats that have a parser; .txt has none."""
    assert ".txt" not in DIRECTORY_SUFFIXES
    assert {".pdf", ".docx", ".html", ".csv", ".xlsx"} <= DIRECTORY_SUFFIXES


def test_docs_list_unknown_hub_fails_and_does_not_create_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Listing with an unknown --hub exits 1 and never creates the hub (audit M12)."""
    created: list[str] = []

    class _Hubs:
        def __init__(self, session: object) -> None:
            pass

        async def get_by_name(self, org_id: UUID, name: str) -> None:
            return None

        async def get_or_create(self, org_id: UUID, name: str) -> None:
            created.append(name)
            raise AssertionError("docs list must not create hubs")

    class _Docs:
        def __init__(self, session: object) -> None:
            pass

        async def list(self, *args: object, **kwargs: object) -> list[object]:
            return []

    monkeypatch.setattr(cli_module, "HubRepository", _Hubs)
    monkeypatch.setattr(cli_module, "DocumentRepository", _Docs)
    monkeypatch.setattr(cli_module, "session_scope", _fake_session_scope)
    monkeypatch.setattr(
        cli_module,
        "get_settings",
        lambda: SimpleNamespace(DEFAULT_ORG_ID=UUID(int=1)),
    )

    result = runner.invoke(app, ["docs", "list", "--hub", "typo-hub"])

    assert result.exit_code == 1
    assert "No hub named 'typo-hub'" in result.output
    assert created == []


def test_eval_database_guard_allows_localhost_and_prints_only_the_host(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli_module._guard_eval_database(
        "postgresql+psycopg://kb:secret@localhost:5433/kb", allow_remote=False
    )
    out = capsys.readouterr().out
    assert "Database host: localhost" in out
    assert "secret" not in out and "kb:" not in out


def test_eval_database_guard_refuses_remote_host_without_the_flag(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import typer

    with pytest.raises(typer.Exit) as exc:
        cli_module._guard_eval_database(
            "postgresql+psycopg://postgres.proj:pw@db.example.supabase.com:5432/postgres",
            allow_remote=False,
        )
    assert exc.value.exit_code == 1
    captured = capsys.readouterr()
    assert "db.example.supabase.com" in captured.err
    assert "--allow-remote-db" in captured.err
    assert "pw" not in captured.out + captured.err


def test_eval_database_guard_allows_remote_host_with_the_flag() -> None:
    cli_module._guard_eval_database(
        "postgresql+psycopg://u:p@db.example.supabase.com:5432/postgres", allow_remote=True
    )
