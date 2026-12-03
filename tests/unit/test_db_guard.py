"""Tests for the test-database guard (audit C2): tests may only touch a local Postgres."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.db_guard import (
    DEFAULT_TEST_DATABASE_URL,
    UnsafeTestDatabaseError,
    assert_local_database,
    resolve_test_database_url,
)

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "url",
    [
        "postgresql+psycopg://kb:kb@localhost:5433/kb",
        "postgresql+psycopg://kb:kb@127.0.0.1:5432/kb",
        "postgresql://u:p@[::1]:5432/db",
        "postgresql+psycopg://kb:kb@LOCALHOST/kb",
    ],
)
def test_local_hosts_are_accepted(url: str) -> None:
    assert assert_local_database(url) == url


@pytest.mark.parametrize(
    "url",
    [
        "postgresql+psycopg://postgres.abc:pw@aws-1-eu-west-1.pooler.supabase.com:5432/postgres",
        "postgresql+psycopg://postgres:pw@db.abcdefgh.supabase.co:5432/postgres",
        "postgresql+psycopg://kb:kb@localhost.example.com:5433/kb",
        "postgresql+psycopg://kb:kb@10.0.0.5:5433/kb",
        "postgresql+psycopg://kb:kb@192.168.1.20/kb",
        "postgresql+psycopg://localhost:pw@evil.example.com/kb",  # 'localhost' as the username
        "postgresql+psycopg://kb:kb@kb-postgres:5432/kb",
        "postgresql+psycopg:///kb",  # no host: unix socket or malformed
        "not a url",
        "",
    ],
)
def test_non_local_or_unparseable_urls_are_rejected(url: str) -> None:
    with pytest.raises(UnsafeTestDatabaseError):
        assert_local_database(url)


def test_default_is_the_compose_container() -> None:
    assert DEFAULT_TEST_DATABASE_URL == "postgresql+psycopg://kb:kb@localhost:5433/kb"
    assert resolve_test_database_url({}) == DEFAULT_TEST_DATABASE_URL
    assert resolve_test_database_url({"TEST_DATABASE_URL": "  "}) == DEFAULT_TEST_DATABASE_URL


def test_database_url_is_never_consulted() -> None:
    """The real database URL in the environment cannot leak into the test database."""
    env = {"DATABASE_URL": "postgresql+psycopg://x:y@db.proj.supabase.co:5432/postgres"}

    assert resolve_test_database_url(env) == DEFAULT_TEST_DATABASE_URL


def test_explicit_local_override_is_honoured() -> None:
    url = "postgresql+psycopg://a:b@127.0.0.1:6543/scratch"

    assert resolve_test_database_url({"TEST_DATABASE_URL": url}) == url


def test_explicit_remote_override_is_refused() -> None:
    with pytest.raises(UnsafeTestDatabaseError, match="not this machine"):
        resolve_test_database_url(
            {"TEST_DATABASE_URL": "postgresql+psycopg://a:b@db.proj.supabase.co/postgres"}
        )


def test_this_session_runs_against_the_local_test_database() -> None:
    """tests/conftest.py pinned DATABASE_URL, whatever .env or the shell said."""
    assert_local_database(os.environ["DATABASE_URL"])


def test_a_remote_test_database_stops_the_whole_run_before_any_test() -> None:
    """A pytest run with a remote TEST_DATABASE_URL exits with code 2 and collects nothing."""
    env = {
        **os.environ,
        "TEST_DATABASE_URL": "postgresql+psycopg://a:b@db.proj.supabase.co:5432/postgres",
    }
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/unit/test_db_guard.py", "--co", "-q"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert proc.returncode == 2
    assert "Refusing to run tests" in proc.stdout + proc.stderr
