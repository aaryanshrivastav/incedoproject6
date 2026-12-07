"""Test-database guard: the test suite may only ever touch a local, disposable Postgres.

Integration tests TRUNCATE tables and the migration test downgrades to ``base``, so pointing
them at the real database (Supabase, in ``.env``) would wipe it. Tests therefore ignore
``DATABASE_URL`` and use ``TEST_DATABASE_URL`` instead, which defaults to the ``kb-postgres``
container from ``docker compose`` and must point at this machine (audit C2).
"""

import os
from collections.abc import Callable, Mapping
from typing import Any

from sqlalchemy.engine import make_url

DEFAULT_TEST_DATABASE_URL = "postgresql+psycopg://kb:kb@localhost:5433/kb"
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class UnsafeTestDatabaseError(RuntimeError):
    """Raised when the test database is not a local Postgres."""


def assert_local_database(url: str) -> str:
    """Return ``url`` if it targets this machine, otherwise raise UnsafeTestDatabaseError.

    The host must be exactly ``localhost``, ``127.0.0.1`` or ``::1``. A missing host (a unix
    socket or a malformed URL), a LAN address, or a look-alike such as
    ``localhost.example.com`` is rejected, and so is a URL that cannot be parsed.
    """
    try:
        host = make_url(url).host
    except Exception as exc:
        raise UnsafeTestDatabaseError("The test database URL cannot be parsed.") from exc
    if host is None or host.lower() not in LOCAL_HOSTS:
        raise UnsafeTestDatabaseError(
            f"Refusing to run tests: the test database host is {host!r}, not this machine. "
            "Tests truncate tables and run migrations, so they may only use a local Postgres. "
            "Start the container with `docker compose up -d` and unset TEST_DATABASE_URL, or "
            "point it at localhost."
        )
    return url


def resolve_test_database_url(environ: Mapping[str, str] | None = None) -> str:
    """Return the validated test database URL: ``TEST_DATABASE_URL`` or the local default.

    ``DATABASE_URL`` is deliberately never consulted.
    """
    env = os.environ if environ is None else environ
    url = env.get("TEST_DATABASE_URL", "").strip() or DEFAULT_TEST_DATABASE_URL
    return assert_local_database(url)


NO_SCHEMA_MESSAGE = "database has no schema: run make db-migrate"
# Tests that migrate the database themselves may start from an empty one.
SELF_MIGRATING_TESTS = frozenset({"test_migrations.py", "test_migration_007.py"})


def migration_head() -> str | None:
    """The newest Alembic revision in ``migrations/`` (None if it cannot be read)."""
    try:
        from alembic.config import Config
        from alembic.script import ScriptDirectory

        return ScriptDirectory.from_config(Config("alembic.ini")).get_current_head()
    except Exception:  # a broken alembic setup is reported by the migration tests themselves
        return None


def schema_problem(
    url: str,
    *,
    expected_head: str | None = None,
    connect: Callable[[str], Any] | None = None,
) -> str | None:
    """Why the test database cannot run the integration tests, or None if it can.

    Checks, in order: the server answers, ``alembic_version`` exists (the schema was ever
    created), and the stored revision is the newest one. Each failure names the command that
    fixes it, so a fresh clone gets a readable message instead of a wall of
    ``UndefinedTable`` errors (P5-F6).

    Args:
        url: The validated local test database URL (SQLAlchemy form).
        expected_head: The newest revision; omit to skip the "out of date" check.
        connect: Opens a synchronous connection from a plain ``postgresql://`` URL (tests inject
            a fake; the default is psycopg).
    """
    if connect is None:
        import psycopg

        connect = psycopg.connect
    plain = make_url(url).set(drivername="postgresql").render_as_string(hide_password=False)
    try:
        with connect(plain) as conn:
            present = conn.execute("SELECT to_regclass('public.alembic_version')").fetchone()
            if present is None or present[0] is None:
                return NO_SCHEMA_MESSAGE
            row = conn.execute("SELECT version_num FROM alembic_version").fetchone()
    except Exception as exc:
        return (
            "The local test database is unreachable "
            f"({type(exc).__name__}). Start it with `docker compose up -d` (make up)."
        )
    current = row[0] if row else None
    if current is None:
        return NO_SCHEMA_MESSAGE
    if expected_head is not None and current != expected_head:
        return (
            f"database schema is out of date (at {current}, newest is {expected_head}): "
            "run make db-migrate"
        )
    return None
