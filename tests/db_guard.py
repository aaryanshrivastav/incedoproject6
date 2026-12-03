"""Test-database guard: the test suite may only ever touch a local, disposable Postgres.

Integration tests TRUNCATE tables and the migration test downgrades to ``base``, so pointing
them at the real database (Supabase, in ``.env``) would wipe it. Tests therefore ignore
``DATABASE_URL`` and use ``TEST_DATABASE_URL`` instead, which defaults to the ``kb-postgres``
container from ``docker compose`` and must point at this machine (audit C2).
"""

import os
from collections.abc import Mapping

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
