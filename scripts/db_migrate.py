"""Migrate the local TEST database to the newest revision (``make db-migrate``).

The test suite never uses ``DATABASE_URL`` (it holds the real database, D-049): it uses
``TEST_DATABASE_URL``, which defaults to the ``kb-postgres`` container. This script runs
``alembic upgrade head`` against exactly that database, after the same "must be this machine"
check the tests apply, so it can never touch Supabase. To migrate the real database, set
``DATABASE_URL`` yourself and run ``uv run alembic upgrade head`` (see CLAUDE.md, A3).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    """Upgrade the test database; return a process exit code."""
    sys.path.insert(0, str(ROOT))
    from tests.db_guard import UnsafeTestDatabaseError, resolve_test_database_url

    try:
        url = resolve_test_database_url()
    except UnsafeTestDatabaseError as exc:
        print(exc, file=sys.stderr)
        return 2
    os.environ["DATABASE_URL"] = url
    os.chdir(ROOT)

    from alembic import command
    from alembic.config import Config

    from kb.config import get_settings

    get_settings.cache_clear()
    print(f"Migrating the test database to head ({url.rsplit('@', 1)[-1]}) ...")
    command.upgrade(Config("alembic.ini"), "head")
    print("Done. Run `make check` (or `uv run pytest`).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
