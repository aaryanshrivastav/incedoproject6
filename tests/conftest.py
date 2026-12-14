"""Session-wide test setup: database safety (audit C2) and the shared database fixtures.

Every test process talks to the local test database only (``tests/db_guard.py``). The fixtures
live here, not in ``tests/integration``, because adversarial and e2e tests use the real
database too.
"""

import asyncio
import os
import sys
from collections.abc import AsyncIterator, Iterator

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from tests.db_guard import (
    SELF_MIGRATING_TESTS,
    UnsafeTestDatabaseError,
    assert_local_database,
    migration_head,
    resolve_test_database_url,
    schema_problem,
)

# Ensure WindowsSelectorEventLoopPolicy is set on Windows (psycopg async needs it)
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Deselect ``perf`` tests unless the run asks for them with ``-m`` (7.1).

    Absolute timings describe one machine, so they stay out of the blocking run. Deselecting
    (not skipping) keeps them from showing up as skips; ``pytest -m perf`` runs them.
    """
    if "perf" in (config.getoption("markexpr") or ""):
        return
    kept = [item for item in items if item.get_closest_marker("perf") is None]
    dropped = [item for item in items if item.get_closest_marker("perf") is not None]
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = kept


def pytest_collection_finish(session: pytest.Session) -> None:
    """Stop early, with the fix, when integration tests are selected but the database is not
    migrated (P5-F6). Without this a fresh clone gets pages of ``UndefinedTable`` errors."""
    needs_db = [
        item
        for item in session.items
        if (item.get_closest_marker("integration") or "db_session" in item.fixturenames)
        and item.path.name not in SELF_MIGRATING_TESTS
    ]
    if not needs_db:
        return
    problem = schema_problem(resolve_test_database_url(), expected_head=migration_head())
    if problem is not None:
        pytest.exit(problem, returncode=2)


def pytest_configure(config: pytest.Config) -> None:
    """Pin DATABASE_URL to the validated local test database, or stop the run.

    ``.env`` holds the real (Supabase) URL. Overriding the process environment here makes
    Settings, Alembic and every fixture use the test database instead, whatever ``.env`` or the
    caller's shell says.
    """
    try:
        url = resolve_test_database_url()
    except UnsafeTestDatabaseError as exc:
        pytest.exit(str(exc), returncode=2)
    os.environ["DATABASE_URL"] = url
    # The grounding check defaults to a 749 MB NLI model (D-113). Tests use the word-overlap
    # double unless a test injects a scorer itself; the real model runs only in the eval.
    os.environ["GROUNDING_NLI_MODEL"] = "fake"
    # Production-mode settings built by tests must not depend on a developer's .env (6.1).
    os.environ["TRACE_HASH_SALT"] = "test-trace-salt"
    # Security tests must run with the guard on and failing closed, whatever a developer's .env
    # says (a local .env may switch it off for speed). A test that needs it off passes that
    # explicitly to Settings, which wins over the environment.
    os.environ["GUARD_ENABLED"] = "true"
    os.environ["GUARD_FAIL_MODE"] = "closed"

    try:
        from kb.config import get_settings

        get_settings.cache_clear()
        settings = get_settings()
        os.environ["REDIS_URL"] = settings.REDIS_URL
        os.environ["JWT_SECRET"] = settings.JWT_SECRET
        os.environ["EMBEDDING_DIM"] = str(settings.EMBEDDING_DIM)
    except Exception:  # settings may be incomplete in a bare environment; tests will say so
        pass


@pytest_asyncio.fixture
async def db_engine() -> AsyncIterator[AsyncEngine]:
    """Create asynchronous SQLAlchemy engine for tests that use the real (local) database."""
    test_db_url = resolve_test_database_url()
    engine = create_async_engine(test_db_url, echo=False, pool_pre_ping=True)
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
    except Exception as exc:
        await engine.dispose()
        pytest.fail(
            "The local test database is unreachable. Start it with `docker compose up -d` "
            f"({type(exc).__name__}).",
            pytrace=False,
        )
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture
async def db_session(db_engine: AsyncEngine) -> AsyncIterator[AsyncSession]:
    """Provide a clean database session: all tables are truncated before each test."""
    session_factory = async_sessionmaker(
        bind=db_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    # Last line of defence before a destructive statement: the bound engine must be local.
    assert_local_database(db_engine.url.render_as_string(hide_password=False))
    async with session_factory() as session:
        await session.execute(
            text(
                "TRUNCATE TABLE feedback, messages, conversations, chunks, users, "
                "hub_documents, documents, hubs RESTART IDENTITY CASCADE;"
            )
        )
        await session.commit()
        yield session
        await session.rollback()


@pytest.fixture(autouse=True)
def _strict_trace_allowlists() -> Iterator[None]:
    """Unknown span or attribute names raise in tests instead of being dropped (D-131)."""
    from kb.observability.tracing import set_strict

    set_strict(True)
    yield
    set_strict(False)
