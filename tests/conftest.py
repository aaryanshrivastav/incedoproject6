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
    UnsafeTestDatabaseError,
    assert_local_database,
    resolve_test_database_url,
)

# Ensure WindowsSelectorEventLoopPolicy is set on Windows (psycopg async needs it)
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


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
