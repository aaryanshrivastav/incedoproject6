"""Row level security on every public table (audit C1).

Supabase serves the public schema through its Data API. A table without RLS, or one that
still grants privileges to ``anon`` or ``authenticated``, is readable and writable by anyone
holding the public anon key, bypassing JWT, hub and ACL checks.
"""

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession

from kb.db.models import Base

CLIENT_ROLES = ("anon", "authenticated")


@pytest.fixture(scope="module", autouse=True)
def _database_at_head() -> None:
    """Make sure the (local test) database has every migration applied."""
    command.upgrade(Config("alembic.ini"), "head")


async def _role_exists(session: AsyncSession, role: str) -> bool:
    res = await session.execute(text("SELECT 1 FROM pg_roles WHERE rolname = :r"), {"r": role})
    return res.scalar_one_or_none() is not None


@pytest.mark.integration
@pytest.mark.asyncio
async def test_every_public_table_has_row_level_security(db_session: AsyncSession) -> None:
    """Any table in schema public, including a future one, must have RLS enabled."""
    res = await db_session.execute(
        text("SELECT tablename, rowsecurity FROM pg_tables WHERE schemaname = 'public'")
    )
    rows = dict(res.all())

    assert rows, "no public tables found"
    unprotected = sorted(name for name, enabled in rows.items() if not enabled)
    assert unprotected == [], f"tables without row level security: {unprotected}"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_every_model_table_exists_and_is_covered(db_session: AsyncSession) -> None:
    """The seven application tables are all present (and therefore covered by the check above)."""
    res = await db_session.execute(
        text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
    )
    present = {name for (name,) in res.all()}

    assert set(Base.metadata.tables) <= present
    assert len(Base.metadata.tables) == 7


@pytest.mark.integration
@pytest.mark.asyncio
async def test_client_roles_hold_no_privileges_on_public_tables(db_session: AsyncSession) -> None:
    """anon and authenticated have no grants on any public table."""
    res = await db_session.execute(
        text(
            "SELECT grantee, table_name, privilege_type FROM information_schema.role_table_grants "
            "WHERE table_schema = 'public' AND grantee IN ('anon', 'authenticated', 'PUBLIC')"
        )
    )
    grants = [tuple(row) for row in res.all()]

    assert grants == [], f"client roles still hold privileges: {grants}"


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("role", CLIENT_ROLES)
async def test_client_role_cannot_read_or_write_application_tables(
    db_session: AsyncSession, role: str
) -> None:
    """Acting as anon/authenticated, every application table is off limits."""
    if not await _role_exists(db_session, role):
        pytest.skip(f"role {role!r} does not exist on this database (plain Postgres)")

    for table in sorted(Base.metadata.tables):
        for statement in (
            f"SELECT count(*) FROM public.{table}",
            f"DELETE FROM public.{table}",
        ):
            await db_session.execute(text(f"SET LOCAL ROLE {role}"))
            with pytest.raises(DBAPIError, match="permission denied"):
                await db_session.execute(text(statement))
            await db_session.rollback()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_application_role_is_unaffected(db_session: AsyncSession) -> None:
    """The owner role the app connects as still reads and writes (RLS is not FORCEd)."""
    res = await db_session.execute(text("SELECT count(*) FROM hubs"))
    assert res.scalar_one() == 0  # the db_session fixture just truncated it

    await db_session.execute(
        text(
            "INSERT INTO hubs (id, org_id, name) "
            "VALUES (gen_random_uuid(), gen_random_uuid(), 'rls-check')"
        )
    )
    res = await db_session.execute(text("SELECT count(*) FROM hubs WHERE name = 'rls-check'"))
    assert res.scalar_one() == 1
