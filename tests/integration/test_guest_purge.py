"""Guest bookkeeping and purge (audit H1, D-062).

The purge deletes only orgs the ``users`` table records as guests. Naming a hub "Guest" is no
longer enough, and a real user's org, the default org and the shared org are never touched.
"""

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
import redis.asyncio as aioredis
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from typer.testing import CliRunner

from kb.api.app import create_app
from kb.api.google_auth import GoogleIdentity
from kb.cli import app as cli_app
from kb.config import Settings, get_settings
from kb.db.models import ChunkModel, DocumentModel, HubModel, UserModel
from kb.db.repositories import (
    GUEST_HUB_NAME,
    HubRepository,
    UserRepository,
    backfill_guest_users,
    purge_guest_workspaces,
)
from kb.llm.fakes import FakeEmbedder, FakeLLM, FakeReranker

pytestmark = pytest.mark.integration

_SECRET = "a-very-strong-production-secret-32chars!"


async def _workspace(
    session: AsyncSession,
    *,
    hub_name: str = GUEST_HUB_NAME,
    guests: int = 0,
    real_users: int = 0,
    age_hours: int = 48,
    org_id: UUID | None = None,
) -> tuple[UUID, UUID]:
    """Create an org with a hub, one document and the given user rows, ``age_hours`` old."""
    org_id = org_id or uuid4()
    hub = await HubRepository(session).get_or_create(org_id, hub_name)
    doc = DocumentModel(
        org_id=org_id,
        source_uri=f"file:///{uuid4()}.txt",
        title="t",
        content_hash=uuid4().hex,
        version=1,
        status="active",
        scope="hub",
        acl_tags=[],
    )
    session.add(doc)
    await session.flush()
    then = datetime.now(UTC) - timedelta(hours=age_hours)
    await session.execute(update(HubModel).where(HubModel.id == hub.id).values(created_at=then))
    for kind, count in (("guest", guests), ("google", real_users)):
        for _ in range(count):
            session.add(
                UserModel(
                    user_id=f"{kind}:{uuid4()}",
                    org_id=org_id,
                    is_guest=kind == "guest",
                    created_at=then,
                )
            )
    await session.flush()
    return org_id, doc.id


def _cutoff() -> datetime:
    return datetime.now(UTC) - timedelta(hours=24)


async def _org_ids(session: AsyncSession) -> set[UUID]:
    return set((await session.execute(select(HubModel.org_id))).scalars().all())


async def test_expired_guest_org_is_purged_and_fresh_or_real_orgs_survive(
    db_session: AsyncSession,
) -> None:
    old_guest, old_doc = await _workspace(db_session, guests=1)
    fresh_guest, _ = await _workspace(db_session, guests=1, age_hours=1)
    google_org, _ = await _workspace(db_session, hub_name="Personal", real_users=1)
    await db_session.commit()

    assert await purge_guest_workspaces(db_session, _cutoff(), dry_run=True) == (1, 1, 1)
    assert await _org_ids(db_session) == {old_guest, fresh_guest, google_org}

    assert await purge_guest_workspaces(db_session, _cutoff()) == (1, 1, 1)
    await db_session.commit()

    assert await _org_ids(db_session) == {fresh_guest, google_org}
    remaining_docs = set((await db_session.execute(select(DocumentModel.id))).scalars().all())
    assert old_doc not in remaining_docs
    users = (await db_session.execute(select(UserModel.org_id))).scalars().all()
    assert old_guest not in users
    assert (
        await db_session.execute(select(func.count()).select_from(ChunkModel))
    ).scalar_one() == 0


async def test_a_hub_named_guest_without_a_guest_row_is_never_purged(
    db_session: AsyncSession,
) -> None:
    """The old name-based rule is gone: a "Guest" hub in a default or real org survives."""
    default_org = UUID("00000000-0000-0000-0000-000000000001")
    named_only, _ = await _workspace(db_session)  # no users rows at all
    in_default, _ = await _workspace(db_session, org_id=default_org)
    await db_session.commit()

    assert await purge_guest_workspaces(db_session, _cutoff()) == (0, 0, 0)
    assert await _org_ids(db_session) == {named_only, in_default}


async def test_an_org_with_a_guest_and_a_google_user_survives(db_session: AsyncSession) -> None:
    mixed, _ = await _workspace(db_session, guests=1, real_users=1)
    await db_session.commit()

    assert await purge_guest_workspaces(db_session, _cutoff()) == (0, 0, 0)
    assert await _org_ids(db_session) == {mixed}


async def test_protected_orgs_survive_even_when_every_user_is_a_guest(
    db_session: AsyncSession,
) -> None:
    shared, _ = await _workspace(db_session, guests=2)
    await db_session.commit()

    assert await purge_guest_workspaces(
        db_session, _cutoff(), protected_orgs=frozenset({shared})
    ) == (0, 0, 0)
    assert await _org_ids(db_session) == {shared}


async def test_recording_a_sign_in_twice_leaves_one_row_and_keeps_the_guest_flag(
    db_session: AsyncSession,
) -> None:
    org = uuid4()
    repo = UserRepository(db_session)

    await repo.record_sign_in("google:abc", org, is_guest=False)
    first = (await db_session.execute(select(UserModel))).scalar_one()
    stamp = first.last_sign_in_at
    await db_session.commit()
    await repo.record_sign_in("google:abc", org, is_guest=True)  # a repeat must not flip it
    await db_session.commit()
    db_session.expire_all()

    rows = (await db_session.execute(select(UserModel))).scalars().all()
    assert len(rows) == 1
    assert rows[0].is_guest is False
    assert rows[0].last_sign_in_at >= stamp


async def test_backfill_records_old_guest_orgs_once_and_skips_protected_and_known(
    db_session: AsyncSession,
) -> None:
    default_org = UUID("00000000-0000-0000-0000-000000000001")
    legacy, _ = await _workspace(db_session)
    known, _ = await _workspace(db_session, guests=1)
    protected, _ = await _workspace(db_session, org_id=default_org)
    personal, _ = await _workspace(db_session, hub_name="Personal")
    await db_session.commit()
    protect = frozenset({default_org})

    assert await backfill_guest_users(db_session, protected_orgs=protect, dry_run=True) == 1
    assert await backfill_guest_users(db_session, protected_orgs=protect) == 1
    await db_session.commit()
    assert await backfill_guest_users(db_session, protected_orgs=protect) == 0  # idempotent

    rows = (await db_session.execute(select(UserModel))).scalars().all()
    by_org = {r.org_id: r for r in rows}
    assert by_org[legacy].user_id == f"backfill:{legacy}" and by_org[legacy].is_guest
    assert protected not in by_org and personal not in by_org
    # The backfilled row keeps the workspace's age, so the purge can act on it at once.
    assert await purge_guest_workspaces(db_session, _cutoff(), protected_orgs=protect) == (2, 2, 2)
    await db_session.commit()
    assert await _org_ids(db_session) == {protected, personal}
    assert legacy not in await _org_ids(db_session) and known not in await _org_ids(db_session)


async def test_cli_purge_dry_run_deletes_nothing_and_confirmation_can_abort(
    db_session: AsyncSession,
) -> None:
    org, _ = await _workspace(db_session, guests=1)
    await db_session.commit()
    get_settings.cache_clear()
    runner = CliRunner()

    async def invoke(*args: str, input: str | None = None) -> Any:
        return await asyncio.to_thread(runner.invoke, cli_app, ["auth", *args], input=input)

    dry = await invoke("purge-guests", "--dry-run")
    assert dry.exit_code == 0 and "Would delete 1 guest org(s)" in dry.output

    declined = await invoke("purge-guests", input="n\n")
    assert declined.exit_code != 0
    assert await _org_ids(db_session) == {org}

    confirmed = await invoke("purge-guests", "--yes")
    assert confirmed.exit_code == 0 and "Deleted 1 guest org(s)" in confirmed.output
    db_session.expire_all()
    assert await _org_ids(db_session) == set()


# ---------------------------------------------------------------- sign-in routes and the boundary


class _FakeGoogle:
    def __init__(self, sub: str) -> None:
        self.sub = sub

    async def verify(self, token: str) -> GoogleIdentity:
        return GoogleIdentity(sub=self.sub, email="u@example.com")


def _settings(**kw: Any) -> Settings:
    base: dict[str, Any] = {
        "DATABASE_URL": "postgresql+psycopg://kb:kb@localhost:5433/kb",
        "REDIS_URL": "redis://localhost:6379/0",
        "JWT_SECRET": _SECRET,
        "EMBEDDING_DIM": 768,
        "GUEST_AUTH_ENABLED": True,
        "GOOGLE_CLIENT_ID": "client-id",
        "APP_ENV": "test",
    }
    base.update(kw)
    return Settings(**base)


async def test_sign_in_routes_record_users_and_auth_never_reads_them(
    db_session: AsyncSession,
) -> None:
    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    app = create_app(
        _settings(),
        session_factory=sf,
        redis_client=redis_client,
        embedder=FakeEmbedder(dimension=768),
        llm=FakeLLM(),
        reranker=FakeReranker(),
    )
    app.state.google_verifier = _FakeGoogle("sub-1")
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://t"
        ) as c:
            guest = (await c.post("/v1/auth/guest")).json()["access_token"]
            for _ in range(2):  # Google twice: still one row
                resp = await c.post("/v1/auth/google", json={"id_token": "x" * 20})
                assert resp.status_code == 200, resp.text
            google_token = resp.json()["access_token"]

            rows = (await db_session.execute(select(UserModel))).scalars().all()
            assert sorted((r.user_id.split(":")[0], r.is_guest) for r in rows) == [
                ("google", False),
                ("guest", True),
            ]

            # Boundary: wiping the table changes nothing about what the tokens can do.
            await db_session.execute(UserModel.__table__.delete())
            await db_session.commit()
            for tok in (guest, google_token):
                me = await c.get("/v1/me", headers={"Authorization": f"Bearer {tok}"})
                assert me.status_code == 200
    finally:
        await redis_client.aclose()


def test_retention_shorter_than_the_session_token_is_refused() -> None:
    with pytest.raises(ValueError, match="GUEST_RETENTION_HOURS"):
        _settings(GUEST_RETENTION_HOURS=1, AUTH_SESSION_TTL_SECONDS=7200)
    _settings(GUEST_RETENTION_HOURS=1, AUTH_SESSION_TTL_SECONDS=3600)  # equal is allowed
