"""Abuse controls for open sign-up (D-154): sign-up cap, quotas, CLI exemption, prune, flush.

Each limit returns the standard envelope with a clear code, is counted in
``kb_quota_rejections_total{quota}``, and never touches access control.
"""

import asyncio
from typing import Any
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from typer.testing import CliRunner

from kb.api.auth import issue_hs256_token
from kb.cli import app as cli_app
from kb.config import get_settings
from kb.db.epoch import current_epoch
from kb.db.models import DocumentModel, UserModel
from kb.llm.fakes import FakeLLM
from tests.integration import test_resilience_api as base
from tests.integration.test_guest_purge import _org_ids, _workspace
from tests.integration.test_resilience_api import QUESTION, Stack, counter, make_settings

pytestmark = pytest.mark.integration

stack = base.stack
LLM = FakeLLM(mode="cite_first")


def headers_for(
    s: Stack,
    *,
    user: str = "reader-1",
    roles: tuple[str, ...] = ("reader",),
    exempt: bool = False,
) -> dict[str, str]:
    token = issue_hs256_token(
        settings=make_settings(),
        user_id=user,
        org_id=s.org,
        hubs=[s.hub],
        tags=[],
        roles=list(roles),
        quota_exempt=exempt,
    )
    return {"Authorization": f"Bearer {token}"}


async def ask(
    s: Stack, client: httpx.AsyncClient, headers: dict[str, str], **extra: Any
) -> httpx.Response:
    return await client.post(f"/v1/hubs/{s.hub}/query", json={**QUESTION, **extra}, headers=headers)


def quota_rejections(quota: str) -> float:
    return counter("kb_quota_rejections_total", quota=quota)


def assert_quota_error(resp: httpx.Response, status: int, quota: str) -> None:
    assert resp.status_code == status, resp.text
    error = resp.json()["error"]
    assert error["code"] == ("quota_exceeded" if status == 429 else "payload_too_large")
    assert error["request_id"] and error["message"]
    assert error["details"] == [{"field": "quota", "issue": quota}]
    assert "Traceback" not in resp.text and "SELECT" not in resp.text


# -- per-user daily query budget -----------------------------------------------------------


async def test_the_daily_query_budget_returns_429_and_retry_after(stack: Stack) -> None:
    app = stack.build(make_settings(QUOTA_MAX_QUERIES_PER_USER_PER_DAY=2), llm=LLM)
    async with stack.client(app) as client:
        first = await ask(stack, client, stack.headers)
        second = await ask(stack, client, stack.headers)
        third = await ask(stack, client, stack.headers)
        other_user = await ask(stack, client, headers_for(stack, user="someone-else"))

    assert first.status_code == second.status_code == 200
    assert_quota_error(third, 429, "queries_daily")
    assert int(third.headers["Retry-After"]) >= 1
    assert other_user.status_code == 200  # the budget is per user
    assert quota_rejections("queries_daily") == 1.0


async def test_a_refused_query_runs_no_model_and_stores_nothing(stack: Stack) -> None:
    llm = base.FaultyLLM(LLM, base.FaultPlan())
    app = stack.build(make_settings(QUOTA_MAX_QUERIES_PER_USER_PER_DAY=1), llm=llm)
    async with stack.client(app) as client:
        await ask(stack, client, stack.headers)
        calls, stored = llm.calls, await stack.message_count()
        refused = await ask(stack, client, stack.headers)

    assert refused.status_code == 429
    assert llm.calls == calls and await stack.message_count() == stored


async def test_a_limit_of_zero_turns_the_quota_off(stack: Stack) -> None:
    app = stack.build(make_settings(QUOTA_MAX_QUERIES_PER_USER_PER_DAY=0), llm=LLM)
    async with stack.client(app) as client:
        codes = [(await ask(stack, client, stack.headers)).status_code for _ in range(3)]
    assert codes == [200, 200, 200]


# -- per-org conversations and messages -------------------------------------------------------


async def test_the_org_conversation_limit_blocks_new_conversations_only(stack: Stack) -> None:
    app = stack.build(make_settings(QUOTA_MAX_CONVERSATIONS_PER_ORG=2), llm=LLM)
    async with stack.client(app) as client:
        one = await ask(stack, client, stack.headers)
        await ask(stack, client, stack.headers)
        third = await ask(stack, client, stack.headers)
        follow_up = await ask(
            stack, client, stack.headers, conversation_id=one.json()["conversation_id"]
        )

    assert_quota_error(third, 429, "conversations")
    assert follow_up.status_code == 200  # an existing conversation may continue
    assert quota_rejections("conversations") == 1.0


async def test_the_org_message_limit_blocks_further_queries(stack: Stack) -> None:
    app = stack.build(make_settings(QUOTA_MAX_MESSAGES_PER_ORG=4), llm=LLM)
    async with stack.client(app) as client:
        first = await ask(stack, client, stack.headers)
        conv = first.json()["conversation_id"]
        second = await ask(stack, client, stack.headers, conversation_id=conv)  # 4 messages now
        third = await ask(stack, client, stack.headers, conversation_id=conv)

    assert first.status_code == second.status_code == 200
    assert_quota_error(third, 429, "messages")


# -- per-org documents and bytes ---------------------------------------------------------------

HTML = b"<html><body><h1>Policy</h1><p>Contractors receive five days of leave.</p></body></html>"


async def upload(
    s: Stack, client: httpx.AsyncClient, name: str, body: bytes = HTML
) -> httpx.Response:
    return await client.post(
        f"/v1/hubs/{s.hub}/documents",
        files={"file": (name, body, "text/html")},
        headers=headers_for(s, user="editor-1", roles=("editor",)),
    )


async def test_the_org_document_limit_returns_429(stack: Stack) -> None:
    # The fixture already holds one active document, so a limit of 2 leaves room for one more.
    app = stack.build(make_settings(QUOTA_MAX_DOCUMENTS_PER_ORG=2), llm=LLM)
    async with stack.client(app) as client:
        first = await upload(stack, client, "a.html")
        second = await upload(stack, client, "b.html")
        replace = await upload(stack, client, "a.html", HTML.replace(b"five", b"six"))

    assert first.status_code == 201, first.text
    assert_quota_error(second, 429, "documents")
    assert replace.status_code == 201  # a new version of an existing source adds no document
    assert quota_rejections("documents") == 1.0


async def test_the_org_upload_byte_limit_returns_413_and_sizes_are_recorded(stack: Stack) -> None:
    async with stack.sf() as s:  # the fixture's own handbook counts toward the org total
        existing = int(
            (await s.execute(select(func.sum(DocumentModel.size_bytes)))).scalar_one() or 0
        )
    assert existing > 0, "the pipeline records the uploaded file size"
    limit = existing + 2 * len(HTML) + 10
    app = stack.build(make_settings(QUOTA_MAX_UPLOAD_BYTES_PER_ORG=limit), llm=LLM)
    async with stack.client(app) as client:
        first = await upload(stack, client, "a.html")
        second = await upload(stack, client, "b.html")
        third = await upload(stack, client, "c.html")

    assert first.status_code == second.status_code == 201
    assert_quota_error(third, 413, "upload_bytes")
    async with stack.sf() as s:
        sizes = (
            (
                await s.execute(
                    select(DocumentModel.size_bytes).where(DocumentModel.status == "active")
                )
            )
            .scalars()
            .all()
        )
    assert sorted(sizes) == sorted([existing, len(HTML), len(HTML)])


# -- exemption ------------------------------------------------------------------------------------


async def test_a_cli_admin_token_is_exempt_from_quotas(stack: Stack) -> None:
    app = stack.build(make_settings(QUOTA_MAX_QUERIES_PER_USER_PER_DAY=1), llm=LLM)
    admin = headers_for(stack, user="ops", roles=("admin",), exempt=True)
    async with stack.client(app) as client:
        codes = [(await ask(stack, client, admin)).status_code for _ in range(3)]
    assert codes == [200, 200, 200]
    assert quota_rejections("queries_daily") == 0.0


async def test_an_admin_token_without_the_cli_claim_is_not_exempt(stack: Stack) -> None:
    app = stack.build(make_settings(QUOTA_MAX_QUERIES_PER_USER_PER_DAY=1), llm=LLM)
    admin = headers_for(stack, user="ops-2", roles=("admin",), exempt=False)
    async with stack.client(app) as client:
        await ask(stack, client, admin)
        assert (await ask(stack, client, admin)).status_code == 429


async def test_the_exempt_claim_means_nothing_without_the_admin_role(stack: Stack) -> None:
    app = stack.build(make_settings(QUOTA_MAX_QUERIES_PER_USER_PER_DAY=1), llm=LLM)
    sneaky = headers_for(stack, user="mallory", roles=("reader",), exempt=True)
    async with stack.client(app) as client:
        await ask(stack, client, sneaky)
        assert (await ask(stack, client, sneaky)).status_code == 429


def test_the_cli_marks_only_admin_tokens_exempt() -> None:
    runner = CliRunner()
    settings = get_settings()

    def claims(*roles: str) -> dict[str, Any]:
        import jwt

        args = ["auth", "issue-token", "--user", "ops"]
        for role in roles:
            args += ["--role", role]
        out = runner.invoke(cli_app, args)
        assert out.exit_code == 0, out.output
        return dict(
            jwt.decode(
                out.output.strip(),
                settings.JWT_SECRET,
                algorithms=["HS256"],
                audience=settings.JWT_AUDIENCE,
                issuer=settings.JWT_ISSUER,
            )
        )

    assert claims("admin").get("quota_exempt") is True
    assert "quota_exempt" not in claims("editor")


# -- guest sign-up cap and token lifetime ----------------------------------------------------------


async def user_rows(s: Stack) -> int:
    s.session.expire_all()
    return int((await s.session.execute(select(func.count()).select_from(UserModel))).scalar_one())


async def test_the_global_guest_signup_cap_holds_and_a_refusal_creates_nothing(
    stack: Stack,
) -> None:
    settings = make_settings(
        GUEST_SIGNUPS_PER_HOUR=2, RATE_LIMIT_GUEST_SIGNIN=100, RATE_LIMIT_IP=100
    )
    app = stack.build(settings)
    async with stack.client(app) as client:
        ok = [(await client.post("/v1/auth/guest")).status_code for _ in range(2)]
        before = await user_rows(stack)
        third = await client.post("/v1/auth/guest")
        after = await user_rows(stack)

    assert ok == [200, 200]
    assert_quota_error(third, 429, "guest_signups")
    assert int(third.headers["Retry-After"]) >= 1
    assert before == after  # the refused sign-up created no org, hub or users row
    assert quota_rejections("guest_signups") == 1.0


async def test_the_guest_cap_is_shared_by_every_caller(stack: Stack) -> None:
    settings = make_settings(
        GUEST_SIGNUPS_PER_HOUR=1, RATE_LIMIT_GUEST_SIGNIN=100, RATE_LIMIT_IP=100
    )
    app = stack.build(settings)
    async with stack.client(app) as client:
        first = await client.post("/v1/auth/guest")
        second = await client.post("/v1/auth/guest", headers={"X-Forwarded-For": "203.0.113.9"})
    assert (first.status_code, second.status_code) == (200, 429)


async def test_a_guest_token_is_shorter_lived_than_a_signed_in_session(stack: Stack) -> None:
    import jwt

    settings = make_settings(
        GUEST_SESSION_TTL_SECONDS=600, AUTH_SESSION_TTL_SECONDS=3600, RATE_LIMIT_GUEST_SIGNIN=100
    )
    app = stack.build(settings)
    async with stack.client(app) as client:
        resp = await client.post("/v1/auth/guest")

    body = resp.json()
    claims = jwt.decode(body["access_token"], options={"verify_signature": False})
    assert body["expires_in"] == 600
    assert claims["exp"] - claims["iat"] == 600


async def test_signups_are_unlimited_when_the_cap_is_zero(stack: Stack) -> None:
    app = stack.build(make_settings(GUEST_SIGNUPS_PER_HOUR=0, RATE_LIMIT_GUEST_SIGNIN=100))
    async with stack.client(app) as client:
        codes = [(await client.post("/v1/auth/guest")).status_code for _ in range(3)]
    assert codes == [200, 200, 200]


# -- guest prune --


async def cli(*args: str) -> Any:
    get_settings.cache_clear()
    return await asyncio.to_thread(CliRunner().invoke, cli_app, list(args))


async def test_guest_prune_is_a_dry_run_unless_applied(db_session: AsyncSession) -> None:
    old, _ = await _workspace(db_session, guests=1, age_hours=24 * 10)
    await db_session.commit()

    out = await cli("guest", "prune", "--older-than", "7d")

    assert out.exit_code == 0, out.output
    assert "Dry run" in out.output and "1 guest org(s)" in out.output
    assert str(old) not in out.output  # counts only, never ids
    db_session.expire_all()
    assert await _org_ids(db_session) == {old}


async def test_guest_prune_apply_deletes_only_expired_personal_orgs_and_bumps_epochs(
    db_session: AsyncSession,
) -> None:
    expired, _ = await _workspace(db_session, guests=1, age_hours=24 * 10)
    recent, _ = await _workspace(db_session, guests=1, age_hours=24 * 2)
    google, _ = await _workspace(db_session, hub_name="Personal", real_users=1, age_hours=24 * 30)
    await db_session.commit()
    before = await current_epoch(db_session, expired)

    out = await cli("guest", "prune", "--older-than", "7d", "--apply")

    assert out.exit_code == 0 and "Deleted 1 guest org(s)" in out.output, out.output
    db_session.expire_all()
    assert await _org_ids(db_session) == {recent, google}
    assert await current_epoch(db_session, expired) > before


async def test_guest_prune_rejects_a_bad_age(db_session: AsyncSession) -> None:
    out = await cli("guest", "prune", "--older-than", "soon")
    assert out.exit_code != 0


# -- kb cache flush --


async def test_cache_flush_for_one_org_leaves_other_orgs_and_embeddings(stack: Stack) -> None:
    mine, other = uuid4(), uuid4()
    for key in (f"ans:{mine}:a", f"ans:{mine}:b", f"ans:{other}:a", "emb:m:x"):
        await stack.redis.set(key, "v")
    get_settings.cache_clear()

    out = await cli("cache", "flush", "--org", str(mine))

    assert out.exit_code == 0, out.output
    keys = {k async for k in stack.redis.scan_iter("*")}
    assert keys == {f"ans:{other}:a", "emb:m:x"}


async def test_cache_flush_without_an_org_clears_everything(stack: Stack) -> None:
    for key in (f"ans:{uuid4()}:a", "emb:m:x"):
        await stack.redis.set(key, "v")

    out = await cli("cache", "flush")

    assert (
        out.exit_code == 0
        and "Deleted 1 cached answer(s) for all orgs and 1 embedding(s)" in out.output
    )
    assert {k async for k in stack.redis.scan_iter("*")} == set()
