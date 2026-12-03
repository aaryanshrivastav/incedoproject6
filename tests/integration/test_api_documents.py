"""Integration tests for Phase 4.2 hub creation, document upload, listing, and PATCH."""

import asyncio
import glob
import tempfile
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
import redis.asyncio as aioredis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.api.app import create_app
from kb.api.auth import issue_hs256_token
from kb.config import Settings
from kb.db.models import ChunkModel, DocumentModel
from kb.domain.retrieval import AccessContext, RetrievalConfig
from kb.llm.fakes import FakeEmbedder
from kb.retrieval.hybrid import HybridRetriever
from tests.integration.helpers import create_test_hub

_TEST_SECRET = "test-secret-key-minimum-32-chars-long"


def _make_settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "DATABASE_URL": "postgresql+psycopg://kb:kb@localhost:5433/kb",
        "REDIS_URL": "redis://localhost:6379/0",
        "JWT_SECRET": _TEST_SECRET,
        "EMBEDDING_DIM": 768,
        "APP_ENV": "test",
        "JWT_ISSUER": "kb-api",
        "JWT_AUDIENCE": "kb-client",
        "MAX_REQUEST_BYTES": 1_000_000,
        "MAX_UPLOAD_BYTES": 26_214_400,
        "INGEST_TIMEOUT_SECONDS": 30,
        "ALLOWED_UPLOAD_EXTENSIONS": "pdf,docx,html,htm,csv,xlsx",
    }
    base.update(overrides)
    return Settings(**base)


def _html_bytes(body: str) -> bytes:
    return f"<html><body><h1>Title</h1><p>{body}</p></body></html>".encode()


class _CountingEmbedder(FakeEmbedder):
    def __init__(self, delay_seconds: float = 0.0) -> None:
        super().__init__(dimension=768)
        self.call_count = 0
        self.delay_seconds = delay_seconds

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.call_count += 1
        if self.delay_seconds > 0:
            await asyncio.sleep(self.delay_seconds)
        return await super().embed(texts)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_role_matrix_hub_creation_and_409_duplicate(db_session: AsyncSession) -> None:
    """Role matrix for hub creation & upload, plus duplicate hub 409 and validation."""
    org_id = uuid4()
    hub = await create_test_hub(db_session, org_id, "eng-hub")
    await db_session.commit()

    settings = _make_settings()
    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    app = create_app(
        settings, session_factory=sf, redis_client=redis_client, embedder=FakeEmbedder()
    )

    tok_reader = issue_hs256_token(
        settings=settings, user_id="r1", org_id=org_id, hubs=[hub.id], roles=["reader"]
    )
    tok_editor = issue_hs256_token(
        settings=settings,
        user_id="e1",
        org_id=org_id,
        hubs=[hub.id],
        tags=["eng"],
        roles=["editor"],
    )
    tok_admin = issue_hs256_token(
        settings=settings, user_id="a1", org_id=org_id, hubs=[], tags=["eng"], roles=["admin"]
    )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            # Reader cannot create hub or upload
            r_hub_reader = await client.post(
                "/v1/hubs",
                json={"name": "new-hub"},
                headers={"Authorization": f"Bearer {tok_reader}"},
            )
            assert r_hub_reader.status_code == 403
            assert r_hub_reader.json()["error"]["code"] == "forbidden"

            r_up_reader = await client.post(
                f"/v1/hubs/{hub.id}/documents",
                files={"file": ("doc.html", _html_bytes("reader test"), "text/html")},
                headers={"Authorization": f"Bearer {tok_reader}"},
            )
            assert r_up_reader.status_code == 403

            # Editor cannot create hub or upload scope=global
            r_hub_editor = await client.post(
                "/v1/hubs",
                json={"name": "new-hub"},
                headers={"Authorization": f"Bearer {tok_editor}"},
            )
            assert r_hub_editor.status_code == 403

            r_up_global_ed = await client.post(
                f"/v1/hubs/{hub.id}/documents",
                files={"file": ("doc.html", _html_bytes("global try"), "text/html")},
                data={"scope": "global"},
                headers={"Authorization": f"Bearer {tok_editor}"},
            )
            assert r_up_global_ed.status_code == 403

            # Editor can upload hub-scoped doc with subset tags
            r_up_ed = await client.post(
                f"/v1/hubs/{hub.id}/documents",
                files={"file": ("doc.html", _html_bytes("editor ok"), "text/html")},
                data={"scope": "hub", "acl_tags": "eng"},
                headers={"Authorization": f"Bearer {tok_editor}"},
            )
            assert r_up_ed.status_code == 201

            # Admin can create hub, duplicate returns 409, invalid name returns 422
            r_hub_ok = await client.post(
                "/v1/hubs",
                json={"name": "  finance-hub  "},
                headers={"Authorization": f"Bearer {tok_admin}"},
            )
            assert r_hub_ok.status_code == 201
            assert r_hub_ok.json()["name"] == "finance-hub"
            assert "id" in r_hub_ok.json()

            r_hub_dup = await client.post(
                "/v1/hubs",
                json={"name": "finance-hub"},
                headers={"Authorization": f"Bearer {tok_admin}"},
            )
            assert r_hub_dup.status_code == 409
            assert r_hub_dup.json()["error"]["code"] == "conflict"

            r_hub_bad = await client.post(
                "/v1/hubs",
                json={"name": "   "},
                headers={"Authorization": f"Bearer {tok_admin}"},
            )
            assert r_hub_bad.status_code == 422

            # Admin can upload scope=global and arbitrary acl_tags
            r_up_admin = await client.post(
                f"/v1/hubs/{hub.id}/documents",
                files={"file": ("global.html", _html_bytes("global policy"), "text/html")},
                data={"scope": "global", "acl_tags": "finance"},
                headers={"Authorization": f"Bearer {tok_admin}"},
            )
            assert r_up_admin.status_code == 201
    finally:
        await redis_client.aclose()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_cross_hub_cross_org_404_masking_for_documents(db_session: AsyncSession) -> None:
    """List, upload, and PATCH return identical 404 for nonexistent, cross-hub, cross-org."""
    org_a, org_b = uuid4(), uuid4()
    hub_a1 = await create_test_hub(db_session, org_a, "hub-a1")
    hub_a2 = await create_test_hub(db_session, org_a, "hub-a2")
    await create_test_hub(db_session, org_b, "hub-b1")
    await db_session.commit()

    settings = _make_settings()
    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    app = create_app(
        settings, session_factory=sf, redis_client=redis_client, embedder=FakeEmbedder()
    )

    tok_a1 = issue_hs256_token(
        settings=settings, user_id="ea1", org_id=org_a, hubs=[hub_a1.id], roles=["editor"]
    )
    tok_b = issue_hs256_token(
        settings=settings, user_id="eb", org_id=org_b, hubs=[], roles=["admin"]
    )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            # Upload a doc into hub_a1
            r_up = await client.post(
                f"/v1/hubs/{hub_a1.id}/documents",
                files={"file": ("secret.html", _html_bytes("org a doc"), "text/html")},
                headers={"Authorization": f"Bearer {tok_a1}"},
            )
            assert r_up.status_code == 201
            doc_id = r_up.json()["document_id"]

            # Cross-hub, cross-org, and random UUID on list -> identical 404
            hdr = {"X-Request-ID": "req-404-test-1"}
            r_l1 = await client.get(
                f"/v1/hubs/{hub_a2.id}/documents",
                headers={**hdr, "Authorization": f"Bearer {tok_a1}"},
            )
            r_l2 = await client.get(
                f"/v1/hubs/{hub_a1.id}/documents",
                headers={**hdr, "Authorization": f"Bearer {tok_b}"},
            )
            r_l3 = await client.get(
                f"/v1/hubs/{uuid4()}/documents",
                headers={**hdr, "Authorization": f"Bearer {tok_a1}"},
            )
            assert r_l1.status_code == r_l2.status_code == r_l3.status_code == 404
            assert r_l1.content == r_l2.content == r_l3.content

            # Cross-org & nonexistent PATCH -> identical 404
            r_p1 = await client.patch(
                f"/v1/documents/{doc_id}",
                json={"acl_tags": []},
                headers={**hdr, "Authorization": f"Bearer {tok_b}"},
            )
            r_p2 = await client.patch(
                f"/v1/documents/{uuid4()}",
                json={"acl_tags": []},
                headers={**hdr, "Authorization": f"Bearer {tok_a1}"},
            )
            assert r_p1.status_code == r_p2.status_code == 404
            assert r_p1.content == r_p2.content
    finally:
        await redis_client.aclose()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_upload_streaming_413_sanitization_parse_errors_versioning_and_timeout(
    db_session: AsyncSession,
) -> None:
    """Test 413 without full buffering, temp cleanup, sanitization, 415/422, I5 versioning, 504."""
    org_id = uuid4()
    hub = await create_test_hub(db_session, org_id, "up-hub")
    await db_session.commit()
    hub_id = hub.id

    # Use small MAX_UPLOAD_BYTES=1024 to test streaming 413 without buffering
    settings = _make_settings(MAX_UPLOAD_BYTES=1024, INGEST_TIMEOUT_SECONDS=60)
    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    embedder = _CountingEmbedder()
    app = create_app(settings, session_factory=sf, redis_client=redis_client, embedder=embedder)

    tok_ed = issue_hs256_token(
        settings=settings, user_id="e1", org_id=org_id, hubs=[hub.id], tags=["hr"], roles=["editor"]
    )
    tok_ad = issue_hs256_token(
        settings=settings, user_id="a1", org_id=org_id, hubs=[], roles=["admin"]
    )

    def _temp_dirs_count() -> int:
        return len(glob.glob(str(Path(tempfile.gettempdir()) / "kb_upload_*")))

    before_temps = _temp_dirs_count()

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            # 1. Oversized streaming upload -> 413 without consuming whole stream
            bytes_yielded = 0
            boundary = b"----kbboundary"

            async def _big_multipart_stream() -> AsyncIterator[bytes]:
                nonlocal bytes_yielded
                head = (
                    b"--" + boundary + b"\r\n"
                    b'Content-Disposition: form-data; name="file"; filename="big.html"\r\n'
                    b"Content-Type: text/html\r\n\r\n"
                )
                bytes_yielded += len(head)
                yield head
                for _ in range(100):  # would be 100 * 65KB = 6.5MB if fully buffered
                    chunk = b"a" * 65_536
                    bytes_yielded += len(chunk)
                    yield chunk
                yield b"\r\n--" + boundary + b"--\r\n"

            r_big = await client.post(
                f"/v1/hubs/{hub.id}/documents",
                content=_big_multipart_stream(),
                headers={
                    "Authorization": f"Bearer {tok_ed}",
                    "Content-Type": f"multipart/form-data; boundary={boundary.decode()}",
                },
            )
            assert r_big.status_code == 413
            assert r_big.json()["error"]["code"] == "payload_too_large"
            # Stream aborted early (well below 6.5MB)
            assert bytes_yielded < 300_000

            # 2. Filename traversal & null bytes
            r_trav = await client.post(
                f"/v1/hubs/{hub.id}/documents",
                files={"file": ("../../etc/passwd.html", _html_bytes("trav"), "text/html")},
                headers={"Authorization": f"Bearer {tok_ed}"},
            )
            assert r_trav.status_code == 201
            doc_trav = (
                await db_session.execute(
                    select(DocumentModel).where(
                        DocumentModel.id == UUID(r_trav.json()["document_id"])
                    )
                )
            ).scalar_one()
            assert doc_trav.source_uri == f"upload://{hub.id}/passwd.html"
            assert ".." not in doc_trav.source_uri

            r_abs = await client.post(
                f"/v1/hubs/{hub.id}/documents",
                files={"file": ("/var/data/abs.html", _html_bytes("abs"), "text/html")},
                headers={"Authorization": f"Bearer {tok_ed}"},
            )
            assert r_abs.status_code == 201
            doc_abs = (
                await db_session.execute(
                    select(DocumentModel).where(
                        DocumentModel.id == UUID(r_abs.json()["document_id"])
                    )
                )
            ).scalar_one()
            assert doc_abs.source_uri == f"upload://{hub.id}/abs.html"

            r_null = await client.post(
                f"/v1/hubs/{hub.id}/documents",
                files={"file": ("bad\x00name.html", _html_bytes("null"), "text/html")},
                headers={"Authorization": f"Bearer {tok_ed}"},
            )
            if r_null.status_code == 201:
                doc_null = (
                    await db_session.execute(
                        select(DocumentModel).where(
                            DocumentModel.id == UUID(r_null.json()["document_id"])
                        )
                    )
                ).scalar_one()
                assert "\x00" not in doc_null.source_uri
            else:
                assert r_null.status_code == 422

            # 3. Wrong extension -> 415
            r_ext = await client.post(
                f"/v1/hubs/{hub.id}/documents",
                files={"file": ("script.exe", b"MZ", "application/octet-stream")},
                headers={"Authorization": f"Bearer {tok_ed}"},
            )
            assert r_ext.status_code == 415
            assert r_ext.json()["error"]["code"] == "unsupported_media_type"

            # 4. Corrupt PDF -> 422 and failed doc persisted; empty file -> 422
            r_corrupt = await client.post(
                f"/v1/hubs/{hub.id}/documents",
                files={"file": ("bad.pdf", b"%PDF-1.4\nGARBAGE", "application/pdf")},
                headers={"Authorization": f"Bearer {tok_ed}"},
            )
            assert r_corrupt.status_code == 422
            assert r_corrupt.json()["error"]["code"] == "unprocessable_document"

            r_empty = await client.post(
                f"/v1/hubs/{hub.id}/documents",
                files={"file": ("empty.html", b"", "text/html")},
                headers={"Authorization": f"Bearer {tok_ed}"},
            )
            assert r_empty.status_code == 422

            # 5. acl_tags subset rule: editor lacks 'finance' -> 403; admin succeeds
            r_tag_403 = await client.post(
                f"/v1/hubs/{hub.id}/documents",
                files={"file": ("fin.html", _html_bytes("fin"), "text/html")},
                data={"acl_tags": "finance"},
                headers={"Authorization": f"Bearer {tok_ed}"},
            )
            assert r_tag_403.status_code == 403

            # 6. Idempotency & versioning (I5): v1 -> skipped -> v2
            v1_bytes = _html_bytes("version one content")
            r_v1 = await client.post(
                f"/v1/hubs/{hub.id}/documents",
                files={"file": ("policy.html", v1_bytes, "text/html")},
                headers={"Authorization": f"Bearer {tok_ed}"},
            )
            assert r_v1.status_code == 201
            assert r_v1.json()["version"] == 1
            v1_id = UUID(r_v1.json()["document_id"])

            r_skip = await client.post(
                f"/v1/hubs/{hub.id}/documents",
                files={"file": ("policy.html", v1_bytes, "text/html")},
                headers={"Authorization": f"Bearer {tok_ed}"},
            )
            assert r_skip.status_code == 200
            assert r_skip.json()["status"] == "skipped"
            assert r_skip.json()["chunks_created"] == 0

            r_v2 = await client.post(
                f"/v1/hubs/{hub.id}/documents",
                files={"file": ("policy.html", _html_bytes("version two content"), "text/html")},
                headers={"Authorization": f"Bearer {tok_ed}"},
            )
            assert r_v2.status_code == 201
            assert r_v2.json()["version"] == 2
            assert r_v2.json()["status"] == "updated"

            # Verify old v1 chunks inactive
            db_session.expire_all()
            v1_active_chunks = (
                (
                    await db_session.execute(
                        select(ChunkModel).where(
                            ChunkModel.document_id == v1_id, ChunkModel.is_active.is_(True)
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert len(v1_active_chunks) == 0

            # 7. Timeout path -> 504 and leaves v2 active
            app.state.settings = _make_settings(MAX_UPLOAD_BYTES=1024, INGEST_TIMEOUT_SECONDS=1)
            embedder.delay_seconds = 2.5
            r_timeout = await client.post(
                f"/v1/hubs/{hub_id}/documents",
                files={"file": ("policy.html", _html_bytes("version three timeout"), "text/html")},
                headers={"Authorization": f"Bearer {tok_ad}"},
            )
            assert r_timeout.status_code == 504
            assert r_timeout.json()["error"]["code"] == "timeout"
            embedder.delay_seconds = 0.0
            app.state.settings = settings

            active_policy = (
                await db_session.execute(
                    select(DocumentModel).where(
                        DocumentModel.org_id == org_id,
                        DocumentModel.source_uri == f"upload://{hub_id}/policy.html",
                        DocumentModel.status == "active",
                    )
                )
            ).scalar_one()
            assert active_policy.version == 2

        assert _temp_dirs_count() == before_temps
    finally:
        await redis_client.aclose()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_patch_metadata_visibility_listing_pagination_and_consistency(
    db_session: AsyncSession,
) -> None:
    """PATCH updates without re-embed; listing matches HybridRetriever across access contexts."""
    org_id = uuid4()
    hub1 = await create_test_hub(db_session, org_id, "hub-one")
    hub2 = await create_test_hub(db_session, org_id, "hub-two")
    await db_session.commit()

    settings = _make_settings()
    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    embedder = _CountingEmbedder()
    app = create_app(settings, session_factory=sf, redis_client=redis_client, embedder=embedder)

    tok_admin = issue_hs256_token(
        settings=settings, user_id="a1", org_id=org_id, hubs=[], tags=["eng"], roles=["admin"]
    )
    tok_ed = issue_hs256_token(
        settings=settings,
        user_id="e1",
        org_id=org_id,
        hubs=[hub1.id],
        tags=["eng"],
        roles=["editor"],
    )
    tok_reader = issue_hs256_token(
        settings=settings,
        user_id="r1",
        org_id=org_id,
        hubs=[hub1.id],
        tags=["eng"],
        roles=["reader"],
    )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            # Seed mixed corpus: 2 untagged in hub1, 1 eng-tagged in hub1, 1 global, 1 in hub2
            docs_spec = [
                (hub1.id, "alpha.html", "alpha cobalt content", "hub", []),
                (hub1.id, "beta.html", "beta cobalt content", "hub", []),
                (hub1.id, "gamma_eng.html", "gamma cobalt content", "hub", ["eng"]),
                (hub2.id, "delta_global.html", "delta cobalt content", "global", []),
                (hub2.id, "epsilon_hub2.html", "epsilon cobalt content", "hub", []),
            ]
            gamma_id = ""
            for hid, fname, body, sc, tags in docs_spec:
                r = await client.post(
                    f"/v1/hubs/{hid}/documents",
                    files={"file": (fname, _html_bytes(body), "text/html")},
                    data={"scope": sc, "acl_tags": tags},
                    headers={"Authorization": f"Bearer {tok_admin}"},
                )
                assert r.status_code == 201
                if fname == "gamma_eng.html":
                    gamma_id = r.json()["document_id"]

            # 1. Listing pagination & reader hides acl_tags while editor sees them
            r_page1 = await client.get(
                f"/v1/hubs/{hub1.id}/documents?limit=2",
                headers={"Authorization": f"Bearer {tok_reader}"},
            )
            assert r_page1.status_code == 200
            p1 = r_page1.json()
            assert len(p1["items"]) == 2
            assert p1["next_cursor"] is not None
            for item in p1["items"]:
                assert "acl_tags" not in item
                assert "file://" not in item["source_name"]

            r_page2 = await client.get(
                f"/v1/hubs/{hub1.id}/documents?limit=2&cursor={p1['next_cursor']}",
                headers={"Authorization": f"Bearer {tok_ed}"},
            )
            assert r_page2.status_code == 200
            p2 = r_page2.json()
            assert len(p2["items"]) == 2
            assert p2.get("next_cursor") is None
            all_listed_ids = {i["id"] for i in p1["items"] + p2["items"]}
            assert len(all_listed_ids) == 4  # alpha, beta, gamma_eng, delta_global

            # 2. Consistency test: listed doc IDs == HybridRetriever doc IDs
            retriever = HybridRetriever(
                sf, embedder, config=RetrievalConfig(vector_k=50, fts_k=50, fused_k=50)
            )
            for user_tags in (frozenset(["eng"]), frozenset()):
                tok = issue_hs256_token(
                    settings=settings,
                    user_id="ucheck",
                    org_id=org_id,
                    hubs=[hub1.id],
                    tags=list(user_tags),
                    roles=["reader"],
                )
                listed = (
                    await client.get(
                        f"/v1/hubs/{hub1.id}/documents?limit=50",
                        headers={"Authorization": f"Bearer {tok}"},
                    )
                ).json()["items"]
                listed_doc_ids = {UUID(i["id"]) for i in listed}
                ret_chunks = await retriever.retrieve(
                    "cobalt",
                    AccessContext(org_id=org_id, hub_id=hub1.id, user_tags=user_tags),
                )
                retrieved_doc_ids = {c.document_id for c in ret_chunks}
                assert listed_doc_ids == retrieved_doc_ids

            # 3. PATCH: editor cannot set scope=global (403); admin changes gamma_eng to ['finance']
            r_patch_global = await client.patch(
                f"/v1/documents/{gamma_id}",
                json={"scope": "global"},
                headers={"Authorization": f"Bearer {tok_ed}"},
            )
            assert r_patch_global.status_code == 403

            embed_calls_before = embedder.call_count
            r_patch_ok = await client.patch(
                f"/v1/documents/{gamma_id}",
                json={"acl_tags": ["finance"]},
                headers={"Authorization": f"Bearer {tok_admin}"},
            )
            assert r_patch_ok.status_code == 200
            assert r_patch_ok.json()["acl_tags"] == ["finance"]
            assert r_patch_ok.json()["version"] == 1
            assert embedder.call_count == embed_calls_before  # zero re-embedding!

            # Reader with ['eng'] no longer sees gamma_eng in listing OR in HybridRetriever
            after_listed = (
                await client.get(
                    f"/v1/hubs/{hub1.id}/documents?limit=50",
                    headers={"Authorization": f"Bearer {tok_reader}"},
                )
            ).json()["items"]
            assert gamma_id not in {i["id"] for i in after_listed}

            after_ret = await retriever.retrieve(
                "gamma cobalt",
                AccessContext(org_id=org_id, hub_id=hub1.id, user_tags=frozenset(["eng"])),
            )
            assert UUID(gamma_id) not in {c.document_id for c in after_ret}
    finally:
        await redis_client.aclose()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_patch_metadata_uses_the_shared_access_predicate_and_hides_everything_else(
    db_session: AsyncSession,
) -> None:
    """PATCH reaches only documents the caller could also retrieve through one of their hubs.

    Every document the caller may not touch answers the same 404 as a missing one (I1, L2).
    """
    from tests.integration.helpers import create_test_document

    org_id, other_org = uuid4(), uuid4()
    hub_a = await create_test_hub(db_session, org_id, "patch-hub-a")
    hub_b = await create_test_hub(db_session, org_id, "patch-hub-b")
    foreign_hub = await create_test_hub(db_session, other_org, "patch-foreign")
    ok = await create_test_document(db_session, org_id, title="ok", hub_id=hub_a.id)
    other_hub = await create_test_document(db_session, org_id, title="other", hub_id=hub_b.id)
    secret = await create_test_document(
        db_session, org_id, title="secret", acl_tags=["secret"], hub_id=hub_a.id
    )
    global_outside = await create_test_document(
        db_session, org_id, title="glob", scope="global", hub_id=hub_b.id
    )
    deleted = await create_test_document(
        db_session, org_id, title="gone", status="superseded", hub_id=hub_a.id
    )
    foreign = await create_test_document(
        db_session, other_org, title="foreign", hub_id=foreign_hub.id
    )
    await db_session.commit()

    settings = _make_settings()
    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    redis_client = aioredis.from_url("redis://localhost:6379/0", decode_responses=True)
    await redis_client.flushdb()
    app = create_app(settings, session_factory=sf, redis_client=redis_client)

    def _tok(user: str, roles: list[str], hubs: list[UUID], tags: list[str] | None = None) -> str:
        return issue_hs256_token(
            settings=settings,
            user_id=user,
            org_id=org_id,
            hubs=hubs,
            tags=tags or [],
            roles=roles,
        )

    editor = {"Authorization": f"Bearer {_tok('ed', ['editor'], [hub_a.id])}"}
    reader = {"Authorization": f"Bearer {_tok('rd', ['reader'], [hub_a.id])}"}
    no_hubs = {"Authorization": f"Bearer {_tok('nh', ['editor'], [])}"}
    admin_untagged = {"Authorization": f"Bearer {_tok('ad', ['admin'], [])}"}
    body = {"acl_tags": []}

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:

            async def patch(doc_id: UUID, headers: dict[str, str]) -> httpx.Response:
                return await client.patch(f"/v1/documents/{doc_id}", json=body, headers=headers)

            assert (await patch(ok.id, editor)).status_code == 200
            missing = await patch(uuid4(), editor)
            assert missing.status_code == 404
            for hidden in (other_hub, secret, global_outside, deleted, foreign):
                resp = await patch(hidden.id, editor)
                assert resp.status_code == 404, hidden.title
                assert resp.json()["error"] == {
                    **missing.json()["error"],
                    "request_id": resp.json()["error"]["request_id"],
                }, hidden.title

            # No hub membership at all: nothing is reachable.
            assert (await patch(ok.id, no_hubs)).status_code == 404
            # A reader sees the document (it is eligible) but may not edit it.
            assert (await patch(ok.id, reader)).status_code == 403
            # An admin reaches any hub of their org, but still not another org's documents
            # or documents whose ACL tags they lack.
            assert (await patch(other_hub.id, admin_untagged)).status_code == 200
            assert (await patch(secret.id, admin_untagged)).status_code == 404
            assert (await patch(foreign.id, admin_untagged)).status_code == 404
            assert (await patch(deleted.id, admin_untagged)).status_code == 404
    finally:
        await redis_client.aclose()
