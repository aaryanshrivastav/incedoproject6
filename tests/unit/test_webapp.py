"""Serving the built web app from the API (7.4, D-156): files, SPA fallback, CSP, traversal."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.api.app import create_app
from kb.api.webapp import content_security_policy, is_api_path
from kb.config import Settings
from kb.llm.fakes import FakeEmbedder, FakeLLM, FakeReranker

INDEX = "<!doctype html><title>app shell</title>"
SECRET = "TOP-SECRET-OUTSIDE-THE-WEB-DIR"


class _OkSession:
    async def __aenter__(self) -> _OkSession:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    async def execute(self, *_: object) -> None:
        return None


class _Redis:
    async def ping(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None


def _make(dist: Path, **kw: Any) -> Any:
    settings = Settings(
        DATABASE_URL="postgresql+psycopg://u:p@localhost:5432/db",
        JWT_SECRET="test-secret-key-minimum-32-chars",
        EMBEDDING_DIM=768,
        GUARD_ENABLED=False,
        SERVE_WEB=kw.pop("serve", True),
        GOOGLE_CLIENT_ID=kw.pop("GOOGLE_CLIENT_ID", ""),  # never inherit one from the environment
        WEB_DIST_DIR=str(dist),
        **kw,
    )
    factory: async_sessionmaker[AsyncSession] = _OkSession  # type: ignore[assignment]
    return create_app(
        settings,
        session_factory=factory,
        redis_client=_Redis(),
        embedder=FakeEmbedder(dimension=768),
        llm=FakeLLM(),
        reranker=FakeReranker(),
    )


@pytest.fixture
def dist(tmp_path: Path) -> Path:
    root = tmp_path / "site" / "dist"
    (root / "assets").mkdir(parents=True)
    (root / "index.html").write_text(INDEX, encoding="utf-8")
    (root / "assets" / "index-abc123.js").write_text("console.log(1)", encoding="utf-8")
    (root / "favicon.svg").write_text("<svg/>", encoding="utf-8")
    (root / ".env").write_text("DOT=1", encoding="utf-8")
    (tmp_path / "site" / "secret.txt").write_text(SECRET, encoding="utf-8")
    (tmp_path / ".env").write_text(SECRET, encoding="utf-8")
    return root


@pytest.fixture
async def client(dist: Path) -> AsyncIterator[httpx.AsyncClient]:
    app = _make(dist)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        yield c


async def test_the_root_serves_the_app_shell_with_no_cache_and_a_csp(
    client: httpx.AsyncClient,
) -> None:
    resp = await client.get("/")
    assert resp.status_code == 200
    assert resp.text == INDEX
    assert resp.headers["cache-control"] == "no-cache"
    assert "default-src 'self'" in resp.headers["content-security-policy"]


async def test_hashed_assets_are_cached_for_a_year_and_immutable(
    client: httpx.AsyncClient,
) -> None:
    resp = await client.get("/assets/index-abc123.js")
    assert resp.status_code == 200
    assert resp.headers["cache-control"] == "public, max-age=31536000, immutable"


async def test_other_root_files_are_not_cached_long(client: httpx.AsyncClient) -> None:
    resp = await client.get("/favicon.svg")
    assert resp.status_code == 200
    assert resp.headers["cache-control"] == "no-cache"


async def test_an_unknown_client_route_falls_back_to_the_app_shell(
    client: httpx.AsyncClient,
) -> None:
    for path in ("/chat", "/hubs/abc/documents", "/sign-in/"):
        resp = await client.get(path)
        assert resp.status_code == 200, path
        assert resp.text == INDEX, path


async def test_a_missing_file_with_an_extension_is_a_404_not_the_app_shell(
    client: httpx.AsyncClient,
) -> None:
    resp = await client.get("/assets/missing-0000.js")
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "not_found"


@pytest.mark.parametrize(
    "path",
    [
        "/v1/nope",
        "/v1/hubs/not-a-route/also-not",
        "/health/nope",
        "/metrics/nope",
        "/docs/nope",
        "/openapi.json/x",
    ],
)
async def test_unknown_api_paths_keep_the_json_error_envelope(
    client: httpx.AsyncClient, path: str
) -> None:
    resp = await client.get(path)
    assert resp.status_code == 404
    body = resp.json()["error"]
    assert body["code"] == "not_found"
    assert body["request_id"]
    assert "app shell" not in resp.text


async def test_real_api_routes_are_unaffected(client: httpx.AsyncClient) -> None:
    assert (await client.get("/health")).json() == {"status": "ok"}
    assert (await client.get("/v1/me")).status_code == 401  # needs a token: still the API's answer
    assert "content-security-policy" not in (await client.get("/health")).headers


async def test_only_get_and_head_reach_the_web_app(client: httpx.AsyncClient) -> None:
    assert (await client.head("/chat")).status_code == 200
    resp = await client.post("/chat", json={})
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "not_found"


@pytest.mark.parametrize(
    "path",
    [
        "/..%2f.env",
        "/..%2F..%2F.env",
        "/%2e%2e/%2e%2e/.env",
        "/%2e%2e%2fsecret.txt",
        "/assets/..%2f..%2fsecret.txt",
        "/assets/%2e%2e/%2e%2e/secret.txt",
        "/..%5c..%5csecret.txt",
        "/.env",
        "/assets/../.env",
        "/%00",
        "/index.html%00.js",
        "/%252e%252e/%252e%252e/secret.txt",
    ],
)
async def test_traversal_attempts_never_read_outside_the_web_directory(
    client: httpx.AsyncClient, path: str
) -> None:
    resp = await client.get(path)
    assert SECRET not in resp.text
    assert "DOT=1" not in resp.text
    assert resp.status_code in (200, 404, 400, 422)
    if resp.status_code == 200:
        assert resp.text == INDEX  # only ever the app shell, never a file read from disk


async def test_a_symlink_out_of_the_web_directory_is_not_followed(
    client: httpx.AsyncClient, dist: Path
) -> None:
    link = dist / "assets" / "escape.txt"
    try:
        link.symlink_to(dist.parent / "secret.txt")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available here")
    resp = await client.get("/assets/escape.txt")
    assert resp.status_code == 404
    assert SECRET not in resp.text


async def test_dotfiles_in_the_web_directory_are_never_served(client: httpx.AsyncClient) -> None:
    resp = await client.get("/.env")
    assert resp.status_code == 404
    assert "DOT=1" not in resp.text


def test_the_csp_without_google_allows_only_self() -> None:
    csp = content_security_policy(google=False)
    assert "default-src 'self'" in csp
    assert "script-src 'self'" in csp and "accounts.google.com" not in csp
    assert "connect-src 'self'" in csp
    assert "frame-ancestors 'none'" in csp
    assert "frame-src 'none'" in csp
    assert "unsafe-inline" not in csp and "unsafe-eval" not in csp
    assert "http" not in csp  # no CDN, no remote origin of any kind


def test_the_csp_with_google_adds_exactly_the_documented_origins() -> None:
    csp = content_security_policy(google=True)
    assert "script-src 'self' https://accounts.google.com/gsi/client" in csp
    assert "connect-src 'self' https://accounts.google.com/gsi/" in csp
    assert "frame-src https://accounts.google.com/gsi/" in csp
    assert "style-src 'self' https://accounts.google.com/gsi/style" in csp
    assert "unsafe-inline" not in csp
    assert "frame-ancestors 'none'" in csp


async def test_google_sign_in_adds_the_google_origins_and_referrer_policy(dist: Path) -> None:
    app = _make(dist, GOOGLE_CLIENT_ID="abc.apps.googleusercontent.com")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        resp = await c.get("/")
    assert "https://accounts.google.com/gsi/client" in resp.headers["content-security-policy"]
    assert resp.headers["referrer-policy"] == "strict-origin-when-cross-origin"
    assert resp.headers["x-frame-options"] == "DENY"


async def test_without_google_the_referrer_policy_stays_no_referrer(
    client: httpx.AsyncClient,
) -> None:
    assert (await client.get("/")).headers["referrer-policy"] == "no-referrer"


async def test_the_web_app_is_off_by_default(dist: Path) -> None:
    app = _make(dist, serve=False)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        resp = await c.get("/")
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "not_found"


def test_serving_without_a_built_app_fails_at_startup(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="index.html"):
        _make(tmp_path / "nothing")


def test_api_prefix_matching_is_exact_on_segments() -> None:
    assert is_api_path("/v1") and is_api_path("/v1/x") and is_api_path("/health")
    assert not is_api_path("/v10") and not is_api_path("/healthy") and not is_api_path("/chat")
