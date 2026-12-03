"""Model failures map to 504/502 in the uniform error envelope, never a bare 500 (audit C1)."""

import httpx
import pytest
from fastapi import FastAPI

from kb.api.errors import register_exception_handlers
from kb.domain.protocols import LLMTimeoutError, LLMUnavailableError

_LEAKY = "Ollama connection error at http://10.0.0.5:11434: ReadTimeout C:\\temp\\secret.pdf"


def _app() -> FastAPI:
    app = FastAPI()
    register_exception_handlers(app)

    @app.get("/timeout")
    async def _timeout() -> None:
        raise LLMTimeoutError(_LEAKY)

    @app.get("/unavailable")
    async def _unavailable() -> None:
        raise LLMUnavailableError(_LEAKY)

    @app.get("/other")
    async def _other() -> None:
        raise RuntimeError(_LEAKY)

    return app


async def _get(path: str) -> httpx.Response:
    transport = httpx.ASGITransport(app=_app(), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.get(path)


@pytest.mark.parametrize(
    ("path", "status", "code"),
    [
        ("/timeout", 504, "timeout"),
        ("/unavailable", 502, "upstream_error"),
        ("/other", 500, "internal_error"),
    ],
)
async def test_model_failures_map_to_their_status_codes(path: str, status: int, code: str) -> None:
    """A model timeout returns 504 and an upstream failure 502; anything else stays 500."""
    resp = await _get(path)

    assert resp.status_code == status
    assert resp.json()["error"]["code"] == code


@pytest.mark.parametrize("path", ["/timeout", "/unavailable"])
async def test_model_failure_responses_do_not_leak_internals(path: str) -> None:
    """The exception text (host, path, transport detail) never reaches the response body."""
    resp = await _get(path)

    for fragment in ("10.0.0.5", "secret.pdf", "ReadTimeout", "Ollama"):
        assert fragment not in resp.text
