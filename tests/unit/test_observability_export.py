"""6.1: the OTLP export path against a local stub receiver, and the startup refusals (D-130)."""

import base64
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest

from kb.config import Settings
from kb.observability import tracing as obs_tracing
from kb.observability.cost import PricingTable

_PROD: dict[str, Any] = {
    "DATABASE_URL": "postgresql+psycopg://kb:kb@localhost:5433/kb",
    "REDIS_URL": "redis://localhost:6379/0",
    "JWT_SECRET": "a-very-strong-production-secret-32chars!",
    "EMBEDDING_DIM": 768,
    "APP_ENV": "production",
}


def _settings(**kw: Any) -> Settings:
    return Settings(_env_file=None, **{**_PROD, **kw})


class _Receiver(BaseHTTPRequestHandler):
    seen: list[dict[str, Any]] = []

    def do_POST(self) -> None:  # noqa: N802 (http.server API)
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        _Receiver.seen.append(
            {"path": self.path, "headers": dict(self.headers.items()), "body": body}
        )
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *args: Any) -> None:  # silence
        return


def test_otlp_export_reaches_a_stub_receiver_with_langfuse_headers() -> None:
    _Receiver.seen = []
    server = HTTPServer(("127.0.0.1", 0), _Receiver)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    auth = base64.b64encode(b"pk-test:sk-test").decode()
    cfg = _settings(
        APP_ENV="test",
        TRACE_EXPORT="otlp",
        TRACE_HASH_SALT="salt",
        OTEL_EXPORTER_OTLP_ENDPOINT=f"http://127.0.0.1:{server.server_port}/api/public/otel",
        OTEL_EXPORTER_OTLP_HEADERS=(f"Authorization=Basic {auth},x-langfuse-ingestion-version=4"),
    )
    tel = obs_tracing.Telemetry.from_settings(cfg, PricingTable.empty())
    obs_tracing.install(tel)
    try:
        rt = obs_tracing.RequestTrace.start(
            request_id="e" * 32, route="/v1/x", method="GET", hub_id="h", user_id="u"
        )
        rt.finish(status_code=200)
        tel.force_flush()
    finally:
        obs_tracing.install(None)
        tel.shutdown()
        server.shutdown()
    assert _Receiver.seen, "no OTLP request reached the receiver"
    hit = _Receiver.seen[0]
    assert hit["path"] == "/api/public/otel/v1/traces"
    headers = {k.lower(): v for k, v in hit["headers"].items()}
    assert headers["authorization"] == f"Basic {auth}"
    assert headers["x-langfuse-ingestion-version"] == "4"
    assert "protobuf" in headers["content-type"]
    assert b"kb.request" in hit["body"] and b"kb.outcome" in hit["body"]


def test_production_refuses_context_text_capture() -> None:
    with pytest.raises(ValueError, match="TRACE_CAPTURE_CONTEXT_TEXT"):
        _settings(TRACE_CAPTURE_CONTEXT_TEXT=True, TRACE_HASH_SALT="s")


def test_production_refuses_tracing_without_a_hash_salt() -> None:
    with pytest.raises(ValueError, match="TRACE_HASH_SALT"):
        _settings(TRACE_HASH_SALT="")


def test_production_refuses_otlp_export_without_an_endpoint() -> None:
    with pytest.raises(ValueError, match="OTEL_EXPORTER_OTLP_ENDPOINT"):
        _settings(TRACE_EXPORT="otlp", TRACE_HASH_SALT="s", OTEL_EXPORTER_OTLP_ENDPOINT="")


def test_production_accepts_a_complete_observability_config() -> None:
    cfg = _settings(
        TRACE_EXPORT="otlp",
        TRACE_HASH_SALT="s",
        OTEL_EXPORTER_OTLP_ENDPOINT="https://cloud.langfuse.com/api/public/otel",
    )
    assert cfg.TRACE_EXPORT == "otlp"


def test_otlp_url_gets_the_traces_path_exactly_once() -> None:
    f = obs_tracing.otlp_traces_url
    assert f("https://x/api/public/otel") == "https://x/api/public/otel/v1/traces"
    assert f("https://x/api/public/otel/") == "https://x/api/public/otel/v1/traces"
    assert f("https://x/api/public/otel/v1/traces") == "https://x/api/public/otel/v1/traces"


def test_otlp_headers_parse_with_equals_and_spaces() -> None:
    parsed = obs_tracing.parse_otlp_headers("Authorization=Basic abc==,x-k=v")
    assert parsed == {"Authorization": "Basic abc==", "x-k": "v"}
