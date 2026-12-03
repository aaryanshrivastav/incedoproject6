"""API middleware: Request ID, access logging, security headers, CORS, and body size limit."""

import json
import logging
import re
import time
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from kb.api.errors import ErrorCode, error_envelope
from kb.config import Settings

logger = logging.getLogger("kb.api.access")

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9-]{8,64}$")


class _PayloadTooLargeError(BaseException):
    """Internal signal raised when streamed/chunked request body exceeds max bytes."""


class RequestContextAndSecurityMiddleware(BaseHTTPMiddleware):
    """Assigns/echoes X-Request-ID, attaches security/rate-limit headers, and logs access."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        inbound_id = request.headers.get("X-Request-ID", "").strip()
        req_id = inbound_id if _REQUEST_ID_RE.match(inbound_id) else str(uuid4())
        request.state.request_id = req_id

        t0 = time.perf_counter()
        response = await call_next(request)
        duration_ms = (time.perf_counter() - t0) * 1000.0

        # Request ID header
        response.headers["X-Request-ID"] = req_id

        # Security headers on every response
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        if request.url.path.startswith("/v1"):
            response.headers["Cache-Control"] = "no-store"

        # Rate-limit headers if computed during request
        rl_headers: dict[str, str] | None = getattr(request.state, "rate_limit_headers", None)
        if rl_headers:
            for k, v in rl_headers.items():
                response.headers[k] = v

        # Structured access log (never logs query strings, bodies, Authorization, or tokens)
        route = request.scope.get("route")
        route_template = getattr(route, "path", request.url.path)
        user_id = getattr(request.state, "user_id", None)
        logger.info(
            "method=%s route=%s status=%d duration_ms=%.2f request_id=%s user_id=%s",
            request.method,
            route_template,
            response.status_code,
            duration_ms,
            req_id,
            user_id or "-",
        )
        return response


_UPLOAD_ROUTE_RE = re.compile(r"^/v1/hubs/[^/]+/documents$")


class BodySizeLimitMiddleware:
    """ASGI middleware enforcing MAX_REQUEST_BYTES (or MAX_UPLOAD_BYTES on upload routes)."""

    def __init__(self, app: ASGIApp, max_bytes: int, max_upload_bytes: int = 26_214_400) -> None:
        self.app = app
        self.max_bytes = max_bytes
        self.max_upload_bytes = max_upload_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        inbound_id = headers.get(b"x-request-id", b"").decode("latin-1").strip()
        req_id = inbound_id if _REQUEST_ID_RE.match(inbound_id) else str(uuid4())

        # Document upload route uses MAX_UPLOAD_BYTES instead of MAX_REQUEST_BYTES
        path = str(scope.get("path", ""))
        method = str(scope.get("method", "GET")).upper()
        is_upload = method == "POST" and bool(_UPLOAD_ROUTE_RE.match(path))
        max_limit = (self.max_upload_bytes + 65_536) if is_upload else self.max_bytes
        content_len_raw = headers.get(b"content-length")
        if content_len_raw is not None:
            try:
                content_len = int(content_len_raw.decode("ascii"))
                if content_len > max_limit:
                    await self._send_413(send, req_id)
                    return
            except ValueError:
                pass

        received_bytes = 0

        async def _limited_receive() -> Message:
            nonlocal received_bytes
            message = await receive()
            if message["type"] == "http.request":
                body = message.get("body", b"")
                received_bytes += len(body)
                if received_bytes > max_limit:
                    raise _PayloadTooLargeError()
            return message

        try:
            await self.app(scope, _limited_receive, send)
        except _PayloadTooLargeError:
            await self._send_413(send, req_id)

    async def _send_413(self, send: Send, req_id: str) -> None:
        payload = json.dumps(
            error_envelope(
                code=ErrorCode.payload_too_large,
                message="Request payload exceeds maximum allowed size.",
                request_id=req_id,
            )
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(payload)).encode("ascii")),
                    (b"x-request-id", req_id.encode("ascii")),
                    (b"x-content-type-options", b"nosniff"),
                    (b"referrer-policy", b"no-referrer"),
                    (b"x-frame-options", b"DENY"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": payload})


def register_middleware(app: FastAPI, settings: Settings) -> None:
    """Attach CORS, body limit, request ID, security headers, and access logging middleware."""
    origins = [o.strip() for o in settings.CORS_ALLOW_ORIGINS.split(",") if o.strip()]

    # Starlette wraps in reverse: the LAST middleware added is the OUTERMOST.
    # Order, outermost first: CORS, request context and security headers, body-size limit.
    # CORS must be outermost so early rejections (413 from the body limit) still carry
    # Access-Control-* headers and the browser shows the real error, not a network error.
    app.add_middleware(
        BodySizeLimitMiddleware,
        max_bytes=settings.MAX_REQUEST_BYTES,
        max_upload_bytes=settings.MAX_UPLOAD_BYTES,
    )
    app.add_middleware(RequestContextAndSecurityMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
        expose_headers=[
            "X-Request-ID",
            "Retry-After",
            "X-RateLimit-Limit",
            "X-RateLimit-Remaining",
            "X-RateLimit-Reset",
        ],
    )
