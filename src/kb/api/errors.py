"""Uniform API error envelope, error codes, and FastAPI exception handlers."""

import logging
from enum import StrEnum
from typing import Any, cast

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import Response

from kb.domain.protocols import (
    DailyCapReachedError,
    EmbedderUnavailableError,
    LLMError,
    LLMTimeoutError,
    ServiceBusyError,
)
from kb.llm.daily_cap import seconds_until_utc_midnight

logger = logging.getLogger(__name__)


class ErrorCode(StrEnum):
    """Canonical machine-readable error codes for API error envelopes."""

    unauthorized = "unauthorized"
    forbidden = "forbidden"
    not_found = "not_found"
    validation_error = "validation_error"
    conflict = "conflict"
    rate_limited = "rate_limited"
    quota_exceeded = "quota_exceeded"
    payload_too_large = "payload_too_large"
    unsupported_media_type = "unsupported_media_type"
    unprocessable_document = "unprocessable_document"
    timeout = "timeout"
    upstream_error = "upstream_error"
    service_unavailable = "service_unavailable"
    internal_error = "internal_error"


class ApiError(Exception):
    """Typed domain/API exception rendered into the uniform error envelope."""

    def __init__(
        self,
        code: ErrorCode | str,
        status_code: int,
        message: str,
        *,
        details: list[dict[str, str]] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.code = ErrorCode(code) if isinstance(code, str) else code
        self.status_code = status_code
        self.message = message
        self.details = details
        self.headers = headers or {}
        super().__init__(message)


def get_request_id(request: Request) -> str:
    """Retrieve the sanitized request_id attached by RequestIDMiddleware."""
    return str(getattr(request.state, "request_id", "unknown"))


def error_envelope(
    *,
    code: ErrorCode | str,
    message: str,
    request_id: str,
    details: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Build standard JSON error envelope."""
    err_body: dict[str, Any] = {
        "code": str(code),
        "message": message,
        "request_id": request_id,
    }
    if details is not None:
        err_body["details"] = details
    return {"error": err_body}


def error_response(
    *,
    code: ErrorCode | str,
    status_code: int,
    message: str,
    request_id: str,
    details: list[dict[str, str]] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """Create a JSONResponse wrapping the standard error envelope."""
    resp_headers = {"X-Request-ID": request_id}
    if headers:
        resp_headers.update(headers)
    return JSONResponse(
        status_code=status_code,
        content=error_envelope(
            code=code,
            message=message,
            request_id=request_id,
            details=details,
        ),
        headers=resp_headers,
    )


def _status_to_code(status_code: int) -> ErrorCode:
    mapping = {
        401: ErrorCode.unauthorized,
        403: ErrorCode.forbidden,
        404: ErrorCode.not_found,
        405: ErrorCode.validation_error,
        409: ErrorCode.conflict,
        413: ErrorCode.payload_too_large,
        415: ErrorCode.unsupported_media_type,
        422: ErrorCode.validation_error,
        429: ErrorCode.rate_limited,
        502: ErrorCode.upstream_error,
        503: ErrorCode.service_unavailable,
        504: ErrorCode.timeout,
    }
    return mapping.get(status_code, ErrorCode.internal_error)


def retry_after_for(exc: BaseException) -> str:
    """``Retry-After`` seconds for a 503: until 00:00 UTC for a spent daily cap, else 5."""
    if isinstance(exc, DailyCapReachedError):
        return str(seconds_until_utc_midnight())
    return "5"


def llm_error_response_parts(exc: BaseException) -> tuple[ErrorCode, int, str]:
    """Return the error code, HTTP status and fixed client message for a failure.

    A model timeout is 504 and any other model failure 502 (audit C1, D-064); everything else
    is a 500. The messages are fixed text, so no exception detail reaches the client. Used by
    the JSON exception handler and by the SSE ``error`` event, so both report the same code.
    """
    if isinstance(exc, DailyCapReachedError):
        return (
            ErrorCode.service_unavailable,
            503,
            "The demo has used all of today's model calls. Please try again tomorrow.",
        )
    if isinstance(exc, ServiceBusyError):
        return (
            ErrorCode.service_unavailable,
            503,
            "The model is busy answering other questions. Please retry shortly.",
        )
    if isinstance(exc, EmbedderUnavailableError):
        return ErrorCode.upstream_error, 503, "The search service is temporarily unavailable."
    if isinstance(exc, LLMTimeoutError):
        return ErrorCode.timeout, 504, "The model did not answer in time."
    if isinstance(exc, LLMError):
        return ErrorCode.upstream_error, 502, "The model service failed to answer."
    return ErrorCode.internal_error, 500, "An unexpected error occurred during generation."


def register_exception_handlers(app: FastAPI) -> None:
    """Attach uniform exception handlers to the FastAPI application."""

    @app.exception_handler(ApiError)
    async def handle_api_error(request: Request, exc: ApiError) -> JSONResponse:
        return error_response(
            code=exc.code,
            status_code=exc.status_code,
            message=exc.message,
            request_id=get_request_id(request),
            details=exc.details,
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Expose only field path + message; NEVER echo submitted values
        details = [
            {
                "field": ".".join(str(part) for part in err.get("loc", ())),
                "message": str(err.get("msg", "Invalid value")),
            }
            for err in exc.errors()
        ]
        return error_response(
            code=ErrorCode.validation_error,
            status_code=422,
            message="Request validation failed.",
            request_id=get_request_id(request),
            details=details,
        )

    @app.exception_handler(StarletteHTTPException)
    @app.exception_handler(HTTPException)
    async def handle_http_exception(request: Request, exc: StarletteHTTPException) -> Response:
        if exc.status_code == 404:
            # The web app (SERVE_WEB) answers unmatched GET/HEAD paths outside the API prefixes.
            web = getattr(request.app.state, "web_fallback", None)
            if web is not None:
                served = web(request)
                if served is not None:
                    return cast(Response, served)
        code = _status_to_code(exc.status_code)
        msg = (
            "Not found."
            if exc.status_code == 404
            else ("Method not allowed." if exc.status_code == 405 else str(exc.detail))
        )
        return error_response(
            code=code,
            status_code=exc.status_code,
            message=msg,
            request_id=get_request_id(request),
            headers=dict(exc.headers) if exc.headers else None,
        )

    @app.exception_handler(LLMError)
    async def handle_llm_error(request: Request, exc: LLMError) -> JSONResponse:
        # The exception text names hosts and transport errors, so it goes to the log only.
        req_id = get_request_id(request)
        code, status_code, message = llm_error_response_parts(exc)
        logger.warning(
            "Model call failed [request_id=%s]: %s", req_id, type(exc).__name__, exc_info=exc
        )
        return error_response(
            code=code,
            status_code=status_code,
            message=message,
            request_id=req_id,
            headers={"Retry-After": retry_after_for(exc)} if status_code == 503 else None,
        )

    @app.exception_handler(Exception)
    async def handle_unhandled_exception(request: Request, exc: Exception) -> JSONResponse:
        req_id = get_request_id(request)
        logger.exception("Unhandled exception [request_id=%s]", req_id)
        return error_response(
            code=ErrorCode.internal_error,
            status_code=500,
            message="An internal server error occurred.",
            request_id=req_id,
        )
