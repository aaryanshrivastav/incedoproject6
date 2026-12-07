"""Prometheus scrape endpoint, outside /v1.

Authorization exception (rules/03): this route does not use a user JWT, because Prometheus scrapes
with a static bearer token. It answers 404 while ``METRICS_TOKEN`` is unset (the endpoint is off),
401 without a matching ``Authorization: Bearer`` header, and 200 with the metrics otherwise. The
token is compared in constant time and is never logged.
"""

from fastapi import APIRouter, Request, Response

from kb.api.errors import ApiError, ErrorCode
from kb.config import Settings
from kb.observability import metrics as obs_metrics

router = APIRouter()

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


@router.get("/metrics", include_in_schema=False)
async def scrape_metrics(request: Request) -> Response:
    """Return the Prometheus text exposition for this process."""
    settings: Settings = request.app.state.settings
    registry = obs_metrics.current()
    if not settings.METRICS_ENABLED or not settings.METRICS_TOKEN or registry is None:
        raise ApiError(code=ErrorCode.not_found, status_code=404, message="Not found.")
    header = request.headers.get("Authorization", "")
    scheme, _, supplied = header.partition(" ")
    if scheme.lower() != "bearer" or not obs_metrics.tokens_match(
        supplied.strip(), settings.METRICS_TOKEN
    ):
        raise ApiError(
            code=ErrorCode.unauthorized,
            status_code=401,
            message="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return Response(content=registry.render(), media_type=CONTENT_TYPE)
