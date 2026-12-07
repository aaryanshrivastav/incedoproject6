"""Atomic Redis Lua fixed-window rate limiter with fail-closed/open support."""

import logging
import time
from collections.abc import Callable, Coroutine
from typing import Any

from fastapi import Depends, Request

from kb.api.auth import AuthContext, get_auth_context
from kb.api.errors import ApiError, ErrorCode
from kb.config import Settings
from kb.observability import metrics as obs_metrics

logger = logging.getLogger(__name__)

GUEST_USER_PREFIX = "guest:"
"""User IDs of anonymous guest sessions start with this (see ``/v1/auth/guest``)."""

# Atomic fixed-window counter: INCR key, set EXPIRE on first hit, return {count, ttl}
_LUA_FIXED_WINDOW = """
local current = redis.call('INCR', KEYS[1])
if current == 1 then
    redis.call('EXPIRE', KEYS[1], tonumber(ARGV[1]))
end
local ttl = redis.call('TTL', KEYS[1])
if ttl < 0 then
    ttl = tonumber(ARGV[1])
end
return {current, ttl}
"""


def get_client_ip(request: Request, trusted_proxy_count: int) -> str:
    """Extract client IP, honoring X-Forwarded-For only when trusted_proxy_count > 0."""
    if trusted_proxy_count > 0:
        xff = request.headers.get("X-Forwarded-For", "")
        parts = [p.strip() for p in xff.split(",") if p.strip()]
        if len(parts) >= trusted_proxy_count:
            return parts[-trusted_proxy_count]
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def _bucket_limit(settings: Settings, bucket: str) -> int:
    mapping = {
        "default": settings.RATE_LIMIT_DEFAULT,
        "query": settings.RATE_LIMIT_QUERY,
        "upload": settings.RATE_LIMIT_UPLOAD,
        "ip": settings.RATE_LIMIT_IP,
        "guest_signin": settings.RATE_LIMIT_GUEST_SIGNIN,
        "guest_query": settings.RATE_LIMIT_GUEST_QUERY,
    }
    return mapping.get(bucket, settings.RATE_LIMIT_DEFAULT)


async def _enforce_rate_limit(
    request: Request,
    *,
    bucket: str,
    subject: str,
) -> None:
    settings: Settings = request.app.state.settings
    redis_client: Any = request.app.state.redis_client
    window = settings.RATE_LIMIT_WINDOW_SECONDS
    limit = _bucket_limit(settings, bucket)
    key = f"rl:{bucket}:{subject}"

    try:
        res = await redis_client.eval(_LUA_FIXED_WINDOW, 1, key, window)
        count = int(res[0])
        ttl = max(1, int(res[1]))
    except Exception as exc:
        logger.warning(
            "Rate limiter Redis error for bucket=%s (policy=%s): %s",
            bucket,
            settings.RATE_LIMIT_ON_ERROR,
            exc,
        )
        if settings.RATE_LIMIT_ON_ERROR == "allow":
            return
        raise ApiError(
            code=ErrorCode.service_unavailable,
            status_code=503,
            message="Rate limiting service temporarily unavailable.",
        ) from exc

    remaining = max(0, limit - count)
    reset_ts = int(time.time()) + ttl
    rl_headers = {
        "X-RateLimit-Limit": str(limit),
        "X-RateLimit-Remaining": str(remaining),
        "X-RateLimit-Reset": str(reset_ts),
    }
    request.state.rate_limit_headers = rl_headers

    if count > limit:
        obs_metrics.rate_limited(bucket)
        rl_headers["Retry-After"] = str(ttl)
        raise ApiError(
            code=ErrorCode.rate_limited,
            status_code=429,
            message="Rate limit exceeded. Please retry later.",
            headers=rl_headers,
        )


def rate_limit(bucket: str = "default") -> Callable[..., Coroutine[Any, Any, None]]:
    """Dependency factory enforcing fixed-window rate limits per IP or authenticated user."""
    if bucket == "guest_signin":
        # Stricter than "ip": every guest sign-in creates an org, a hub and a users row.
        async def _guest_signin_dependency(request: Request) -> None:
            settings: Settings = request.app.state.settings
            ip = get_client_ip(request, settings.TRUSTED_PROXY_COUNT)
            await _enforce_rate_limit(request, bucket="guest_signin", subject=ip)

        return _guest_signin_dependency

    if bucket == "guest_query":
        # Keyed by IP, not user: a guest gets a new user ID by signing in again, so a per-user
        # bucket never slows them down. Signed-in (non-guest) callers are not affected.
        async def _guest_query_dependency(
            request: Request,
            auth: AuthContext = Depends(get_auth_context),  # noqa: B008
        ) -> None:
            if not auth.user_id.startswith(GUEST_USER_PREFIX):
                return
            settings: Settings = request.app.state.settings
            ip = get_client_ip(request, settings.TRUSTED_PROXY_COUNT)
            await _enforce_rate_limit(request, bucket="guest_query", subject=ip)

        return _guest_query_dependency

    if bucket == "ip":

        async def _ip_dependency(request: Request) -> None:
            settings: Settings = request.app.state.settings
            ip = get_client_ip(request, settings.TRUSTED_PROXY_COUNT)
            await _enforce_rate_limit(request, bucket="ip", subject=ip)

        return _ip_dependency

    async def _user_dependency(
        request: Request,
        auth: AuthContext = Depends(get_auth_context),  # noqa: B008
    ) -> None:
        await _enforce_rate_limit(request, bucket=bucket, subject=auth.user_id)

    return _user_dependency
