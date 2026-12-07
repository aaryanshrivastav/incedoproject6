"""JWT authentication, pluggable TokenVerifier Protocol, and AuthContext."""

from datetime import UTC, datetime, timedelta
from typing import Any, Protocol, runtime_checkable
from uuid import UUID

import jwt
from fastapi import Depends, Request
from pydantic import BaseModel, ConfigDict, Field

from kb.api.errors import ApiError, ErrorCode
from kb.config import Settings

ROLE_ORDER: dict[str, int] = {
    "reader": 1,
    "editor": 2,
    "admin": 3,
}
VALID_ROLES = frozenset(ROLE_ORDER.keys())
_UNAUTHORIZED_MSG = "Invalid or missing authentication credentials."


class AuthContext(BaseModel):
    """Verified caller identity, org, ACL tags, hub memberships, and roles (Invariant I1)."""

    model_config = ConfigDict(frozen=True)

    user_id: str = Field(min_length=1)
    org_id: UUID
    user_tags: frozenset[str] = Field(default_factory=frozenset)
    hub_ids: frozenset[UUID] = Field(default_factory=frozenset)
    roles: frozenset[str] = Field(min_length=1)
    display_name: str | None = None
    """Optional first name for the UI only. Never used for authorization or logged."""
    quota_exempt: bool = False
    """True only for an admin token the operator issued with ``kb auth issue-token`` (D-154).
    It exempts the caller from per-org and per-user quotas and from nothing else: access control
    is unchanged. The server never sets it on guest, Google or dev tokens."""

    def has_role(self, minimum: str) -> bool:
        """Return True if caller holds at least the requested role level."""
        required_rank = ROLE_ORDER.get(minimum)
        if required_rank is None:
            return False
        caller_rank = max((ROLE_ORDER.get(r, 0) for r in self.roles), default=0)
        return caller_rank >= required_rank


@runtime_checkable
class TokenVerifier(Protocol):
    """Protocol for verifying bearer tokens into an AuthContext."""

    def verify(self, token: str) -> AuthContext:
        """Verify token signature/claims and return AuthContext or raise ApiError(401)."""
        ...


def _unauthorized() -> ApiError:
    return ApiError(
        code=ErrorCode.unauthorized,
        status_code=401,
        message=_UNAUTHORIZED_MSG,
        headers={"WWW-Authenticate": "Bearer"},
    )


DISPLAY_NAME_MAX_LEN = 40


def clean_display_name(value: object) -> str | None:
    """Return a trimmed, control-character-free name of at most 40 characters, or None."""
    if not isinstance(value, str):
        return None
    cleaned = "".join(ch for ch in value if ch.isprintable()).strip()
    return cleaned[:DISPLAY_NAME_MAX_LEN] or None


class JwtVerifier:
    """HS256 JWT verifier with pinned algorithm list and strict claim validation."""

    def __init__(self, settings: Settings) -> None:
        self._secret = settings.JWT_SECRET
        self._issuer = settings.JWT_ISSUER
        self._audience = settings.JWT_AUDIENCE
        self._leeway = settings.JWT_LEEWAY_SECONDS

    def verify(self, token: str) -> AuthContext:
        """Verify HS256 JWT and extract AuthContext; any failure raises uniform 401."""
        try:
            payload: dict[str, Any] = jwt.decode(
                token,
                self._secret,
                algorithms=["HS256"],  # Pinned: never trust token header alg
                issuer=self._issuer,
                audience=self._audience,
                leeway=self._leeway,
                options={
                    "require": ["exp", "iat", "iss", "aud", "sub"],
                    "verify_signature": True,
                    "verify_exp": True,
                    "verify_iat": True,
                    "verify_iss": True,
                    "verify_aud": True,
                },
            )
        except Exception as exc:
            raise _unauthorized() from exc

        try:
            sub = payload.get("sub")
            if not isinstance(sub, str) or not sub.strip():
                raise ValueError("Invalid sub")

            org_raw = payload.get("org_id")
            if not isinstance(org_raw, str):
                raise ValueError("Missing org_id")
            org_id = UUID(org_raw)

            tags_raw = payload.get("tags")
            if not isinstance(tags_raw, list) or not all(isinstance(t, str) for t in tags_raw):
                raise ValueError("Invalid tags")
            user_tags = frozenset(t.strip() for t in tags_raw if t.strip())

            hubs_raw = payload.get("hubs")
            if not isinstance(hubs_raw, list) or not all(isinstance(h, str) for h in hubs_raw):
                raise ValueError("Invalid hubs")
            hub_ids = frozenset(UUID(h) for h in hubs_raw)

            roles_raw = payload.get("roles")
            if not isinstance(roles_raw, list) or not roles_raw:
                raise ValueError("Empty roles")
            if not all(isinstance(r, str) and r in VALID_ROLES for r in roles_raw):
                raise ValueError("Invalid role")
            roles = frozenset(roles_raw)

            return AuthContext(
                user_id=sub.strip(),
                org_id=org_id,
                user_tags=user_tags,
                hub_ids=hub_ids,
                roles=roles,
                display_name=clean_display_name(payload.get("name")),
                quota_exempt=payload.get("quota_exempt") is True and "admin" in roles,
            )
        except Exception as exc:
            raise _unauthorized() from exc


def issue_hs256_token(
    *,
    settings: Settings,
    user_id: str,
    org_id: UUID,
    tags: list[str] | None = None,
    hubs: list[UUID] | None = None,
    roles: list[str] | None = None,
    ttl_seconds: int = 3600,
    display_name: str | None = None,
    quota_exempt: bool = False,
) -> str:
    """Issue a signed HS256 JWT matching JwtVerifier requirements.

    ``quota_exempt`` adds the claim the CLI sets on admin tokens (D-154); it has no effect unless
    the token also carries the admin role.

    ``display_name`` is an optional first name carried in the ``name`` claim so the UI can greet
    the user. It is presentation only and is never used for authorization.
    """
    now = datetime.now(UTC)
    payload: dict[str, Any] = {
        "sub": user_id,
        "org_id": str(org_id),
        "tags": list(tags or []),
        "hubs": [str(h) for h in (hubs or [])],
        "roles": list(roles or ["reader"]),
        "iss": settings.JWT_ISSUER,
        "aud": settings.JWT_AUDIENCE,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(seconds=ttl_seconds)).timestamp()),
    }
    cleaned_name = clean_display_name(display_name)
    if cleaned_name is not None:
        payload["name"] = cleaned_name
    if quota_exempt:
        payload["quota_exempt"] = True
    return str(jwt.encode(payload, settings.JWT_SECRET, algorithm="HS256"))


def get_token_verifier(request: Request) -> TokenVerifier:
    """Return configured TokenVerifier from app state."""
    verifier: TokenVerifier = request.app.state.token_verifier
    return verifier


async def get_auth_context(
    request: Request,
    verifier: TokenVerifier = Depends(get_token_verifier),  # noqa: B008
) -> AuthContext:
    """Extract and verify Bearer JWT from Authorization header; attach user_id to request state."""
    auth_header = request.headers.get("Authorization")
    if not auth_header:
        raise _unauthorized()

    parts = auth_header.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise _unauthorized()

    token = parts[1].strip()
    ctx = verifier.verify(token)
    request.state.user_id = ctx.user_id
    return ctx
