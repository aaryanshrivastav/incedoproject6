"""Public authentication endpoints for Google OAuth (GIS) and Guest sessions."""

from uuid import NAMESPACE_URL, uuid4, uuid5

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession

from kb.api.auth import issue_hs256_token
from kb.api.deps import get_db_session
from kb.api.errors import ApiError, ErrorCode
from kb.api.google_auth import GoogleTokenVerifier
from kb.api.ratelimit import rate_limit
from kb.config import Settings
from kb.db.repositories import HubRepository

router = APIRouter(
    prefix="/v1/auth",
    tags=["auth"],
    dependencies=[Depends(rate_limit("ip"))],
)


class GoogleSignInRequest(BaseModel):
    """Request payload containing a Google Identity Services ID token."""

    model_config = ConfigDict(extra="forbid")

    id_token: str = Field(min_length=10, max_length=8192)


class AuthTokenResponse(BaseModel):
    """Issued API session bearer token response."""

    access_token: str
    token_type: str = "bearer"
    expires_in: int


@router.post(
    "/google",
    response_model=AuthTokenResponse,
    summary="Sign in with a Google ID token",
)
async def sign_in_with_google(
    body: GoogleSignInRequest,
    request: Request,
    session: AsyncSession = Depends(get_db_session),  # noqa: B008
) -> AuthTokenResponse:
    """Verify Google ID token, provision personal workspace, and issue API JWT."""
    settings: Settings = request.app.state.settings
    if not settings.GOOGLE_CLIENT_ID.strip():
        raise ApiError(
            code=ErrorCode.service_unavailable,
            status_code=503,
            message="Google sign-in is not configured.",
        )

    verifier: GoogleTokenVerifier = request.app.state.google_verifier
    identity = await verifier.verify(body.id_token)

    org_id = uuid5(NAMESPACE_URL, f"kb:google:{identity.sub}")
    hub = await HubRepository(session).get_or_create(org_id, "Personal")
    await session.commit()

    token = issue_hs256_token(
        settings=settings,
        user_id=f"google:{identity.sub}",
        org_id=org_id,
        hubs=[hub.id],
        roles=["editor"],
        tags=[],
        ttl_seconds=settings.AUTH_SESSION_TTL_SECONDS,
    )
    return AuthTokenResponse(
        access_token=token,
        expires_in=settings.AUTH_SESSION_TTL_SECONDS,
    )


@router.post(
    "/guest",
    response_model=AuthTokenResponse,
    summary="Start an isolated anonymous guest session",
)
async def sign_in_as_guest(
    request: Request,
    session: AsyncSession = Depends(get_db_session),  # noqa: B008
) -> AuthTokenResponse:
    """Provision a fresh isolated personal org & hub for a single guest session."""
    settings: Settings = request.app.state.settings
    if not settings.GUEST_AUTH_ENABLED:
        raise ApiError(
            code=ErrorCode.forbidden,
            status_code=403,
            message="Guest sign-in is disabled.",
        )

    guest_id = uuid4()
    org_id = uuid4()
    hub = await HubRepository(session).get_or_create(org_id, "Personal")
    await session.commit()

    token = issue_hs256_token(
        settings=settings,
        user_id=f"guest:{guest_id}",
        org_id=org_id,
        hubs=[hub.id],
        roles=["editor"],
        tags=[],
        ttl_seconds=settings.AUTH_SESSION_TTL_SECONDS,
    )
    return AuthTokenResponse(
        access_token=token,
        expires_in=settings.AUTH_SESSION_TTL_SECONDS,
    )
