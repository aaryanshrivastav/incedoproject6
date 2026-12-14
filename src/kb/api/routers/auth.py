"""Public authentication endpoints for Google OAuth (GIS) and Guest sessions."""

from uuid import NAMESPACE_URL, uuid4, uuid5

from fastapi import APIRouter, BackgroundTasks, Depends, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession

from kb.api.auth import issue_hs256_token
from kb.api.deps import get_db_session
from kb.api.errors import ApiError, ErrorCode
from kb.api.google_auth import GoogleTokenVerifier
from kb.api.guest_samples import seed_guest_workspace
from kb.api.quotas import enforce_guest_signup_cap
from kb.api.ratelimit import GUEST_USER_PREFIX, rate_limit
from kb.config import Settings
from kb.db.repositories import GUEST_HUB_NAME, HubRepository, UserRepository

router = APIRouter(
    prefix="/v1/auth",
    tags=["auth"],
    dependencies=[Depends(rate_limit("ip"))],
)


def _guest_role(settings: Settings) -> str:
    """Guests may upload only in local/test; anywhere else they are read-only (audit M14).

    An anonymous caller must not be able to trigger parsing, OCR and embedding on a shared
    deployment, so outside ``APP_ENV`` local/test a guest can query but not ingest, unless the
    operator opts in with ``GUEST_CAN_UPLOAD`` for a short, private demo (D-176). Either way a
    guest writes only into its own private org and hub.
    """
    if settings.GUEST_CAN_UPLOAD:
        return "editor"
    return "editor" if settings.APP_ENV.strip().lower() in ("local", "test") else "reader"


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

    shared_org = settings.shared_org_uuid
    if shared_org is not None:
        # Shared-org mode: everyone joins one organization and sees its hubs. The role comes
        # from the ADMIN_EMAILS allowlist (the email is verified by the Google verifier);
        # everyone else is a reader, so nobody can upload into shared hubs by signing in.
        org_id = shared_org
        hub_ids = await HubRepository(session).list_ids_for_org(org_id)
        is_admin = identity.email is not None and identity.email.lower() in settings.admin_email_set
        roles = ["admin"] if is_admin else ["reader"]
    else:
        org_id = uuid5(NAMESPACE_URL, f"kb:google:{identity.sub}")
        hub = await HubRepository(session).get_or_create(org_id, "Personal")
        hub_ids = [hub.id]
        roles = ["editor"]
    # Bookkeeping only (audit H1): the token below, not this row, is the identity.
    await UserRepository(session).record_sign_in(f"google:{identity.sub}", org_id, is_guest=False)
    await session.commit()

    token = issue_hs256_token(
        settings=settings,
        user_id=f"google:{identity.sub}",
        org_id=org_id,
        hubs=hub_ids,
        roles=roles,
        tags=[],
        ttl_seconds=settings.AUTH_SESSION_TTL_SECONDS,
        display_name=identity.first_name,
    )
    return AuthTokenResponse(
        access_token=token,
        expires_in=settings.AUTH_SESSION_TTL_SECONDS,
    )


@router.post(
    "/guest",
    response_model=AuthTokenResponse,
    summary="Start an isolated anonymous guest session",
    dependencies=[Depends(rate_limit("guest_signin"))],
)
async def sign_in_as_guest(
    request: Request,
    background_tasks: BackgroundTasks,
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

    # Service-wide hourly cap: counted before anything is created, so a refused sign-up leaves
    # no org, hub or users row behind (D-154).
    await enforce_guest_signup_cap(request.app.state.redis_client, settings)

    guest_id = uuid4()
    org_id = uuid4()
    hub = await HubRepository(session).get_or_create(org_id, GUEST_HUB_NAME)
    await UserRepository(session).record_sign_in(
        f"{GUEST_USER_PREFIX}{guest_id}", org_id, is_guest=True
    )
    await session.commit()

    if settings.GUEST_SAMPLE_DIR.strip():
        # After the response, so sign-in stays fast; documents appear a few seconds later.
        background_tasks.add_task(
            seed_guest_workspace,
            settings=settings,
            org_id=org_id,
            hub_id=hub.id,
            hub_name=GUEST_HUB_NAME,
            embedder=request.app.state.embedder,
            session_factory=request.app.state.session_factory,
        )

    token = issue_hs256_token(
        settings=settings,
        user_id=f"{GUEST_USER_PREFIX}{guest_id}",
        org_id=org_id,
        hubs=[hub.id],
        roles=[_guest_role(settings)],
        tags=[],
        ttl_seconds=settings.GUEST_SESSION_TTL_SECONDS,  # shorter than a signed-in session
    )
    return AuthTokenResponse(
        access_token=token,
        expires_in=settings.GUEST_SESSION_TTL_SECONDS,
    )
