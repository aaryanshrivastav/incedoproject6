"""Local/test-only development token issuance endpoint."""

from uuid import UUID

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from kb.api.auth import VALID_ROLES, issue_hs256_token
from kb.api.deps import get_db_session
from kb.api.errors import ApiError, ErrorCode
from kb.api.ratelimit import rate_limit
from kb.config import Settings
from kb.db.models import HubModel

router = APIRouter(
    prefix="/v1",
    tags=["dev"],
    dependencies=[Depends(rate_limit("ip"))],
)


class DevTokenRequest(BaseModel):
    """Request payload for issuing a local/test HS256 JWT."""

    user_id: str = Field(min_length=1)
    org_id: UUID | None = None
    tags: list[str] = Field(default_factory=list)
    hubs: list[str] = Field(default_factory=list, description="Hub names or UUIDs")
    roles: list[str] = Field(default_factory=lambda: ["reader"])
    ttl_seconds: int = Field(default=3600, ge=1, le=86400)


class DevTokenResponse(BaseModel):
    """Issued bearer token response."""

    access_token: str
    token_type: str = "bearer"


@router.post("/dev/token", response_model=DevTokenResponse)
async def issue_dev_token(
    body: DevTokenRequest,
    request: Request,
    session: AsyncSession = Depends(get_db_session),  # noqa: B008
) -> DevTokenResponse:
    """Issue a signed dev JWT (only mounted when APP_ENV is 'local' or 'test')."""
    settings: Settings = request.app.state.settings
    effective_org = body.org_id or settings.DEFAULT_ORG_ID

    invalid_roles = [r for r in body.roles if r not in VALID_ROLES]
    if not body.roles or invalid_roles:
        raise ApiError(
            code=ErrorCode.validation_error,
            status_code=422,
            message="Invalid role specified.",
        )

    resolved_hub_ids: list[UUID] = []
    for hub_ref in body.hubs:
        try:
            hub_uuid = UUID(hub_ref)
            stmt = select(HubModel.id).where(
                HubModel.id == hub_uuid, HubModel.org_id == effective_org
            )
        except ValueError:
            stmt = select(HubModel.id).where(
                HubModel.name == hub_ref, HubModel.org_id == effective_org
            )
        found = (await session.execute(stmt)).scalar_one_or_none()
        if found is None:
            raise ApiError(
                code=ErrorCode.not_found,
                status_code=404,
                message="Hub not found.",
            )
        resolved_hub_ids.append(UUID(str(found)))

    token = issue_hs256_token(
        settings=settings,
        user_id=body.user_id,
        org_id=effective_org,
        tags=body.tags,
        hubs=resolved_hub_ids,
        roles=body.roles,
        ttl_seconds=body.ttl_seconds,
    )
    return DevTokenResponse(access_token=token)
