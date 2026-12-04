"""Authenticated /v1 foundation endpoints: /v1/me and /v1/hubs."""

from datetime import datetime

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from kb.api.auth import AuthContext, get_auth_context
from kb.api.deps import get_db_session
from kb.api.errors import ApiError, ErrorCode
from kb.api.ratelimit import rate_limit
from kb.db.models import HubModel

# Every route attached to v1_router inherits auth + default rate limiting
router = APIRouter(
    prefix="/v1",
    tags=["v1"],
    dependencies=[Depends(get_auth_context), Depends(rate_limit("default"))],
)


class MeResponse(BaseModel):
    """Caller identity and authorization claims extracted from the verified token."""

    user_id: str
    org_id: str
    tags: list[str]
    hub_ids: list[str]
    roles: list[str]
    display_name: str | None = None


class HubItemResponse(BaseModel):
    """Accessible hub summary."""

    id: str
    name: str
    created_at: datetime | None = None


class HubCreateRequest(BaseModel):
    """Request body for creating a hub."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=100)

    @field_validator("name")
    @classmethod
    def strip_and_validate_name(cls, v: str) -> str:
        trimmed = v.strip()
        if not trimmed or len(trimmed) > 100:
            raise ValueError("Hub name must be 1 to 100 characters after trimming")
        return trimmed


@router.get("/me", response_model=MeResponse)
async def get_me(auth: AuthContext = Depends(get_auth_context)) -> MeResponse:  # noqa: B008
    """Return the caller's verified identity, org, ACL tags, hub IDs, and roles."""
    return MeResponse(
        user_id=auth.user_id,
        org_id=str(auth.org_id),
        tags=sorted(auth.user_tags),
        hub_ids=sorted(str(h) for h in auth.hub_ids),
        roles=sorted(auth.roles),
        display_name=auth.display_name,
    )


@router.get("/hubs", response_model=list[HubItemResponse])
async def list_hubs(
    auth: AuthContext = Depends(get_auth_context),  # noqa: B008
    session: AsyncSession = Depends(get_db_session),  # noqa: B008
) -> list[HubItemResponse]:
    """Return hubs accessible to the caller in their org, sorted by name."""
    stmt = select(HubModel).where(HubModel.org_id == auth.org_id)
    if "admin" not in auth.roles:
        if not auth.hub_ids:
            return []
        stmt = stmt.where(HubModel.id.in_(auth.hub_ids))
    stmt = stmt.order_by(HubModel.name.asc())

    hubs = (await session.execute(stmt)).scalars().all()
    return [HubItemResponse(id=str(h.id), name=h.name, created_at=h.created_at) for h in hubs]


@router.post(
    "/hubs",
    response_model=HubItemResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_hub(
    body: HubCreateRequest,
    auth: AuthContext = Depends(get_auth_context),  # noqa: B008
    session: AsyncSession = Depends(get_db_session),  # noqa: B008
) -> HubItemResponse:
    """Create a new hub in the caller's organization (admin only)."""
    if not auth.has_role("admin"):
        raise ApiError(
            code=ErrorCode.forbidden,
            status_code=403,
            message="Admin role is required to create hubs.",
        )

    hub = HubModel(org_id=auth.org_id, name=body.name)
    session.add(hub)
    try:
        await session.commit()
        await session.refresh(hub)
    except IntegrityError as exc:
        await session.rollback()
        raise ApiError(
            code=ErrorCode.conflict,
            status_code=409,
            message="A hub with this name already exists.",
        ) from exc

    return HubItemResponse(id=str(hub.id), name=hub.name, created_at=hub.created_at)
