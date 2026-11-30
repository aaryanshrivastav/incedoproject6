"""Authenticated /v1 foundation endpoints: /v1/me and /v1/hubs."""

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from kb.api.auth import AuthContext, get_auth_context
from kb.api.deps import get_db_session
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


class HubItemResponse(BaseModel):
    """Accessible hub summary."""

    id: str
    name: str


@router.get("/me", response_model=MeResponse)
async def get_me(auth: AuthContext = Depends(get_auth_context)) -> MeResponse:  # noqa: B008
    """Return the caller's verified identity, org, ACL tags, hub IDs, and roles."""
    return MeResponse(
        user_id=auth.user_id,
        org_id=str(auth.org_id),
        tags=sorted(auth.user_tags),
        hub_ids=sorted(str(h) for h in auth.hub_ids),
        roles=sorted(auth.roles),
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
    return [HubItemResponse(id=str(h.id), name=h.name) for h in hubs]
