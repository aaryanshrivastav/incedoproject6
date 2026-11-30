"""FastAPI dependencies for DB sessions, hub authorization, and AccessContext."""

from collections.abc import AsyncIterator, Callable, Coroutine
from typing import Any
from uuid import UUID

from fastapi import Depends, Path, Request
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.api.auth import AuthContext, get_auth_context
from kb.api.errors import ApiError, ErrorCode
from kb.db.models import HubModel
from kb.domain.retrieval import AccessContext


class HubAccess(BaseModel):
    """Authorized caller context and SQL-ready AccessContext for a verified hub."""

    model_config = ConfigDict(frozen=True)

    auth: AuthContext
    access: AccessContext


async def get_db_session(request: Request) -> AsyncIterator[AsyncSession]:
    """Yield an AsyncSession from app.state.session_factory."""
    session_factory: async_sessionmaker[AsyncSession] = request.app.state.session_factory
    async with session_factory() as session:
        yield session


async def verify_hub_access(
    session: AsyncSession,
    auth: AuthContext,
    hub_id: UUID,
    *,
    min_role: str = "reader",
    not_found_message: str = "Hub not found.",
) -> HubAccess:
    """Verify org-scoped hub existence, membership, and minimum role."""
    stmt = select(HubModel.id).where(
        HubModel.id == hub_id,
        HubModel.org_id == auth.org_id,
    )
    found = (await session.execute(stmt)).scalar_one_or_none()

    is_admin = "admin" in auth.roles
    if found is None or (not is_admin and hub_id not in auth.hub_ids):
        raise ApiError(
            code=ErrorCode.not_found,
            status_code=404,
            message=not_found_message,
        )

    if not auth.has_role(min_role):
        raise ApiError(
            code=ErrorCode.forbidden,
            status_code=403,
            message="Insufficient role for this operation.",
        )

    return HubAccess(
        auth=auth,
        access=AccessContext(
            org_id=auth.org_id,
            hub_id=hub_id,
            user_tags=auth.user_tags,
        ),
    )


def hub_access(
    min_role: str = "reader",
) -> Callable[..., Coroutine[Any, Any, HubAccess]]:
    """Dependency factory enforcing org-scoped hub existence, membership, and minimum role.

    Missing, cross-org, or unpermitted hubs return the exact same 404 body (D-032).
    Insufficient role on an accessible hub returns 403.
    """

    async def _dependency(
        hub_id: UUID = Path(..., description="Target hub UUID"),  # noqa: B008
        auth: AuthContext = Depends(get_auth_context),  # noqa: B008
        session: AsyncSession = Depends(get_db_session),  # noqa: B008
    ) -> HubAccess:
        return await verify_hub_access(session, auth, hub_id, min_role=min_role)

    return _dependency
