"""Access control filter for retrieval and document listing queries.

This module is the ONLY place in the codebase where the retrieval access predicate
is defined, enforcing Invariant I1 (Access filter in the query).

Never retrieve candidates first and filter afterwards. Every query that accesses
the knowledge repository must apply these conditions directly inside SQL.
"""

from sqlalchemy import ColumnElement, and_, cast, or_, select
from sqlalchemy.dialects.postgresql import ARRAY, VARCHAR

from kb.db.models import ChunkModel, DocumentModel, HubDocumentModel
from kb.domain.retrieval import AccessContext


def _document_conditions(
    access: AccessContext,
    *,
    status: str | None = "active",
) -> list[ColumnElement[bool]]:
    """Shared SQLAlchemy document eligibility conditions (org, status, hub/scope, ACL)."""
    conditions: list[ColumnElement[bool]] = []

    if status is not None:
        conditions.append(DocumentModel.status == status)

    # Strict tenant isolation (org_id)
    conditions.append(DocumentModel.org_id == access.org_id)

    # Hub scope or explicit hub membership
    hub_membership_exists = (
        select(1)
        .select_from(HubDocumentModel)
        .where(
            and_(
                HubDocumentModel.hub_id == access.hub_id,
                HubDocumentModel.document_id == DocumentModel.id,
            )
        )
        .exists()
    )
    conditions.append(
        or_(
            DocumentModel.scope == "global",
            hub_membership_exists,
        )
    )

    # Document ACL tags: empty user_tags sees untagged docs only
    user_tags_list = sorted(access.user_tags)
    user_tags_param = cast(user_tags_list, ARRAY(VARCHAR))
    empty_tags_param = cast([], ARRAY(VARCHAR))
    conditions.append(
        or_(
            DocumentModel.acl_tags == empty_tags_param,
            DocumentModel.acl_tags.op("&&")(user_tags_param),
        )
    )

    return conditions


def eligible_document_conditions(
    access: AccessContext,
    *,
    status: str | None = "active",
) -> list[ColumnElement[bool]]:
    """Return SQLAlchemy expressions restricting documents to those eligible for access."""
    return _document_conditions(access, status=status)


def eligible_chunk_conditions(access: AccessContext) -> list[ColumnElement[bool]]:
    """Return SQLAlchemy expressions restricting chunk candidates to authorized documents.

    Enforces Invariant I1:
      A chunk is eligible only if all four conditions hold:
        1. chunks.is_active is True AND documents.status = 'active'
        2. documents.org_id = access.org_id
        3. documents.scope = 'global' OR EXISTS (hub_documents row for (hub_id, doc_id))
        4. documents.acl_tags = '{}' OR documents.acl_tags && access.user_tags
    """
    return [
        ChunkModel.is_active.is_(True),
        *_document_conditions(access, status="active"),
    ]
