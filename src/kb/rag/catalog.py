"""Document catalog answers: list what a caller can see in a hub, straight from the database."""

import logging

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.db.models import DocumentModel
from kb.domain.answers import AnswerResult, ResponseKind, Usage
from kb.domain.retrieval import AccessContext
from kb.retrieval.filters import eligible_document_conditions

logger = logging.getLogger(__name__)

CATALOG_PROMPT_VERSION = "catalog"
CATALOG_MODEL = "database"
EMPTY_CATALOG_MESSAGE = "There are no documents available to you in this hub yet."


class CatalogLister:
    """Builds a catalog answer from the documents the caller may access (I1, in SQL)."""

    def __init__(
        self, session_factory: async_sessionmaker[AsyncSession], *, max_items: int = 50
    ) -> None:
        """Store the session factory and the most titles listed in one answer."""
        self.session_factory = session_factory
        self.max_items = max_items

    async def list_documents(self, access: AccessContext) -> AnswerResult:
        """Return a markdown list of the caller's accessible active documents.

        Uses ``eligible_document_conditions`` so org, hub scope and ACL tags are enforced in
        SQL, exactly as for retrieval and the Knowledge page. Hidden documents are neither
        listed nor counted.

        Args:
            access: Verified AccessContext (org_id, hub_id, user_tags).

        Returns:
            A ``kind="catalog"`` AnswerResult with no citations and no model usage.
        """
        conditions = eligible_document_conditions(access, status="active")
        async with self.session_factory() as session:
            total = int(
                (
                    await session.execute(select(func.count(DocumentModel.id)).where(*conditions))
                ).scalar_one()
            )
            titles = list(
                (
                    await session.execute(
                        select(DocumentModel.title)
                        .where(*conditions)
                        .order_by(func.lower(DocumentModel.title), DocumentModel.id)
                        .limit(self.max_items)
                    )
                )
                .scalars()
                .all()
            )

        if total == 0:
            text = EMPTY_CATALOG_MESSAGE
        else:
            noun = "document" if total == 1 else "documents"
            lines = [f"This hub has {total} {noun} available to you:", ""]
            lines += [f"- {_clean_title(t)}" for t in titles]
            if total > len(titles):
                lines += ["", f"...and {total - len(titles)} more."]
            text = "\n".join(lines)
        logger.info("Catalog answer built: %d of %d documents listed.", len(titles), total)
        return AnswerResult(
            answer=text,
            citations=[],
            refusal=False,
            kind=ResponseKind.catalog,
            prompt_version=CATALOG_PROMPT_VERSION,
            model=CATALOG_MODEL,
            usage=Usage(),
            context_chunk_ids=[],
        )


def _clean_title(title: str) -> str:
    """Keep a title on one markdown line (titles come from uploaded files: untrusted text)."""
    return " ".join(title.split())
