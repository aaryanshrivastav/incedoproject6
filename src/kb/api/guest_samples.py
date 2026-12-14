"""Sample documents for a new guest workspace, for a short private demo (D-176).

When ``GUEST_SAMPLE_DIR`` is set, guest sign-in schedules :func:`seed_guest_workspace` as a
background task, so the token comes back at once and the documents appear a few seconds later.
Each file goes through the normal ingestion pipeline (parsing, chunking, the context injection
screen, embedding, versioning and the corpus epoch bump), into the guest's own org and hub with
hub scope and no ACL tags: exactly where the guest's own upload of the same file would go. So
no guest ever sees another guest's copy (I1), and nothing about seeding bypasses a check that an
upload would pass through, apart from the per-org upload quota (the operator chose the files).

A file that fails is logged by type and skipped; seeding never raises into the request.
"""

import asyncio
import logging
from pathlib import Path
from uuid import UUID

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.config import Settings
from kb.domain.models import DocumentScope
from kb.domain.protocols import EmbedderProtocol, LLMError
from kb.ingestion.pipeline import IngestionPipeline, IngestRequest, IngestStatus

logger = logging.getLogger(__name__)


def sample_files(directory: Path, allowed_exts: set[str]) -> list[Path]:
    """The files in ``directory`` (not recursive) with an allowed extension, sorted by name.

    Returns an empty list when the folder does not exist.
    """
    if not directory.is_dir():
        return []
    return sorted(
        p
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower().lstrip(".") in allowed_exts
    )


async def seed_guest_workspace(
    *,
    settings: Settings,
    org_id: UUID,
    hub_id: UUID,
    hub_name: str,
    embedder: EmbedderProtocol,
    session_factory: async_sessionmaker[AsyncSession],
) -> int:
    """Ingest every sample file into one guest's own hub; return how many were added.

    Never raises: a failed or timed-out file is logged (exception type only) and skipped.
    """
    allowed = {
        ext.strip().lower().lstrip(".")
        for ext in settings.ALLOWED_UPLOAD_EXTENSIONS.split(",")
        if ext.strip()
    }
    files = sample_files(Path(settings.GUEST_SAMPLE_DIR), allowed)
    if not files:
        logger.warning("guest samples: no usable files in GUEST_SAMPLE_DIR")
        return 0
    pipeline = IngestionPipeline(
        embedder=embedder,
        session_factory=session_factory,
        guard_thresholds=(
            settings.CONTEXT_INJECTION_DROP_THRESHOLD,
            settings.CONTEXT_INJECTION_FLAG_THRESHOLD,
        ),
    )
    added = 0
    for path in files:
        request = IngestRequest(
            org_id=org_id,
            hub_name=hub_name,
            scope=DocumentScope.HUB,
            acl_tags=[],
            # The same form as an upload, so the guest's own upload of this name is a new
            # version of it, and the document list shows the plain file name.
            source_uri_override=f"upload://{hub_id}/{path.name}",
        )
        try:
            result = await asyncio.wait_for(
                pipeline.ingest_file(path, request), timeout=settings.INGEST_TIMEOUT_SECONDS
            )
        except (TimeoutError, LLMError, SQLAlchemyError, OSError) as exc:
            logger.warning("guest samples: a file was skipped (%s)", type(exc).__name__)
            continue
        if result.status in (IngestStatus.CREATED, IngestStatus.UPDATED):
            added += 1
        elif result.status == IngestStatus.FAILED:
            logger.warning("guest samples: a file could not be processed")
    logger.info("guest samples: added=%d of files=%d", added, len(files))
    return added
