"""Every ingestion failure path records the document AND links it to the hub (audit E7, M15).

Before the shared ``_fail`` helper, parse failures linked the failed document to its hub but
empty-document and embedding failures did not, so those never showed in the hub's failed list.
"""

from pathlib import Path
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from kb.db.models import DocumentModel, HubDocumentModel, HubModel
from kb.domain.models import DocumentScope
from kb.ingestion.pipeline import IngestionPipeline, IngestRequest, IngestResult, IngestStatus
from kb.llm.fakes import FakeEmbedder


class _RaisingEmbedder(FakeEmbedder):
    async def embed(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("embedding service down")


class _ShortVectorEmbedder(FakeEmbedder):
    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 3 for _ in texts]


def _good_html(tmp_path: Path) -> Path:
    path = tmp_path / "good.html"
    path.write_text("<h1>Title</h1><p>Some real content to chunk.</p>", encoding="utf-8")
    return path


def _corrupt_pdf(tmp_path: Path) -> Path:
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"this is not a pdf")
    return path


async def _hub_links(session: AsyncSession, org_id: UUID, hub_name: str) -> list[DocumentModel]:
    stmt = (
        select(DocumentModel)
        .join(HubDocumentModel, HubDocumentModel.document_id == DocumentModel.id)
        .join(HubModel, HubModel.id == HubDocumentModel.hub_id)
        .where(DocumentModel.org_id == org_id, HubModel.name == hub_name)
    )
    return list((await session.execute(stmt)).scalars().all())


async def _run_failure(scenario: str, tmp_path: Path, org_id: UUID) -> IngestResult:
    request = IngestRequest(org_id=org_id, hub_name="docs-hub", scope=DocumentScope.HUB)
    if scenario == "corrupt_parse":
        pipeline = IngestionPipeline(embedder=FakeEmbedder(dimension=768))
        return await pipeline.ingest_file(_corrupt_pdf(tmp_path), request)
    if scenario == "unexpected_parse_error":
        pipeline = IngestionPipeline(embedder=FakeEmbedder(dimension=768))
        with patch("kb.ingestion.pipeline.get_parser", side_effect=RuntimeError("boom")):
            return await pipeline.ingest_file(_good_html(tmp_path), request)
    if scenario == "empty_document":
        path = tmp_path / "empty.html"
        path.write_text("<html><body></body></html>", encoding="utf-8")
        pipeline = IngestionPipeline(embedder=FakeEmbedder(dimension=768))
        return await pipeline.ingest_file(path, request)
    if scenario == "no_chunks":
        pipeline = IngestionPipeline(embedder=FakeEmbedder(dimension=768))
        with patch("kb.ingestion.pipeline.chunk", return_value=[]):
            return await pipeline.ingest_file(_good_html(tmp_path), request)
    if scenario == "embed_error":
        pipeline = IngestionPipeline(embedder=_RaisingEmbedder(dimension=768))
        return await pipeline.ingest_file(_good_html(tmp_path), request)
    if scenario == "wrong_dimension":
        pipeline = IngestionPipeline(embedder=_ShortVectorEmbedder(dimension=768))
        return await pipeline.ingest_file(_good_html(tmp_path), request)
    raise AssertionError(scenario)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("scenario", "stored_reason", "result_prefix"),
    [
        ("corrupt_parse", "corrupt", "corrupt"),
        ("unexpected_parse_error", "parse_error", "parse_error: boom"),
        ("empty_document", "empty", "empty"),
        ("no_chunks", "empty", "empty"),
        ("embed_error", "embed_error", "embed_error: embedding service down"),
        ("wrong_dimension", "embed_error", "embed_error: vector dimension 3 != expected 768"),
    ],
)
async def test_every_failure_path_is_recorded_and_linked_to_the_hub(
    scenario: str,
    stored_reason: str,
    result_prefix: str,
    tmp_path: Path,
    db_session: AsyncSession,
) -> None:
    org_id = uuid4()

    result = await _run_failure(scenario, tmp_path, org_id)

    assert result.status == IngestStatus.FAILED
    assert result.chunks_created == 0
    assert result.reason == result_prefix
    linked = await _hub_links(db_session, org_id, "docs-hub")
    assert [d.id for d in linked] == [result.document_id], f"{scenario}: not linked to its hub"
    assert linked[0].status == "failed"
    assert linked[0].failure_reason == stored_reason


@pytest.mark.integration
async def test_a_failed_document_is_never_eligible_for_retrieval(
    tmp_path: Path, db_session: AsyncSession
) -> None:
    """Linking a failed document to the hub must not make it retrievable (I1: active only)."""
    from kb.domain.retrieval import AccessContext
    from kb.retrieval.filters import eligible_document_conditions

    org_id = uuid4()
    result = await _run_failure("embed_error", tmp_path, org_id)
    hub = (await db_session.execute(select(HubModel).where(HubModel.org_id == org_id))).scalar_one()

    access = AccessContext(org_id=org_id, hub_id=hub.id, user_tags=frozenset())
    stmt = select(DocumentModel.id).where(*eligible_document_conditions(access))
    eligible = (await db_session.execute(stmt)).scalars().all()

    assert result.document_id not in eligible
