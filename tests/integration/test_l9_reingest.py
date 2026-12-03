"""Changing the table text (D-076) makes affected table documents re-ingest as a new version."""

from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from kb.domain.documents import Block, BlockType, ParsedDocument, TableData
from kb.ingestion.parsers.tabular import CSVParser
from kb.ingestion.pipeline import IngestionPipeline, IngestRequest, IngestStatus
from kb.llm.fakes import FakeEmbedder

pytestmark = pytest.mark.integration


async def test_a_csv_stored_with_the_old_text_reingests_as_version_two(
    tmp_path: Path, db_session: AsyncSession
) -> None:
    path = tmp_path / "people.csv"
    path.write_text("Name,Notes\nAnn,\nBob,likes tea\n", encoding="utf-8")
    pipeline = IngestionPipeline(embedder=FakeEmbedder(dimension=768))
    request = IngestRequest(org_id=uuid4(), hub_name="l9-hub")

    # What the previous serializer stored: empty cells were printed as "Notes: ".
    new = CSVParser().parse(path)
    old_text = "Name: Ann | Notes: \nName: Bob | Notes: likes tea"
    table = next(b for b in new.blocks if b.type == BlockType.TABLE)
    assert table.text == "Name: Ann\nName: Bob | Notes: likes tea"
    legacy = ParsedDocument(
        title=new.title,
        blocks=[
            Block(
                type=BlockType.TABLE,
                text=old_text,
                section_path=table.section_path,
                table=TableData.model_validate(table.table),
            )
        ],
        page_count=1,
        metadata=new.metadata,
    )

    async def legacy_parse(_path: Path) -> ParsedDocument:
        return legacy

    with patch("kb.ingestion.pipeline.parse_document", legacy_parse):
        first = await pipeline.ingest_file(path, request)
    second = await pipeline.ingest_file(path, request)
    third = await pipeline.ingest_file(path, request)

    assert first.status == IngestStatus.CREATED and first.version == 1
    assert second.status == IngestStatus.UPDATED and second.version == 2
    assert third.status == IngestStatus.SKIPPED  # unchanged under the new text: still a no-op
