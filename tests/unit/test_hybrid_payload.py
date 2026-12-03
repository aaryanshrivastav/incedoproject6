"""Vector and full-text rows yield the same chunk payload (audit X3)."""

from types import SimpleNamespace
from uuid import uuid4

from kb.retrieval.hybrid import _payload

_FIELDS = (
    "document_id",
    "document_title",
    "source_uri",
    "text",
    "page",
    "section",
    "ordinal",
    "content_hash",
)


def _row(**extra: object) -> SimpleNamespace:
    base: dict[str, object] = dict(  # noqa: C408 - keyword form reads better here
        chunk_id=uuid4(),
        document_id=uuid4(),
        document_title="Doc",
        source_uri="file:///d.txt",
        text="hello",
        page=2,
        section="Intro",
        ordinal=3,
        content_hash="h",
    )
    return SimpleNamespace(**base, **extra)


def test_vector_and_fts_rows_produce_identical_payloads() -> None:
    """Whichever path found a chunk, the payload has the same keys and values."""
    vector_row = _row(distance=0.2)
    fts_row = SimpleNamespace(**{**vars(vector_row), "rank_score": 0.5})
    del fts_row.distance

    assert _payload(vector_row) == _payload(fts_row)
    assert set(_payload(vector_row)) == set(_FIELDS)
    assert _payload(vector_row)["text"] == "hello"
