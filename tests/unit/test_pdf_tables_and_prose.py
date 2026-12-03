"""PDF parser: no fake tables from prose, and a real table's text appears once (audit H4)."""

from pathlib import Path

import pytest
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Table

from kb.domain.documents import BlockType
from kb.ingestion.parsers import pdf as pdf_module
from kb.ingestion.parsers.pdf import PDFParser

_PROSE = (
    "Employees accrue twenty days of paid leave every calendar year and may carry five unused "
    "days into the next year. Requests need manager approval at least two weeks ahead."
)


def _build(path: Path, elements: list[object]) -> Path:
    SimpleDocTemplate(str(path), pagesize=letter).build(elements)
    return path


def test_prose_only_pdf_has_no_table_blocks_and_no_duplicated_text(tmp_path: Path) -> None:
    styles = getSampleStyleSheet()
    elements: list[object] = []
    for page in range(3):
        elements.append(Paragraph(f"Section {page}", styles["Heading1"]))
        for _ in range(4):
            elements.append(Paragraph(_PROSE, styles["Normal"]))
        elements.append(PageBreak())
    pdf = _build(tmp_path / "prose.pdf", elements)

    parsed = PDFParser(ocr_char_threshold=5).parse(pdf)

    assert [b for b in parsed.blocks if b.type == BlockType.TABLE] == []
    # each source line is present exactly once across all blocks
    text = " ".join(b.text for b in parsed.blocks)
    assert text.count("Requests need manager approval") == 12


def test_ruled_table_is_one_block_and_not_repeated_as_paragraphs(tmp_path: Path) -> None:
    styles = getSampleStyleSheet()
    table = Table(
        [["Metric", "Value"], ["Revenue", "$100M"], ["EBITDA", "$25M"]],
        style=[("GRID", (0, 0), (-1, -1), 1, colors.black)],
    )
    pdf = _build(
        tmp_path / "table.pdf",
        [
            Paragraph("Quarterly report", styles["Title"]),
            Paragraph(_PROSE, styles["Normal"]),
            table,
        ],
    )

    parsed = PDFParser(ocr_char_threshold=5).parse(pdf)

    tables = [b for b in parsed.blocks if b.type == BlockType.TABLE]
    assert len(tables) == 1
    assert "Metric: Revenue | Value: $100M" in tables[0].text
    others = " ".join(b.text for b in parsed.blocks if b.type != BlockType.TABLE)
    assert "$100M" not in others and "Revenue" not in others
    assert "Employees accrue" in others  # surrounding prose is kept


def test_a_page_that_is_only_a_table_does_not_trigger_ocr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The OCR decision uses the whole page's text, tables included."""

    def _no_tesseract() -> str:
        raise RuntimeError("OCR must not run for a page with a text layer")

    monkeypatch.setattr(pdf_module.pytesseract, "get_tesseract_version", _no_tesseract)
    table = Table(
        [["Parameter", "Specification"], ["Retention", "Seven years"], ["Owner", "Finance team"]],
        style=[("GRID", (0, 0), (-1, -1), 1, colors.black)],
    )
    pdf = _build(tmp_path / "only_table.pdf", [table])

    parsed = PDFParser(ocr_char_threshold=25).parse(pdf)

    assert parsed.used_ocr is False
    assert [b.type for b in parsed.blocks] == [BlockType.TABLE]
