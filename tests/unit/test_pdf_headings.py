"""PDF heading detection by line font size, and per-page OCR tracking (audit H5)."""

from pathlib import Path

import pytest
from PIL import Image
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image as RLImage
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate

from kb.domain.documents import BlockType
from kb.ingestion.parsers import pdf as pdf_module
from kb.ingestion.parsers.pdf import PDFParser

_BODY = "Employees accrue twenty days of paid leave every calendar year and may carry some over."


def _build(path: Path, elements: list[object]) -> Path:
    SimpleDocTemplate(str(path), pagesize=letter).build(elements)
    return path


def test_heading_is_found_even_when_its_words_repeat_in_body_text(tmp_path: Path) -> None:
    """Body lines containing the heading's words must not hide the heading."""
    styles = getSampleStyleSheet()
    pdf = _build(
        tmp_path / "h.pdf",
        [
            Paragraph("Leave Policy", styles["Heading1"]),
            Paragraph("The Leave Policy applies to all staff. Leave is paid.", styles["Normal"]),
            Paragraph(
                "Leave Policy exceptions need approval. Policy changes yearly.", styles["Normal"]
            ),
            Paragraph("Travel Policy", styles["Heading1"]),
            Paragraph(
                "The Travel Policy covers flights; the Leave Policy covers days.", styles["Normal"]
            ),
        ],
    )

    parsed = PDFParser(ocr_char_threshold=5).parse(pdf)

    headings = [b.text for b in parsed.blocks if b.type == BlockType.HEADING]
    assert headings == ["Leave Policy", "Travel Policy"]
    travel_body = next(b for b in parsed.blocks if b.text.startswith("The Travel Policy covers"))
    assert travel_body.section_path == ["Travel Policy"]


def test_one_ocr_page_does_not_switch_off_heading_detection_for_later_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scan = tmp_path / "scan.png"
    Image.new("RGB", (600, 300), "white").save(scan)
    styles = getSampleStyleSheet()
    pdf = _build(
        tmp_path / "mixed.pdf",
        [
            Paragraph("First Section", styles["Heading1"]),
            Paragraph(_BODY, styles["Normal"]),
            PageBreak(),
            RLImage(str(scan), width=400, height=200),  # page 2: no text layer -> OCR
            PageBreak(),
            Paragraph("Third Section", styles["Heading1"]),
            Paragraph(_BODY, styles["Normal"]),
        ],
    )
    monkeypatch.setattr(pdf_module.pytesseract, "get_tesseract_version", lambda: "5.0")
    monkeypatch.setattr(
        pdf_module.pytesseract, "image_to_string", lambda *_a, **_k: "Scanned page text here."
    )

    parsed = PDFParser(ocr_char_threshold=25).parse(pdf)

    assert parsed.used_ocr is True
    headings = [(b.text, b.page) for b in parsed.blocks if b.type == BlockType.HEADING]
    assert headings == [("First Section", 1), ("Third Section", 3)]
    scanned = next(b for b in parsed.blocks if b.text == "Scanned page text here.")
    assert scanned.page == 2 and scanned.type == BlockType.PARAGRAPH
