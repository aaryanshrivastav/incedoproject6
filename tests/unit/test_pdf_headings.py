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
            RLImage(str(scan), width=450, height=400),  # page 2: no text layer, big image -> OCR
            PageBreak(),
            Paragraph("Third Section", styles["Heading1"]),
            Paragraph(_BODY, styles["Normal"]),
        ],
    )
    monkeypatch.setattr(pdf_module.pytesseract, "get_tesseract_version", lambda: "5.0")
    monkeypatch.setattr(
        pdf_module.pytesseract,
        "image_to_data",
        lambda *_a, **_k: {
            "text": ["", "Scanned", "page", "text", "here."],
            "conf": [-1, 95, 95, 95, 95],
            "block_num": [1, 1, 1, 1, 1],
            "par_num": [1, 1, 1, 1, 1],
            "line_num": [0, 1, 1, 1, 1],
            "height": [0, 12, 12, 12, 12],
        },
    )

    parsed = PDFParser(ocr_char_threshold=25).parse(pdf)

    assert parsed.used_ocr is True
    headings = [(b.text, b.page) for b in parsed.blocks if b.type == BlockType.HEADING]
    assert headings == [("First Section", 1), ("Third Section", 3)]
    scanned = next(b for b in parsed.blocks if b.text == "Scanned page text here.")
    assert scanned.page == 2 and scanned.type == BlockType.PARAGRAPH


# ------------------------------------------------------------ bold lines and OCR line heights


def test_a_short_fully_bold_line_at_body_size_is_a_heading(tmp_path: Path) -> None:
    """Bold-only headings are found; long, punctuated or partly bold lines are not."""
    styles = getSampleStyleSheet()
    pdf = _build(
        tmp_path / "bold.pdf",
        [
            Paragraph("<b>Eligibility</b>", styles["Normal"]),
            Paragraph(_BODY, styles["Normal"]),
            Paragraph("<b>This bold sentence ends with a full stop.</b>", styles["Normal"]),
            Paragraph("A <b>partly</b> bold line stays a paragraph line here.", styles["Normal"]),
            Paragraph("<b>Carry Over</b>", styles["Normal"]),
            Paragraph(_BODY, styles["Normal"]),
        ],
    )

    parsed = PDFParser(ocr_char_threshold=5).parse(pdf)

    headings = [(b.text, b.level) for b in parsed.blocks if b.type == BlockType.HEADING]
    assert headings == [("Eligibility", 2), ("Carry Over", 2)]
    carry_body = parsed.blocks[-1]
    assert carry_body.section_path == ["Eligibility", "Carry Over"]


def _ocr_data(lines: list[tuple[str, int]]) -> dict[str, list[object]]:
    """Fake ``image_to_data`` output: one word per line, with the given box height."""
    return {
        "text": [text for text, _ in lines],
        "conf": [96] * len(lines),
        "block_num": [1] * len(lines),
        "par_num": [1] * len(lines),
        "line_num": list(range(1, len(lines) + 1)),
        "height": [height for _, height in lines],
    }


def test_ocr_lines_much_taller_than_the_page_median_become_headings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tesseract does not label titles; the line box height is the signal (1.25x rule)."""
    scan = tmp_path / "scan.png"
    Image.new("RGB", (400, 400), "white").save(scan)
    pdf = _build(tmp_path / "scan.pdf", [RLImage(str(scan), width=450, height=400)])
    monkeypatch.setattr(pdf_module.pytesseract, "get_tesseract_version", lambda: "5.0")
    monkeypatch.setattr(
        pdf_module.pytesseract,
        "image_to_data",
        lambda *_a, **_k: _ocr_data(
            [("Annual Report", 40), ("Body one", 12), ("Body two", 12), ("Body three", 12)]
        ),
    )

    parsed = PDFParser(ocr_char_threshold=25).parse(pdf)

    headings = [(b.text, b.level) for b in parsed.blocks if b.type == BlockType.HEADING]
    assert headings == [("Annual Report", 1)]
    assert parsed.blocks[1].section_path == ["Annual Report"]


@pytest.mark.requires_tesseract
def test_real_tesseract_finds_a_large_title_on_a_scanned_page(tmp_path: Path) -> None:
    """End to end with real Tesseract: a big title line over small body lines is a heading."""
    from PIL import ImageDraw, ImageFont

    img = Image.new("RGB", (1700, 2200), "white")
    draw = ImageDraw.Draw(img)
    draw.text((150, 150), "ANNUAL REPORT", fill="black", font=ImageFont.load_default(size=110))
    for i, text in enumerate(
        ["Revenue grew during the year", "Costs were held flat overall", "Staff numbers rose"]
    ):
        draw.text((150, 450 + i * 90), text, fill="black", font=ImageFont.load_default(size=44))
    scanned = tmp_path / "titled.pdf"
    img.save(str(scanned), "PDF", resolution=200.0)

    parsed = PDFParser(ocr_char_threshold=25).parse(scanned)

    headings = [b.text.upper() for b in parsed.blocks if b.type == BlockType.HEADING]
    assert headings[:1] == ["ANNUAL REPORT"]
