"""DOCX parser: merged cells, headers/footers, text boxes and the Title style (audit M6)."""

from pathlib import Path

from docx import Document
from docx.oxml import parse_xml

from kb.domain.documents import BlockType, ParsedDocument
from kb.ingestion.parsers.docx import DOCXParser

_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_MC = "http://schemas.openxmlformats.org/markup-compatibility/2006"


def _save_and_parse(doc: object, tmp_path: Path) -> ParsedDocument:
    path = tmp_path / "t.docx"
    doc.save(str(path))  # type: ignore[attr-defined]
    return DOCXParser().parse(path)


def test_horizontally_and_vertically_merged_cells_are_not_repeated(tmp_path: Path) -> None:
    doc = Document()
    table = doc.add_table(rows=3, cols=3)
    for i, h in enumerate(["Region", "Q1", "Q2"]):
        table.cell(0, i).text = h
    table.cell(1, 0).text = "EMEA"
    table.cell(1, 0).merge(table.cell(2, 0))  # vertical merge
    table.cell(1, 1).text = "10"
    table.cell(1, 2).text = "20"
    table.cell(2, 1).text = "30"
    table.cell(2, 2).text = "40"
    wide = doc.add_table(rows=2, cols=3)
    wide.cell(0, 0).text = "Summary"
    wide.cell(0, 0).merge(wide.cell(0, 2))  # horizontal merge in the header row
    wide.cell(1, 0).text = "a"
    wide.cell(1, 1).text = "b"
    wide.cell(1, 2).text = "c"

    parsed = _save_and_parse(doc, tmp_path)

    first, second = [b for b in parsed.blocks if b.type == BlockType.TABLE]
    assert first.text.count("EMEA") == 1
    assert first.table is not None and first.table.rows == [
        ["EMEA", "10", "20"],
        ["", "30", "40"],
    ]
    assert second.text.count("Summary") == 1  # once, as the first column label
    assert second.table is not None and second.table.header == ["Summary", "", ""]


def test_headers_and_footers_are_kept_once_and_page_numbers_dropped(tmp_path: Path) -> None:
    doc = Document()
    doc.add_paragraph("Body text")
    section = doc.sections[0]
    section.header.paragraphs[0].text = "ACME Confidential"
    section.footer.paragraphs[0].text = "Page 3 of 10"
    doc.add_section()  # second section is linked to the first: no duplicate header text

    parsed = _save_and_parse(doc, tmp_path)

    texts = [b.text for b in parsed.blocks]
    assert texts == ["Body text", "ACME Confidential"]


def test_title_style_becomes_the_document_title_without_changing_sections(
    tmp_path: Path,
) -> None:
    doc = Document()
    doc.add_paragraph("Employee Handbook", style="Title")
    doc.add_heading("Leave", level=1)
    doc.add_paragraph("20 days.")

    parsed = _save_and_parse(doc, tmp_path)

    assert parsed.title == "Employee Handbook"
    title_block = parsed.blocks[0]
    assert title_block.type == BlockType.HEADING and title_block.level == 0
    assert title_block.section_path == []
    body = next(b for b in parsed.blocks if b.text == "20 days.")
    assert body.section_path == ["Leave"]  # the title is not a section


def _add_textbox(paragraph: object, text: str, *, with_fallback: bool = True) -> None:
    box = f'<w:txbxContent xmlns:w="{_W}"><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:txbxContent>'
    fallback = f"<mc:Fallback>{box}</mc:Fallback>" if with_fallback else ""
    xml = (
        f'<w:r xmlns:w="{_W}" xmlns:mc="{_MC}"><mc:AlternateContent>'
        f"<mc:Choice>{box}</mc:Choice>{fallback}</mc:AlternateContent></w:r>"
    )
    paragraph._p.append(parse_xml(xml))  # type: ignore[attr-defined]


def test_text_box_text_is_extracted_once_even_with_a_fallback_copy(tmp_path: Path) -> None:
    doc = Document()
    doc.add_heading("Notes", level=1)
    anchor = doc.add_paragraph("Anchor text")
    _add_textbox(anchor, "Boxed warning")
    only_box = doc.add_paragraph()
    _add_textbox(only_box, "Second box", with_fallback=False)

    parsed = _save_and_parse(doc, tmp_path)

    texts = [b.text for b in parsed.blocks]
    assert texts.count("Boxed warning") == 1
    assert texts == ["Notes", "Anchor text", "Boxed warning", "Second box"]
    assert parsed.blocks[2].section_path == ["Notes"]
