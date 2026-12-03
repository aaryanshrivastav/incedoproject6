"""DOCX parser using python-docx with body element order preservation."""

import re
from pathlib import Path

from docx import Document
from docx.document import Document as DocumentObject
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table, _Cell
from docx.text.paragraph import Paragraph

from kb.domain.documents import (
    Block,
    BlockType,
    FailureReason,
    ParsedDocument,
    ParseError,
    TableData,
)
from kb.ingestion.normalize import normalize_text
from kb.ingestion.tables import serialize_table

# Page furniture such as "3", "Page 3" or "Page 3 of 10" is not content.
_PAGE_NUMBER_RE = re.compile(r"^(page\s*)?\d+(\s*(of|/)\s*\d+)?$", re.IGNORECASE)

_OUTERMOST_TEXTBOXES = (
    ".//*[local-name()='txbxContent']"
    "[not(ancestor::*[local-name()='txbxContent'])]"
    "[not(ancestor::*[local-name()='Fallback'])]"
)


def _row_texts(row_cells: list[_Cell], seen: set[object]) -> list[str]:
    """Cell texts for one row; a merged cell's text appears once, its other slots are empty.

    python-docx returns the same cell for every grid slot a merged cell spans (across columns
    and down rows), so reading ``cell.text`` per slot repeats the text.
    """
    texts: list[str] = []
    for cell in row_cells:
        if cell._tc in seen:
            texts.append("")
        else:
            seen.add(cell._tc)
            texts.append(normalize_text(cell.text))
    return texts


def _textbox_paragraphs(paragraph_element: CT_P, doc: DocumentObject) -> list[str]:
    """Text of text boxes anchored in a paragraph (python-docx's ``text`` skips them).

    Word writes each text box twice (``mc:Choice`` and a ``mc:Fallback`` copy), so only the
    non-fallback one is read, and only the outermost box when boxes are nested.
    """
    texts: list[str] = []
    for box in paragraph_element.xpath(_OUTERMOST_TEXTBOXES):
        for p_el in box.xpath(".//*[local-name()='p']"):
            text = normalize_text(Paragraph(p_el, doc).text)
            if text:
                texts.append(text)
    return texts


def _header_footer_texts(doc: DocumentObject) -> list[str]:
    """Distinct header and footer paragraphs across all sections, minus page numbers."""
    seen: dict[str, None] = {}
    for section in doc.sections:
        parts = (
            section.header,
            section.footer,
            section.first_page_header,
            section.first_page_footer,
            section.even_page_header,
            section.even_page_footer,
        )
        for part in parts:
            if part.is_linked_to_previous:
                continue
            for para in part.paragraphs:
                text = normalize_text(para.text)
                if text and not _PAGE_NUMBER_RE.match(text):
                    seen.setdefault(text, None)
    return list(seen)


class DOCXParser:
    """Parser for Microsoft Word (.docx) documents."""

    @staticmethod
    def _add_textboxes(
        blocks: list[Block], heading_stack: list[tuple[int, str]], texts: list[str]
    ) -> None:
        """Append text-box paragraphs under the current section."""
        section_path = [title for _, title in heading_stack]
        for text in texts:
            blocks.append(Block(type=BlockType.PARAGRAPH, text=text, section_path=section_path))

    def parse(self, path: Path) -> ParsedDocument:
        """Parse a .docx document into a ParsedDocument."""
        if not path.exists():
            raise ParseError(FailureReason.CORRUPT, f"File not found: {path}")

        try:
            with open(path, "rb") as f:
                magic = f.read(4)
                if magic != b"PK\x03\x04":
                    raise ParseError(
                        FailureReason.CORRUPT,
                        "File is not a valid DOCX archive (invalid magic bytes)",
                    )
        except OSError as e:
            raise ParseError(FailureReason.CORRUPT, f"Unable to read file: {e}") from e

        try:
            doc = Document(str(path))
        except Exception as e:
            raise ParseError(
                FailureReason.CORRUPT, f"Corrupted or invalid DOCX document: {e}"
            ) from e

        blocks: list[Block] = []
        heading_stack: list[tuple[int, str]] = []
        inferred_title: str | None = None
        title_from_style: str | None = None

        # Iterate all body elements in document order
        for child in doc.element.body:
            if isinstance(child, CT_P):
                p = Paragraph(child, doc)
                text = normalize_text(p.text)
                textbox_texts = _textbox_paragraphs(child, doc)
                if not text:
                    self._add_textboxes(blocks, heading_stack, textbox_texts)
                    continue

                style_name = p.style.name if p.style else ""
                style_lower = style_name.lower()

                # The "Title" style is the document title: a level-0 heading that is not a
                # section, so it never becomes part of section paths (chunk grouping unchanged).
                if style_lower == "title":
                    if title_from_style is None:
                        title_from_style = text
                    blocks.append(Block(type=BlockType.HEADING, text=text, level=0))
                # Check for heading
                elif style_lower.startswith("heading"):
                    level = 1
                    try:
                        level = int(style_name.split()[-1])
                    except (ValueError, IndexError):
                        level = 1

                    if inferred_title is None and level == 1:
                        inferred_title = text

                    # Update heading stack based on level
                    while heading_stack and heading_stack[-1][0] >= level:
                        heading_stack.pop()
                    heading_stack.append((level, text))
                    section_path = [title for _, title in heading_stack]

                    blocks.append(
                        Block(
                            type=BlockType.HEADING,
                            text=text,
                            level=level,
                            section_path=section_path,
                        )
                    )
                elif "list" in style_lower or "bullet" in style_lower:
                    section_path = [title for _, title in heading_stack]
                    blocks.append(
                        Block(
                            type=BlockType.LIST_ITEM,
                            text=text,
                            section_path=section_path,
                        )
                    )
                else:
                    section_path = [title for _, title in heading_stack]
                    blocks.append(
                        Block(
                            type=BlockType.PARAGRAPH,
                            text=text,
                            section_path=section_path,
                        )
                    )
                self._add_textboxes(blocks, heading_stack, textbox_texts)

            elif isinstance(child, CT_Tbl):
                tbl = Table(child, doc)
                raw_rows: list[list[str]] = []
                seen_cells: set[object] = set()
                for row in tbl.rows:
                    row_cells = _row_texts(list(row.cells), seen_cells)
                    if any(cell for cell in row_cells):
                        raw_rows.append(row_cells)

                if not raw_rows:
                    continue

                headers = raw_rows[0]
                data_rows = raw_rows[1:] if len(raw_rows) > 1 else []

                # Serialize table into self-describing text
                table_text = serialize_table(headers, data_rows)
                section_path = [title for _, title in heading_stack]

                table_data = TableData(
                    name=None,
                    header=headers,
                    rows=data_rows,
                )

                blocks.append(
                    Block(
                        type=BlockType.TABLE,
                        text=table_text,
                        section_path=section_path,
                        table=table_data,
                    )
                )

        # Headers and footers repeat on every page; keep each distinct line once, at the end.
        for text in _header_footer_texts(doc):
            blocks.append(Block(type=BlockType.PARAGRAPH, text=text))

        if not blocks:
            raise ParseError(FailureReason.EMPTY, "DOCX document contains no content")

        doc_title = title_from_style or inferred_title or path.stem

        return ParsedDocument(
            title=doc_title,
            blocks=blocks,
            page_count=1,
            used_ocr=False,
            metadata={"source_file": path.name, "format": "docx"},
        )
