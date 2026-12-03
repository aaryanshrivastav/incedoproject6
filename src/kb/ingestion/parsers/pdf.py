"""PDF parser using pdfplumber with OCR fallback for scanned pages."""

import statistics
from pathlib import Path
from typing import Any

import pdfplumber
import pytesseract

from kb.config import get_settings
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


def _inside_any(obj: dict[str, Any], boxes: list[tuple[float, float, float, float]]) -> bool:
    """True when a character's centre lies inside one of the boxes."""
    cx = (float(obj["x0"]) + float(obj["x1"])) / 2
    cy = (float(obj["top"]) + float(obj["bottom"])) / 2
    return any(x0 <= cx <= x1 and top <= cy <= bottom for x0, top, x1, bottom in boxes)


class PDFParser:
    """Parser for PDF documents extracting text, headings, tables, and handling OCR fallback."""

    def __init__(
        self,
        ocr_char_threshold: int | None = None,
        ocr_lang: str | None = None,
    ) -> None:
        try:
            settings = get_settings()
            default_threshold = settings.OCR_CHAR_THRESHOLD
            default_lang = settings.OCR_LANG
        except Exception:
            default_threshold = 25
            default_lang = "eng"

        self.ocr_char_threshold = (
            ocr_char_threshold if ocr_char_threshold is not None else default_threshold
        )
        self.ocr_lang = ocr_lang if ocr_lang is not None else default_lang

    @staticmethod
    def _lines_with_sizes(
        text_page: Any,
        fallback: list[tuple[str, float | None]],
        default_median: float,
    ) -> tuple[list[tuple[str, float | None]], float]:
        """Return the page's text lines with each line's mean font size, and the page median.

        Sizes are read from the characters of each line, so a heading is judged by its own
        glyphs. (It used to be matched by looking up every page word that was a substring of the
        line, which let body-text repeats of a heading's words drag its size down.) Falls back to
        the plain lines, with no sizes, if pdfplumber cannot provide them.
        """
        try:
            raw_lines = text_page.extract_text_lines(return_chars=True, strip=True)
            all_sizes = [float(c["size"]) for c in text_page.chars if c.get("size")]
        except Exception:
            return fallback, default_median
        lines: list[tuple[str, float | None]] = []
        for raw in raw_lines:
            sizes = [float(c["size"]) for c in raw.get("chars", []) if c.get("size")]
            lines.append((str(raw["text"]), statistics.mean(sizes) if sizes else None))
        median = statistics.median(all_sizes) if all_sizes else default_median
        return lines, median

    def parse(self, path: Path) -> ParsedDocument:
        """Parse a PDF file into a ParsedDocument."""
        if not path.exists():
            raise ParseError(FailureReason.CORRUPT, f"File not found: {path}")

        try:
            with open(path, "rb") as f:
                header = f.read(5)
                if header != b"%PDF-":
                    raise ParseError(
                        FailureReason.CORRUPT, "File is not a valid PDF (invalid magic bytes)"
                    )
        except OSError as e:
            raise ParseError(FailureReason.CORRUPT, f"Unable to read file: {e}") from e

        try:
            pdf = pdfplumber.open(path)
        except Exception as e:
            err_msg = str(e).lower()
            if "password" in err_msg or "encrypt" in err_msg:
                raise ParseError(FailureReason.ENCRYPTED, f"PDF is password-protected: {e}") from e
            raise ParseError(FailureReason.CORRUPT, f"Corrupted PDF file: {e}") from e

        with pdf:
            # Check for encryption
            try:
                # Access pages to trigger decryption check
                pages = pdf.pages
                page_count = len(pages)
            except Exception as e:
                err_msg = str(e).lower()
                if "password" in err_msg or "encrypt" in err_msg:
                    raise ParseError(
                        FailureReason.ENCRYPTED, f"PDF is password-protected: {e}"
                    ) from e
                raise ParseError(FailureReason.CORRUPT, f"Error reading PDF pages: {e}") from e

            if page_count == 0:
                raise ParseError(FailureReason.EMPTY, "PDF has no pages")

            blocks: list[Block] = []
            used_ocr = False
            active_section_path: list[str] = []
            inferred_title: str | None = None

            for page_idx, page in enumerate(pages, start=1):
                raw_text = page.extract_text() or ""
                cleaned_page_text = raw_text.strip()
                # Decide on OCR from the whole page's text, tables included.
                needs_ocr = len(cleaned_page_text) < self.ocr_char_threshold

                # Extract ruled tables only. The "text" strategy used to be a fallback, but it
                # treats any aligned prose as a table and duplicated the page's text (audit H4).
                page_tables: list[list[list[str | None]]] = []
                text_page: Any = page
                try:
                    found = page.find_tables()
                    page_tables = [t.extract() for t in found]
                    boxes = [
                        (float(t.bbox[0]), float(t.bbox[1]), float(t.bbox[2]), float(t.bbox[3]))
                        for t in found
                    ]
                    if boxes:
                        # Body text excludes the table area: the table is its own block.
                        def _outside(
                            obj: dict[str, Any],
                            boxes: list[tuple[float, float, float, float]] = boxes,
                        ) -> bool:
                            return not _inside_any(obj, boxes)

                        text_page = page.filter(_outside)
                        if not needs_ocr:
                            cleaned_page_text = (text_page.extract_text() or "").strip()
                except Exception:
                    page_tables = []
                    text_page = page

                page_used_ocr = False

                # Trigger OCR fallback if extracted text is below threshold
                if needs_ocr:
                    try:
                        # Verify tesseract is available
                        pytesseract.get_tesseract_version()
                    except Exception as e:
                        raise ParseError(
                            FailureReason.PARSE_ERROR,
                            f"Tesseract OCR binary not available or failed: {e}",
                        ) from e

                    try:
                        # Render page at 300 DPI for OCR
                        page_image = page.to_image(resolution=300).original
                        ocr_text = pytesseract.image_to_string(page_image, lang=self.ocr_lang)
                        if ocr_text.strip():
                            cleaned_page_text = ocr_text.strip()
                            page_used_ocr = True
                            used_ocr = True
                    except Exception as e:
                        raise ParseError(
                            FailureReason.PARSE_ERROR,
                            f"OCR processing failed on page {page_idx}: {e}",
                        ) from e

                # Per-line font sizes come from the text layer, so they exist only on pages that
                # were not OCR'd. OCR is tracked per page: one scanned page must not switch off
                # heading detection for the rest of the document (audit H5).
                page_lines: list[tuple[str, float | None]] = [
                    (line, None) for line in cleaned_page_text.split("\n")
                ]
                median_font_size = 10.0
                if not page_used_ocr:
                    page_lines, median_font_size = self._lines_with_sizes(
                        text_page, page_lines, median_font_size
                    )

                # Process text lines
                if cleaned_page_text:
                    for line_raw, line_size in page_lines:
                        line = line_raw.strip()
                        normalized_line = normalize_text(line)
                        if not normalized_line:
                            continue

                        # A heading is a short line without closing punctuation whose font is
                        # clearly larger than the page's body text.
                        is_heading = False
                        heading_level = 1

                        if line_size is not None and (
                            line_size >= 1.25 * median_font_size
                            and len(line) <= 80
                            and not line.endswith((".", ",", ";", ":"))
                        ):
                            is_heading = True
                            heading_level = 1 if line_size >= 1.45 * median_font_size else 2

                        if is_heading:
                            if inferred_title is None:
                                inferred_title = normalized_line

                            # Maintain heading hierarchy
                            if heading_level == 1:
                                active_section_path = [normalized_line]
                            elif len(active_section_path) >= 1:
                                active_section_path = [active_section_path[0], normalized_line]
                            else:
                                active_section_path = [normalized_line]

                            blocks.append(
                                Block(
                                    type=BlockType.HEADING,
                                    text=normalized_line,
                                    level=heading_level,
                                    page=page_idx,
                                    section_path=list(active_section_path),
                                )
                            )
                        else:
                            blocks.append(
                                Block(
                                    type=BlockType.PARAGRAPH,
                                    text=normalized_line,
                                    page=page_idx,
                                    section_path=list(active_section_path),
                                )
                            )

                # Process tables on page
                for table_idx, raw_table in enumerate(page_tables, start=1):
                    if not raw_table or len(raw_table) == 0:
                        continue

                    # Filter out completely empty rows
                    cleaned_rows: list[list[str]] = [
                        [normalize_text(cell or "") for cell in row]
                        for row in raw_table
                        if any(cell and str(cell).strip() for cell in row)
                    ]

                    if not cleaned_rows:
                        continue

                    headers = cleaned_rows[0]
                    data_rows = cleaned_rows[1:] if len(cleaned_rows) > 1 else []

                    # Serialize table into self-describing text
                    table_text = serialize_table(headers, data_rows)

                    table_data = TableData(
                        name=f"Table {table_idx} (Page {page_idx})",
                        header=headers,
                        rows=data_rows,
                    )

                    blocks.append(
                        Block(
                            type=BlockType.TABLE,
                            text=table_text,
                            page=page_idx,
                            section_path=list(active_section_path),
                            table=table_data,
                        )
                    )

            if not blocks:
                raise ParseError(
                    FailureReason.EMPTY, "PDF contains no extractable content or blocks"
                )

            doc_title = inferred_title or path.stem

            return ParsedDocument(
                title=doc_title,
                blocks=blocks,
                page_count=page_count,
                used_ocr=used_ocr,
                metadata={"source_file": path.name, "format": "pdf"},
            )
