"""PDF parser using pdfplumber with OCR fallback for scanned pages."""

import statistics
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pdfplumber
import pytesseract

from kb.config import get_settings
from kb.domain.documents import (
    Block,
    BlockType,
    FailureReason,
    ParseCancelledError,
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


@dataclass(frozen=True)
class _Line:
    """One text line with what is known about its look: ``size`` (font size in points for a
    text layer, box height in pixels for OCR) and whether every visible glyph is bold."""

    text: str
    size: float | None = None
    bold: bool = False


def _heading_level(line: str, size: float | None, median: float, bold: bool) -> int | None:
    """Return 1 or 2 when ``line`` looks like a heading, else None.

    A heading is a short line without closing punctuation that is either clearly larger than
    the page's body text (1.25x the median, level 1 from 1.45x) or fully bold at body size
    (level 2). The same size rule serves text layers (font size) and OCR (line height).
    """
    if len(line) > 80 or line.endswith((".", ",", ";", ":")):
        return None
    if size is not None and size >= 1.25 * median:
        return 1 if size >= 1.45 * median else 2
    if bold:
        return 2
    return None


def _is_bold(char: dict[str, Any]) -> bool:
    return "bold" in str(char.get("fontname", "")).lower()


class PDFParser:
    """Parser for PDF documents extracting text, headings, tables, and handling OCR fallback."""

    def __init__(
        self,
        ocr_char_threshold: int | None = None,
        ocr_lang: str | None = None,
        ocr_dpi: int | None = None,
        ocr_max_pages: int | None = None,
        max_pages: int | None = None,
        ocr_min_image_coverage: float | None = None,
    ) -> None:
        try:
            settings = get_settings()
            defaults: dict[str, Any] = {
                "threshold": settings.OCR_CHAR_THRESHOLD,
                "lang": settings.OCR_LANG,
                "dpi": settings.OCR_DPI,
                "ocr_max_pages": settings.OCR_MAX_PAGES,
                "max_pages": settings.PDF_MAX_PAGES,
                "coverage": settings.OCR_MIN_IMAGE_COVERAGE,
            }
        except Exception:
            defaults = {
                "threshold": 25,
                "lang": "eng",
                "dpi": 300,
                "ocr_max_pages": 40,
                "max_pages": 300,
                "coverage": 0.3,
            }

        self.ocr_char_threshold = (
            ocr_char_threshold if ocr_char_threshold is not None else defaults["threshold"]
        )
        self.ocr_lang = ocr_lang if ocr_lang is not None else defaults["lang"]
        self.ocr_dpi = ocr_dpi if ocr_dpi is not None else defaults["dpi"]
        self.ocr_max_pages = (
            ocr_max_pages if ocr_max_pages is not None else defaults["ocr_max_pages"]
        )
        self.max_pages = max_pages if max_pages is not None else defaults["max_pages"]
        self.ocr_min_image_coverage = (
            ocr_min_image_coverage if ocr_min_image_coverage is not None else defaults["coverage"]
        )

    @staticmethod
    def _image_coverage(page: Any) -> float:
        """Fraction of the page area covered by embedded images (0 when none or unknown)."""
        try:
            page_area = float(page.width) * float(page.height)
            covered = sum(
                max(0.0, float(i["x1"]) - float(i["x0"]))
                * max(0.0, float(i["bottom"]) - float(i["top"]))
                for i in page.images
            )
        except Exception:
            return 0.0
        return min(1.0, covered / page_area) if page_area > 0 else 0.0

    def _ocr_lines(self, page: Any, page_idx: int) -> list[_Line]:
        """OCR one page and return its lines with their box heights (used for headings).

        ``image_to_data`` is used instead of ``image_to_string`` because Tesseract does not
        label titles, but each line's box height reveals them (audit M6).
        """
        try:
            image = page.to_image(resolution=self.ocr_dpi).original
            data = pytesseract.image_to_data(
                image, lang=self.ocr_lang, output_type=pytesseract.Output.DICT
            )
        except Exception as e:
            raise ParseError(
                FailureReason.PARSE_ERROR, f"OCR processing failed on page {page_idx}: {e}"
            ) from e
        grouped: dict[tuple[int, int, int], list[tuple[str, float]]] = {}
        for i, word in enumerate(data["text"]):
            text = str(word).strip()
            if not text or float(data["conf"][i]) < 0:
                continue
            key = (int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i]))
            grouped.setdefault(key, []).append((text, float(data["height"][i])))
        return [
            _Line(" ".join(w for w, _ in words), max(h for _, h in words))
            for _, words in sorted(grouped.items())
        ]

    @staticmethod
    def _lines_with_sizes(
        text_page: Any,
        fallback: list[_Line],
        default_median: float,
    ) -> tuple[list[_Line], float]:
        """Return the page's text lines with each line's mean font size and boldness, plus the
        page median size.

        Sizes are read from the characters of each line, so a heading is judged by its own
        glyphs. (It used to be matched by looking up every page word that was a substring of the
        line, which let body-text repeats of a heading's words drag its size down.) A line is
        bold when every non-space glyph is in a bold font. Falls back to the plain lines, with
        no sizes, if pdfplumber cannot provide them.
        """
        try:
            raw_lines = text_page.extract_text_lines(return_chars=True, strip=True)
            all_sizes = [float(c["size"]) for c in text_page.chars if c.get("size")]
        except Exception:
            return fallback, default_median
        lines: list[_Line] = []
        for raw in raw_lines:
            chars = raw.get("chars", [])
            sizes = [float(c["size"]) for c in chars if c.get("size")]
            visible = [c for c in chars if not str(c.get("text", " ")).isspace()]
            lines.append(
                _Line(
                    str(raw["text"]),
                    statistics.mean(sizes) if sizes else None,
                    bool(visible) and all(_is_bold(c) for c in visible),
                )
            )
        median = statistics.median(all_sizes) if all_sizes else default_median
        return lines, median

    def parse(self, path: Path, cancel: threading.Event | None = None) -> ParsedDocument:
        """Parse a PDF file into a ParsedDocument.

        ``cancel`` is a cooperative stop flag, checked before each page: when the caller gives
        up (an upload timeout) the worker thread stops instead of grinding on (audit M5) and
        ``ParseCancelledError`` is raised. At most ``max_pages`` pages are read and at most
        ``ocr_max_pages`` are OCR'd; reaching either cap ends the document there, and the result
        reports how many pages were indexed (``pages_ingested`` against ``page_count``).
        """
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

            pages_done = 0
            ocr_pages = 0
            tesseract_checked = False

            for page_idx, page in enumerate(pages, start=1):
                if cancel is not None and cancel.is_set():
                    raise ParseCancelledError("PDF parsing was cancelled")
                if page_idx > self.max_pages:
                    break
                raw_text = page.extract_text() or ""
                cleaned_page_text = raw_text.strip()
                # OCR only pages that need it: a thin text layer AND a large image. A page that
                # is blank, or has only a small image such as a logo, is not worth the time.
                needs_ocr = (
                    len(cleaned_page_text) < self.ocr_char_threshold
                    and self._image_coverage(page) >= self.ocr_min_image_coverage
                )
                if needs_ocr and ocr_pages >= self.ocr_max_pages:
                    break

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

                ocr_lines: list[_Line] = []
                if needs_ocr:
                    if not tesseract_checked:
                        try:
                            pytesseract.get_tesseract_version()
                        except Exception as e:
                            raise ParseError(
                                FailureReason.PARSE_ERROR,
                                f"Tesseract OCR binary not available or failed: {e}",
                            ) from e
                        tesseract_checked = True
                    ocr_pages += 1
                    ocr_lines = self._ocr_lines(page, page_idx)
                    if ocr_lines:
                        cleaned_page_text = "\n".join(line.text for line in ocr_lines)
                        page_used_ocr = True
                        used_ocr = True

                # Per-line font sizes come from the text layer, so they exist only on pages that
                # were not OCR'd. OCR is tracked per page: one scanned page must not switch off
                # heading detection for the rest of the document (audit H5).
                page_lines: list[_Line] = [_Line(t) for t in cleaned_page_text.split("\n")]
                median_font_size = 10.0
                if page_used_ocr:
                    # OCR lines carry box heights, which play the role of font sizes.
                    page_lines = ocr_lines
                    median_font_size = statistics.median(
                        line.size for line in ocr_lines if line.size is not None
                    )
                else:
                    page_lines, median_font_size = self._lines_with_sizes(
                        text_page, page_lines, median_font_size
                    )

                # Process text lines
                if cleaned_page_text:
                    for page_line in page_lines:
                        line = page_line.text.strip()
                        normalized_line = normalize_text(line)
                        if not normalized_line:
                            continue

                        heading_level = _heading_level(
                            line, page_line.size, median_font_size, page_line.bold
                        )
                        is_heading = heading_level is not None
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

                pages_done = page_idx

            if not blocks:
                raise ParseError(
                    FailureReason.EMPTY, "PDF contains no extractable content or blocks"
                )

            doc_title = inferred_title or path.stem

            return ParsedDocument(
                title=doc_title,
                blocks=blocks,
                page_count=page_count,
                pages_ingested=pages_done,
                used_ocr=used_ocr,
                metadata={"source_file": path.name, "format": "pdf"},
            )
