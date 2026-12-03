"""PDF parser limits: cooperative cancel, page caps and OCR only where it is needed (M5, M6)."""

import asyncio
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image as RLImage
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

from kb.domain.documents import ParseCancelledError
from kb.ingestion.parsers import pdf as pdf_module
from kb.ingestion.parsers.pdf import PDFParser
from kb.ingestion.pipeline import parse_document

_BODY = "Employees accrue twenty days of paid leave every calendar year and may carry some over."


def _text_pdf(path: Path, pages: int) -> Path:
    styles = getSampleStyleSheet()
    story: list[Any] = []
    for n in range(pages):
        story += [Paragraph(f"Page {n + 1} {_BODY}", styles["Normal"]), PageBreak()]
    SimpleDocTemplate(str(path), pagesize=letter).build(story[:-1])
    return path


def _image(tmp_path: Path, name: str = "img.png") -> str:
    path = tmp_path / name
    Image.new("RGB", (300, 300), "white").save(path)
    return str(path)


def _mixed_pdf(path: Path, tmp_path: Path, pages: list[str]) -> Path:
    """Build a PDF from page kinds: ``scan`` (big image), ``logo`` (small image), ``blank``."""
    story: list[Any] = []
    for kind in pages:
        if kind == "scan":
            story.append(RLImage(_image(tmp_path), width=450, height=400))
        elif kind == "logo":
            story.append(RLImage(_image(tmp_path), width=40, height=40))
        else:
            story.append(Spacer(1, 10))
        story.append(PageBreak())
    SimpleDocTemplate(str(path), pagesize=letter).build(story[:-1])
    return path


class _FakeTesseract:
    """Records OCR calls (image size per call) and returns one fixed line."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.sizes: list[tuple[int, int]] = []
        monkeypatch.setattr(pdf_module.pytesseract, "get_tesseract_version", lambda: "5.0")
        monkeypatch.setattr(pdf_module.pytesseract, "image_to_data", self._data)

    def _data(self, image: Image.Image, **_kw: Any) -> dict[str, list[object]]:
        self.sizes.append(image.size)
        return {
            "text": ["Scanned", "words"],
            "conf": [95, 95],
            "block_num": [1, 1],
            "par_num": [1, 1],
            "line_num": [1, 1],
            "height": [12, 12],
        }


# ---------------------------------------------------------------------------- M5: cancel and cap


def test_page_cap_stops_reading_and_reports_how_many_pages_were_indexed(tmp_path: Path) -> None:
    pdf = _text_pdf(tmp_path / "long.pdf", pages=5)

    parsed = PDFParser(ocr_char_threshold=5, max_pages=2).parse(pdf)

    assert (parsed.page_count, parsed.pages_ingested) == (5, 2)
    assert {b.page for b in parsed.blocks} == {1, 2}


def test_a_complete_parse_reports_every_page_ingested(tmp_path: Path) -> None:
    parsed = PDFParser(ocr_char_threshold=5).parse(_text_pdf(tmp_path / "ok.pdf", pages=3))

    assert (parsed.page_count, parsed.pages_ingested) == (3, 3)


def test_cancel_flag_set_before_parsing_raises_and_reads_no_page(tmp_path: Path) -> None:
    cancel = threading.Event()
    cancel.set()

    with pytest.raises(ParseCancelledError):
        PDFParser(ocr_char_threshold=5).parse(_text_pdf(tmp_path / "c.pdf", pages=3), cancel)


def test_cancel_flag_set_between_pages_stops_the_parse_early(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cancel = threading.Event()
    seen_pages: list[int] = []
    original = PDFParser._lines_with_sizes

    def spy(text_page: Any, fallback: Any, default_median: float) -> Any:
        seen_pages.append(1)
        if len(seen_pages) == 2:
            cancel.set()  # the caller gives up while page 2 is being processed
        return original(text_page, fallback, default_median)

    monkeypatch.setattr(PDFParser, "_lines_with_sizes", staticmethod(spy))

    with pytest.raises(ParseCancelledError):
        PDFParser(ocr_char_threshold=5).parse(_text_pdf(tmp_path / "c2.pdf", pages=6), cancel)

    assert len(seen_pages) == 2, "pages after the cancel must not be processed"


async def test_cancelling_parse_document_sets_the_flag_so_the_worker_thread_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An upload timeout cancels the await; the slow parser must see the flag and stop."""
    pdf = _text_pdf(tmp_path / "slow.pdf", pages=2)
    stopped = threading.Event()

    def slow_parse(self: PDFParser, path: Path, cancel: threading.Event | None = None) -> Any:
        assert cancel is not None
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if cancel.is_set():
                stopped.set()
                raise ParseCancelledError("stopped")
            time.sleep(0.02)
        raise AssertionError("cancel flag never reached the worker")

    monkeypatch.setattr(PDFParser, "parse", slow_parse)

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(parse_document(pdf), timeout=0.2)

    assert await asyncio.to_thread(stopped.wait, 2), "worker thread kept running after cancel"


# ---------------------------------------------------------------------------- M6: OCR load


def test_blank_pages_and_small_logos_are_not_ocrd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr = _FakeTesseract(monkeypatch)
    pdf = _mixed_pdf(tmp_path / "m.pdf", tmp_path, ["blank", "logo", "scan"])

    parsed = PDFParser(ocr_char_threshold=25).parse(pdf)

    assert len(ocr.sizes) == 1, "only the page with a large image should be OCR'd"
    assert [b.page for b in parsed.blocks] == [3]
    assert parsed.used_ocr is True


def test_ocr_page_cap_ends_the_document_there_and_reports_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr = _FakeTesseract(monkeypatch)
    pdf = _mixed_pdf(tmp_path / "s.pdf", tmp_path, ["scan"] * 4)

    parsed = PDFParser(ocr_char_threshold=25, ocr_max_pages=2).parse(pdf)

    assert len(ocr.sizes) == 2
    assert (parsed.page_count, parsed.pages_ingested) == (4, 2)
    assert {b.page for b in parsed.blocks} == {1, 2}


def test_ocr_resolution_is_configurable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ocr = _FakeTesseract(monkeypatch)
    pdf = _mixed_pdf(tmp_path / "d.pdf", tmp_path, ["scan"])

    PDFParser(ocr_char_threshold=25, ocr_dpi=100).parse(pdf)
    PDFParser(ocr_char_threshold=25, ocr_dpi=200).parse(pdf)

    low, high = ocr.sizes
    assert high[0] == pytest.approx(2 * low[0], abs=2)


def test_pages_that_need_no_ocr_do_not_use_the_tesseract_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr = _FakeTesseract(monkeypatch)
    pdf = _text_pdf(tmp_path / "t.pdf", pages=4)

    parsed = PDFParser(ocr_char_threshold=25, ocr_max_pages=0).parse(pdf)

    assert ocr.sizes == []
    assert parsed.pages_ingested == 4
