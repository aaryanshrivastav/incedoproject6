"""Parsing must not block the event loop (audit H7)."""

import asyncio
import threading
import time
from pathlib import Path

import pytest

import kb.ingestion.pipeline as pipeline_module
from kb.domain.documents import FailureReason, ParsedDocument, ParseError


def _doc() -> ParsedDocument:
    return ParsedDocument(title="t", blocks=[], page_count=1, used_ocr=False, metadata={})


@pytest.mark.asyncio
async def test_parse_runs_in_a_worker_thread_and_keeps_the_loop_responsive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """While a slow parse runs, other coroutines keep getting scheduled."""
    seen: dict[str, int] = {}

    class _SlowParser:
        def parse(self, path: Path) -> ParsedDocument:
            seen["thread"] = threading.get_ident()
            time.sleep(0.3)  # stands in for pdfplumber / OCR
            return _doc()

    monkeypatch.setattr(pipeline_module, "get_parser", lambda _path: _SlowParser())

    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    ticker_task = asyncio.create_task(ticker())
    try:
        parsed = await pipeline_module.parse_document(tmp_path / "slow.pdf")
    finally:
        ticker_task.cancel()

    assert parsed.title == "t"
    assert seen["thread"] != threading.get_ident(), "parse must not run on the event loop"
    # A blocking parse would allow about one tick; a threaded one allows many more.
    assert ticks >= 5, f"event loop was blocked during parse (ticks={ticks})"


@pytest.mark.asyncio
async def test_parse_errors_propagate_unchanged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """ParseError from the parser reaches the caller with its reason intact."""

    class _BadParser:
        def parse(self, path: Path) -> ParsedDocument:
            raise ParseError(FailureReason.CORRUPT, "broken file")

    monkeypatch.setattr(pipeline_module, "get_parser", lambda _path: _BadParser())

    with pytest.raises(ParseError) as exc_info:
        await pipeline_module.parse_document(tmp_path / "bad.pdf")
    assert exc_info.value.reason == FailureReason.CORRUPT
