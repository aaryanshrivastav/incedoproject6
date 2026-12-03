"""Unit tests for the shared text decoder and its use by the CSV parser (audit E5, M4)."""

from pathlib import Path

from kb.ingestion.decode import decode_text
from kb.ingestion.parsers.tabular import CSVParser


def test_utf8_bom_is_stripped() -> None:
    """A UTF-8 byte-order mark never reaches the decoded text."""
    assert decode_text(b"\xef\xbb\xbfname,age\n") == "name,age\n"


def test_plain_utf8_is_decoded() -> None:
    """Ordinary UTF-8 (multi-byte characters included) decodes unchanged."""
    assert decode_text("café, naïve".encode()) == "café, naïve"


def test_cp1252_is_used_when_utf8_fails() -> None:
    """Bytes that are invalid UTF-8 but valid cp1252 decode as cp1252 (é and curly quotes)."""
    assert decode_text(b"caf\xe9") == "café"
    assert decode_text(b"\x93hi\x94") == "“hi”"


def test_undefined_cp1252_byte_falls_back_to_latin1_without_raising() -> None:
    """0x81 is undefined in cp1252; the latin-1 fallback decodes it instead of failing."""
    assert decode_text(b"\x81") == "\x81"


def test_csv_quoted_newline_stays_in_one_cell(tmp_path: Path) -> None:
    """A quoted cell containing a newline is one row with one cell (audit M4)."""
    path = tmp_path / "notes.csv"
    path.write_text('name,notes\nAda,"line one\nline two"\nBob,short\n', encoding="utf-8")

    table = CSVParser().parse(path).blocks[0].table
    assert table is not None
    assert len(table.rows) == 2
    assert table.rows[0][0] == "Ada"
    assert "line one" in table.rows[0][1] and "line two" in table.rows[0][1]
    assert table.rows[1] == ["Bob", "short"]


def test_csv_with_bom_has_clean_first_header(tmp_path: Path) -> None:
    """The first CSV header cell has no BOM character in it (audit M4)."""
    path = tmp_path / "people.csv"
    path.write_bytes("﻿name,age\nAda,36\n".encode())

    parsed = CSVParser().parse(path)

    table = parsed.blocks[0].table
    assert table is not None
    assert table.header == ["name", "age"]
