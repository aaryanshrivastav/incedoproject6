"""Tabular parsers for CSV and Excel (XLSX) files."""

import csv
import io
from datetime import datetime, time
from pathlib import Path
from typing import Any

import openpyxl

from kb.domain.documents import (
    Block,
    BlockType,
    FailureReason,
    ParsedDocument,
    ParseError,
    TableData,
)
from kb.ingestion.decode import decode_text
from kb.ingestion.normalize import normalize_text
from kb.ingestion.tables import serialize_table


def _xlsx_cell_text(cell: Any) -> str:
    """Text of one XLSX cell. A datetime at exactly midnight is a date, so print it as one.

    Excel stores every date as a datetime; ``2024-01-05 00:00:00`` wastes tokens and reads as
    a time of day that was never entered (audit L9, D-076). Other values print as before.
    """
    if cell is None:
        return ""
    if isinstance(cell, datetime) and cell.time() == time(0, 0):
        return cell.date().isoformat()
    return str(cell)


class CSVParser:
    """Parser for comma-separated value (CSV) files."""

    def parse(self, path: Path) -> ParsedDocument:
        """Parse a CSV file into a single-table ParsedDocument."""
        if not path.exists():
            raise ParseError(FailureReason.CORRUPT, f"File not found: {path}")

        raw_bytes = b""
        try:
            raw_bytes = path.read_bytes()
        except OSError as e:
            raise ParseError(FailureReason.CORRUPT, f"Unable to read file: {e}") from e

        if not raw_bytes.strip():
            raise ParseError(FailureReason.EMPTY, "CSV file is empty")

        text_content = decode_text(raw_bytes)

        if not text_content:
            raise ParseError(FailureReason.PARSE_ERROR, "Failed to decode CSV content")

        lines = [line for line in text_content.splitlines() if line.strip()]
        if not lines:
            raise ParseError(FailureReason.EMPTY, "CSV file has no non-empty rows")

        # Sniff delimiter or default to comma
        sample = "\n".join(lines[:10])
        delimiter = ","
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
            delimiter = dialect.delimiter
        except Exception:
            delimiter = ","

        # Feed the whole text, not the lines: csv.reader must see quoted newlines inside a cell
        # (audit M4). Blank lines come back as empty rows and are dropped below.
        reader = csv.reader(io.StringIO(text_content), delimiter=delimiter)
        raw_rows: list[list[str]] = []
        for row in reader:
            normalized_row = [normalize_text(cell) for cell in row]
            if any(cell for cell in normalized_row):
                raw_rows.append(normalized_row)

        if not raw_rows:
            raise ParseError(FailureReason.EMPTY, "CSV file has no valid data rows")

        headers = raw_rows[0]
        data_rows = raw_rows[1:] if len(raw_rows) > 1 else []

        table_text = serialize_table(headers, data_rows)
        sheet_name = path.stem

        table_data = TableData(
            name=sheet_name,
            header=headers,
            rows=data_rows,
        )

        block = Block(
            type=BlockType.TABLE,
            text=table_text,
            section_path=[sheet_name],
            table=table_data,
        )

        return ParsedDocument(
            title=sheet_name,
            blocks=[block],
            page_count=1,
            used_ocr=False,
            metadata={"source_file": path.name, "format": "csv"},
        )


class XLSXParser:
    """Parser for Excel (.xlsx) workbooks."""

    def parse(self, path: Path) -> ParsedDocument:
        """Parse an XLSX workbook into a multi-table ParsedDocument."""
        if not path.exists():
            raise ParseError(FailureReason.CORRUPT, f"File not found: {path}")

        try:
            with open(path, "rb") as f:
                magic = f.read(4)
                if magic != b"PK\x03\x04":
                    raise ParseError(
                        FailureReason.CORRUPT,
                        "File is not a valid XLSX archive (invalid magic bytes)",
                    )
        except OSError as e:
            raise ParseError(FailureReason.CORRUPT, f"Unable to read file: {e}") from e

        try:
            wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
        except Exception as e:
            raise ParseError(
                FailureReason.CORRUPT, f"Corrupted or invalid XLSX workbook: {e}"
            ) from e

        blocks: list[Block] = []

        try:
            for sheetname in wb.sheetnames:
                sheet = wb[sheetname]
                raw_rows: list[list[str]] = []

                for row in sheet.iter_rows(values_only=True):
                    row_cells = [normalize_text(_xlsx_cell_text(cell)) for cell in row]
                    if any(cell for cell in row_cells):
                        raw_rows.append(row_cells)

                if not raw_rows:
                    continue

                headers = raw_rows[0]
                data_rows = raw_rows[1:] if len(raw_rows) > 1 else []

                table_text = serialize_table(headers, data_rows)

                table_data = TableData(
                    name=sheetname,
                    header=headers,
                    rows=data_rows,
                )

                blocks.append(
                    Block(
                        type=BlockType.TABLE,
                        text=table_text,
                        section_path=[sheetname],
                        table=table_data,
                    )
                )
        finally:
            wb.close()

        if not blocks:
            raise ParseError(
                FailureReason.EMPTY, "XLSX workbook contains no non-empty sheets or rows"
            )

        return ParsedDocument(
            title=path.stem,
            blocks=blocks,
            page_count=1,
            used_ocr=False,
            metadata={"source_file": path.name, "format": "xlsx"},
        )
