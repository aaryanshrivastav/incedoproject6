"""One table serializer; its bytes feed the document hash, so they are pinned (audit E4, I5)."""

from pathlib import Path

from kb.domain.documents import BlockType
from kb.ingestion.chunkers.recursive import chunk
from kb.ingestion.normalize import document_content_hash
from kb.ingestion.parsers.tabular import CSVParser
from kb.ingestion.tables import serialize_row, serialize_rows, serialize_table
from kb.ingestion.tokens import ApproxTokenCounter


def test_row_uses_headers_and_pipes() -> None:
    assert serialize_row(["Name", "Age"], ["Ann", "31"]) == "Name: Ann | Age: 31"


def test_missing_or_empty_headers_become_col_n() -> None:
    assert serialize_row(["Name", ""], ["Ann", "31", "x"]) == "Name: Ann | Col2: 31 | Col3: x"


def test_empty_row_is_empty_and_dropped() -> None:
    assert serialize_row(["A"], []) == ""
    assert serialize_rows(["A"], [[], ["1"], []]) == ["A: 1"]


def test_empty_cells_are_skipped_but_keep_their_column_labels() -> None:
    assert serialize_row(["A", "B"], ["", "x"]) == "B: x"
    assert serialize_row(["A", "B"], ["1", "  "]) == "A: 1"
    # An unlabelled column keeps the position-based label even when earlier cells are empty.
    assert serialize_row(["A"], ["", "", "z"]) == "Col3: z"


def test_a_row_of_only_empty_cells_is_dropped() -> None:
    assert serialize_row(["A", "B"], ["", " "]) == ""
    assert serialize_rows(["A", "B"], [["", ""], ["1", ""]]) == ["A: 1"]


def test_table_text_is_lines_or_the_header_row_when_there_are_no_data_rows() -> None:
    assert serialize_table(["A", "B"], [["1", "2"], ["3", "4"]]) == "A: 1 | B: 2\nA: 3 | B: 4"
    assert serialize_table(["A", "B"], []) == "A | B"


def test_csv_parser_and_chunker_produce_the_pinned_text(tmp_path: Path) -> None:
    path = tmp_path / "people.csv"
    path.write_text("Name,Age\nAnn,31\nBob,42\n", encoding="utf-8")

    parsed = CSVParser().parse(path)
    table_blocks = [b for b in parsed.blocks if b.type == BlockType.TABLE]
    assert [b.text for b in table_blocks] == ["Name: Ann | Age: 31\nName: Bob | Age: 42"]

    chunks = chunk(parsed, None, ApproxTokenCounter())
    assert [c.text for c in chunks] == ["Name: Ann | Age: 31\nName: Bob | Age: 42"]
    # same input, same hash: re-ingesting an unchanged file stays a no-op (I5)
    assert document_content_hash(parsed) == document_content_hash(CSVParser().parse(path))


def test_xlsx_midnight_datetimes_print_as_dates_and_other_values_are_unchanged(
    tmp_path: Path,
) -> None:
    from datetime import datetime

    import openpyxl

    from kb.ingestion.parsers.tabular import XLSXParser

    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Leave"
    ws.append(["Name", "Start", "Logged", "Days", "Notes"])
    ws.append(["Ann", datetime(2024, 1, 5), datetime(2024, 1, 5, 13, 30), 4, None])
    path = tmp_path / "leave.xlsx"
    wb.save(path)

    parsed = XLSXParser().parse(path)

    table = next(b for b in parsed.blocks if b.type == BlockType.TABLE)
    assert table.text == "Name: Ann | Start: 2024-01-05 | Logged: 2024-01-05 13:30:00 | Days: 4"
