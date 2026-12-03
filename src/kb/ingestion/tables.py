"""The one place a table becomes text (audit E4).

Parsers (PDF, DOCX, HTML, CSV, XLSX) and the chunker all turn ``header + rows`` into
self-describing lines such as ``Name: Ann | Age: 31``. They used to carry six copies of that
loop. The output feeds the document content hash, so its exact bytes are part of the
idempotency contract (I5): changing it makes every stored table document look modified (it
was changed once on purpose, D-076, and affected documents re-ingest as new versions).
"""

from collections.abc import Sequence


def serialize_row(headers: Sequence[str], row: Sequence[object]) -> str:
    """Serialize one data row as ``Header: value | Header: value``.

    A column with no header, or an empty one, is labelled ``Col<N>`` (1-based, by the cell's
    position, so labels do not shift when empty cells are skipped). Empty cells are skipped:
    ``Notes:  |`` carries no information and costs tokens in every chunk (audit L9, D-076). A
    row with no non-empty cell serializes to an empty string.
    """
    parts: list[str] = []
    for idx, cell in enumerate(row):
        if not str(cell).strip():
            continue
        header = headers[idx] if idx < len(headers) and headers[idx] else f"Col{idx + 1}"
        parts.append(f"{header}: {cell}")
    return " | ".join(parts)


def serialize_rows(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    """Serialize data rows, dropping rows that produce no text."""
    return [line for line in (serialize_row(headers, row) for row in rows) if line]


def serialize_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    """Return the text of a table: one line per data row, or the header line if no rows."""
    lines = serialize_rows(headers, rows)
    return "\n".join(lines) if lines else " | ".join(headers)
