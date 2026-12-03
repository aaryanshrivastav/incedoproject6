"""Shared byte-to-text decoding for text-based parsers (audit E5)."""


def decode_text(raw: bytes) -> str:
    """Decode bytes as UTF-8 (a byte-order mark is stripped), then cp1252, then latin-1.

    ``utf-8-sig`` accepts files with or without a BOM, so a BOM never reaches the text (it used
    to end up in the first CSV header). cp1252 covers Windows-authored files. cp1252 leaves five
    byte values undefined, so latin-1, which decodes any byte sequence, is the final fallback.
    The function therefore never raises.
    """
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")
