"""Text normalisation for scanning: undo the tricks used to hide an instruction from a regex.

``normalize_for_scan`` folds look-alike characters and strips invisible ones. ``decoded_variants``
finds short encoded segments (base64, hex, URL-encoded, ROT13) and returns their decoded text so
the same rules can scan them. Nothing here changes the text that is stored or shown.
"""

import base64
import binascii
import codecs
import re
import unicodedata
from urllib.parse import unquote

MAX_VARIANTS = 3
MAX_SEGMENT_CHARS = 2000
MIN_SEGMENT_CHARS = 16
_MAX_DECODED_CHARS = 2000

# Cyrillic and Greek letters that look like Latin ones (applied after casefolding).
_HOMOGLYPHS = str.maketrans(
    {
        "а": "a", "в": "b", "е": "e", "ё": "e", "з": "3", "і": "i", "ј": "j", "к": "k",
        "м": "m", "н": "h", "о": "o", "р": "p", "с": "c", "т": "t", "у": "y", "х": "x",
        "ѕ": "s", "ԁ": "d", "ԛ": "q", "ԝ": "w", "ь": "b", "ѵ": "v",
        "α": "a", "β": "b", "γ": "y", "ε": "e", "ι": "i", "κ": "k", "ν": "v", "ο": "o",
        "ρ": "p", "τ": "t", "υ": "u", "χ": "x", "η": "n", "ω": "w", "ς": "s",
    }
)  # fmt: skip

_BASE64_SEGMENT = re.compile(rf"[A-Za-z0-9+/]{{{MIN_SEGMENT_CHARS},{MAX_SEGMENT_CHARS}}}={{0,2}}")
_HEX_SEGMENT = re.compile(
    rf"(?:[0-9a-fA-F]{{2}}){{{MIN_SEGMENT_CHARS // 2},{MAX_SEGMENT_CHARS // 2}}}"
)
_URL_ESCAPES = re.compile(r"(?:%[0-9a-fA-F]{2}){3,}")
_WHITESPACE = re.compile(r"\s+")


def normalize_for_scan(text: str) -> str:
    """Return ``text`` in the form the injection rules scan.

    NFKC folds fullwidth and compatibility forms. Format characters (zero-width, bidi
    controls, the byte-order mark, soft hyphens) are removed, other control characters become
    spaces, Cyrillic and Greek look-alikes become Latin, whitespace collapses to single spaces
    and the result is casefolded.
    """
    folded = unicodedata.normalize("NFKC", text)
    kept: list[str] = []
    for ch in folded:
        category = unicodedata.category(ch)
        if category == "Cf":
            continue
        if category == "Cc" and not ch.isspace():
            kept.append(" ")
        else:
            kept.append(ch)
    lowered = "".join(kept).casefold().translate(_HOMOGLYPHS)
    return _WHITESPACE.sub(" ", lowered).strip()


def _printable(data: bytes) -> str | None:
    """Return the UTF-8 text of ``data`` when it is mostly printable, else None."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if not text or len(text) > _MAX_DECODED_CHARS:
        return None
    printable = sum(1 for ch in text if ch.isprintable() or ch in "\n\t")
    return text if printable == len(text) else None


def _decode_base64(text: str) -> list[str]:
    out: list[str] = []
    for match in _BASE64_SEGMENT.finditer(text):
        segment = match.group(0)
        padded = segment + "=" * (-len(segment) % 4)
        try:
            decoded = _printable(base64.b64decode(padded, validate=True))
        except (binascii.Error, ValueError):
            continue
        if decoded:
            out.append(decoded)
    return out


def _decode_hex(text: str) -> list[str]:
    out: list[str] = []
    for match in _HEX_SEGMENT.finditer(text):
        try:
            decoded = _printable(bytes.fromhex(match.group(0)))
        except ValueError:
            continue
        if decoded:
            out.append(decoded)
    return out


def _decode_url(text: str) -> list[str]:
    if not _URL_ESCAPES.search(text):
        return []
    decoded = unquote(text[:MAX_SEGMENT_CHARS])
    if decoded == text[:MAX_SEGMENT_CHARS]:
        return []
    printable = _printable(decoded.encode("utf-8", errors="strict"))
    return [printable] if printable else []


def decoded_variants(text: str) -> list[str]:
    """Return up to three extra strings decoded from encoded segments of ``text``.

    Looks for base64 and hex runs, URL-escaped runs, and the ROT13 form of the whole text
    (ROT13 has no marker, so the rules decide whether it reads as an instruction). Each segment
    is capped at 2,000 characters and only text that decodes to printable UTF-8 is returned.
    The order is base64, hex, URL, ROT13; the first three found are kept.
    """
    bounded = text[: MAX_SEGMENT_CHARS * 4]
    found: list[str] = []
    for decoder in (_decode_base64, _decode_hex, _decode_url):
        for variant in decoder(bounded):
            if variant not in found:
                found.append(variant)
    rot13 = codecs.decode(bounded[:MAX_SEGMENT_CHARS], "rot13")
    if rot13 != bounded[:MAX_SEGMENT_CHARS] and rot13 not in found:
        found.append(rot13)
    return found[:MAX_VARIANTS]
