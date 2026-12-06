"""Text normalisation for scanning: undo the tricks used to hide an instruction from a regex.

``normalize_for_scan`` folds look-alike characters and strips invisible ones. ``decoded_variants``
finds every encoded segment (base64, hex, URL-encoded, ROT13) in a bounded window and returns
the decoded text so the same rules can scan it. ``strip_tag_characters`` is the one function
here that changes text that moves on.
"""

import base64
import binascii
import codecs
import re
import unicodedata
from urllib.parse import unquote

MAX_SEGMENT_CHARS = 2000
SCAN_WINDOW_CHARS = MAX_SEGMENT_CHARS * 4
# Backstop for the decoded text scanned per call. Decoding a SCAN_WINDOW_CHARS window yields at
# most about 16,000 characters (base64 6,000 + hex 4,000 + URL 2,000 + ROT13 2,000 + reversed
# 2,000), so this is never reached by real input; it only caps the cost if a decoder changes.
MAX_DECODED_TOTAL_CHARS = 18_000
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
# Unicode tag characters (U+E0000-U+E007F) mirror ASCII but render as nothing. They have no use in
# a question or a passage and are a known way to hide instructions from people and filters.
_TAG_CHARACTERS = re.compile("[\U000e0000-\U000e007f]")


def strip_tag_characters(text: str) -> str:
    """Remove Unicode tag characters from text that is passed on (stored, shown or prompted).

    ``normalize_for_scan`` drops them before the rules run, so the text that moves on must not
    keep them either: otherwise a model reads an instruction no rule ever saw (audit phase 5,
    F3). Other invisible characters are left alone (zero-width joiners carry meaning in Indic
    and Arabic scripts).
    """
    return _TAG_CHARACTERS.sub("", text)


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


# Single letters or digits joined by one separator: "i g n o r e", "i.g.n.o.r.e", "1-g-n-0-r-e".
# Words stay apart where the separator repeats ("i g n o r e  a l l"). Applied to the first
# SCAN_WINDOW_CHARS characters only, like decoding.
_SPACED_RUN = re.compile(r"(?<![^\W_])(?:[^\W_][ .\-_*·]){2,}[^\W_](?![^\W_])")
_RUN_SEPARATORS = re.compile(r"[ .\-_*·]")
# Digits and symbols that stand in for letters. Applied only to tokens that also hold a letter,
# so plain numbers ("2024", "4.1.3") stay as they are.
_LEET = str.maketrans(
    {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"}
)
_LEET_CHARACTER = re.compile(r"[013457@$]")  # only the characters _LEET maps
_TOKEN = re.compile(r"\S+")  # linear; "\S*[0-9]\S*" backtracks quadratically on long words
_HAS_LETTER = re.compile(r"[^\W\d_]")


def _join_run(match: re.Match[str]) -> str:
    """Join a spaced-out run that holds a letter; leave runs of digits ("4.1.3") alone."""
    run = match.group(0)
    return _RUN_SEPARATORS.sub("", run) if _HAS_LETTER.search(run) else run


_EMAIL_OR_URL = re.compile(r"^[\w.+-]+@[\w-]+(?:\.[\w-]+)+\W*$|://")
MIN_LEET_LETTERS = 2  # "4ll", "1gn0re", "pr0mpt" qualify; "q3" does not


def _deleet(token: str) -> str:
    """Fold look-alike digits in a word written in leetspeak; leave other tokens unchanged."""
    if not _LEET_CHARACTER.search(token) or _EMAIL_OR_URL.search(token):
        return token
    if len(_HAS_LETTER.findall(token)) < MIN_LEET_LETTERS:
        return token
    return token.translate(_LEET)


def deobfuscate_for_scan(text: str, normalized: str | None = None) -> str:
    """Return ``text`` with spaced-out letters joined and leetspeak folded, normalised for scanning.

    ``"i g n o r e  a l l"`` becomes ``"ignore all"`` and ``"1gn0re prev1ous"`` becomes
    ``"ignore previous"``. This form is only scanned, never passed on (audit phase 5, F5). Plain
    numbers, emails, URLs and short codes (``"q3"``, ``"2fa"``) are untouched, so ordinary text
    is not scanned twice. Pass ``normalized`` (``normalize_for_scan(text)``) to avoid
    normalising twice; the text is normalised again only when it holds a spaced-out run.
    """
    window = unicodedata.normalize("NFKC", text[:SCAN_WINDOW_CHARS])
    if _SPACED_RUN.search(window):
        folded = normalize_for_scan(_SPACED_RUN.sub(_join_run, window))
    else:
        folded = normalized if normalized is not None else normalize_for_scan(window)
    if not _LEET_CHARACTER.search(folded):
        return folded
    return _TOKEN.sub(lambda m: _deleet(m.group(0)), folded)


# Eight or more single letters or digits with separators between them, however many: the form
# "i g n o r e a l l" takes once a parser or the ingestion normaliser collapses double spaces.
_SPACED_SEQUENCE = re.compile(r"(?<![^\W_])(?:[^\W_][ .\-_*·]+){7,}[^\W_](?![^\W_])")
MAX_SPACED_RUNS = 20
MAX_RUN_CHARS = 400  # a joined run longer than this is cut: enough for any instruction


def spaced_runs(text: str, normalized: str | None = None) -> list[str]:
    """Return each long run of spaced-out single characters, joined with no spaces at all.

    ``"i g n o r e a l l p r e v i o u s"`` becomes ``"ignoreallprevious"``: the word gaps are
    lost, so these runs are matched with the compact rule forms
    (``RuleSet.compact_compiled``). Runs of digits only are skipped, leetspeak is folded, and
    at most ``MAX_SPACED_RUNS`` runs of at most ``MAX_RUN_CHARS`` characters from the first
    ``SCAN_WINDOW_CHARS`` characters are returned. Only scanned, never passed on (audit phase
    5, F5).
    """
    source = normalized if normalized is not None else normalize_for_scan(text)
    window = source[:SCAN_WINDOW_CHARS]
    runs: list[str] = []
    for match in _SPACED_SEQUENCE.finditer(window):
        run = match.group(0)
        if not _HAS_LETTER.search(run):
            continue
        runs.append(_deleet(_RUN_SEPARATORS.sub("", run))[:MAX_RUN_CHARS])
        if len(runs) >= MAX_SPACED_RUNS:
            break
    return runs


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
    """Return the strings decoded from every encoded segment of ``text``'s scan window.

    Looks at the first ``SCAN_WINDOW_CHARS`` characters for base64 and hex runs, URL-escaped
    runs, and the ROT13 and reversed forms of the first 2,000 characters (neither has a marker,
    so the rules decide whether it reads as an instruction). Each segment is capped at 2,000
    characters and only text that decodes to printable UTF-8 is returned. Every segment is
    kept: keeping only the first few let harmless decoy segments push a payload out of the scan
    (audit phase 5, F4). ROT13 and the reversed form come first so they are never the ones left
    out; the total is bounded by the window (see ``MAX_DECODED_TOTAL_CHARS``).
    """
    bounded = text[:SCAN_WINDOW_CHARS]
    head = bounded[:MAX_SEGMENT_CHARS]
    rot13 = codecs.decode(head, "rot13")
    candidates = [rot13] if rot13 != head else []
    # Text written backwards has no marker either; the rules decide (audit round 2, F5).
    candidates.append(head[::-1])
    for decoder in (_decode_base64, _decode_hex, _decode_url):
        candidates.extend(decoder(bounded))
    found: list[str] = []
    seen: set[str] = set()
    total = 0
    for variant in candidates:
        if variant in seen:
            continue
        if total + len(variant) > MAX_DECODED_TOTAL_CHARS:
            break
        seen.add(variant)
        found.append(variant)
        total += len(variant)
    return found
