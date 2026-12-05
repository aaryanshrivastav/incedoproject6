"""Rule-based detection of questions that ask for the document catalog itself.

Deliberately strict: a question matches only when the whole sentence asks for the list of
documents. A phrase inside a longer or multi-part question ("What tables are there? Can you
list out the documents?") does not match, so those keep going through retrieval until they
have their own route. No model call is involved (D-085).
"""

import re
from typing import NamedTuple

_POLITE_PREFIX = re.compile(
    r"^(?:(?:hey|hi|hello|ok|okay|so)[, ]+)?(?:(?:please|kindly)[, ]+)?"
    r"(?:(?:can|could|would|will) you[, ]+(?:please[, ]+)?)?(?:(?:i )?(?:want|need) (?:you )?to )?"
)
_NOUN = r"(?:documents?|docs?|files?|sources?|papers?)"
_HUB = r"(?:this|the|our|your) (?:hub|knowledge ?base|library|workspace|collection)"
_QUALIFIER = rf"(?:(?:are |is )?(?:here|there|available|uploaded|indexed|stored|in {_HUB}))"
_POSSESSION = r"(?:(?:do )?(?:you|we|i) (?:have|know about|got)(?: access to)?)"

_CATALOG_PATTERNS = [
    # "list (out) (all) (of) (the) documents (you have / available / in this hub)"
    re.compile(
        rf"^(?:list|show|display|give|tell|name|enumerate)(?: me)?(?: out)?(?: all)?(?: of)?"
        rf"(?: (?:the|these|our|your|available|uploaded))*(?: other)? {_NOUN}"
        rf"(?: (?:{_QUALIFIER}|{_POSSESSION}))*$"
    ),
    # "what / which (all) documents (do you have / are available / are in this hub)"
    re.compile(
        rf"^(?:what|which)(?: all)?(?: other)?(?: (?:uploaded|available))? {_NOUN}"
        rf"(?: (?:{_QUALIFIER}|{_POSSESSION}|exist))*$"
    ),
    # "what are the documents (being) used / utilised / referenced / available"
    re.compile(
        rf"^(?:what|which)(?: (?:are|is))?(?: (?:the|all the|all))? {_NOUN}(?: (?:being|are))?"
        r"(?: (?:used|utili[sz]ed|referenced|cited|included|available|uploaded|stored|indexed"
        r"|there|here))+$"
    ),
    # "what's in this hub", "what is in the knowledge base"
    re.compile(rf"^what(?: is|'s| do you have) (?:in|inside) {_HUB}$"),
    # "what do you have access to", "what do you know about"
    re.compile(r"^what (?:do )?(?:you|we) have access to$"),
    # "are there any documents", "how many documents are there"
    re.compile(rf"^(?:are there|is there) (?:any )?{_NOUN}(?: {_QUALIFIER})*$"),
    re.compile(rf"^how many {_NOUN}(?: (?:{_QUALIFIER}|{_POSSESSION}))*$"),
]


def _normalise(question: str) -> str:
    text = question.strip().lower().replace("’", "'")
    text = re.sub(r"[?!.,;:]+$", "", text).strip()
    text = re.sub(r"\s+", " ", text)
    return _POLITE_PREFIX.sub("", text, count=1).strip()


def is_catalog_question(question: str) -> bool:
    """Return True when the whole question asks which documents the hub contains.

    Args:
        question: The standalone question text (after any follow-up rewrite).

    Returns:
        True only for a single sentence that is a document-list request; False for anything
        longer, multi-part (more than one sentence or question) or about a document's content.
    """
    stripped = question.strip()
    # More than one sentence or question is a multi-part prompt, not a pure catalog request.
    if len(re.findall(r"[?!.](?:\s|$)", stripped)) > 1 or len(stripped) > 120:
        return False
    text = _normalise(stripped)
    return any(p.match(text) for p in _CATALOG_PATTERNS)


# --- Summary requests -------------------------------------------------------------------------

_SUMMARY_VERB = (
    r"(?:summari[sz]e|sum up|recap|give (?:me )?(?:a |an )?(?:summary|overview|synopsis|rundown)"
    r"(?: of| for)?|provide (?:a |an )?(?:summary|overview)(?: of| for)?|"
    r"(?:a |an )?(?:summary|overview|synopsis)(?: of| for)|tl;?dr(?: of| for)?)"
)
_SUMMARY_PATTERN = re.compile(
    rf"^{_SUMMARY_VERB}(?: (?:me|us))?(?: (?:of|for))?(?: (?P<target>.+))?$"
)
_LEADING_DETERMINER = re.compile(r"^(?:the|this|that|our|your|a|an)\s+")
_TRAILING_KIND = re.compile(r"\s+(?:document|doc|file|paper|report|pdf)$")
_GENERIC_TARGETS = {
    "",
    "it",
    "this",
    "that",
    "document",
    "doc",
    "file",
    "paper",
    "report",
    "pdf",
    "uploaded document",
    "uploaded file",
    "uploaded paper",
    "document you have",
    "document i uploaded",
    "document i just uploaded",
    "last document",
    "latest document",
}
# A target that names several things or the whole hub is not a single-document request.
_NOT_SINGLE_TARGET = re.compile(
    r"\b(?:and|or|all|every|everything|each|both|documents|files|papers|sources|whole|entire|"
    r"knowledge ?base)\b"
)


class SummaryRequest(NamedTuple):
    """A request to summarize one document: ``title_hint`` is None when none was named."""

    title_hint: str | None


def parse_summary_request(question: str) -> SummaryRequest | None:
    """Return a SummaryRequest when the whole question asks to summarize a single document.

    Args:
        question: The standalone question text (after any follow-up rewrite).

    Returns:
        ``SummaryRequest(title_hint)`` for "summarize the document" (hint None) or "summarize
        the Code of Conduct" (hint ``"code of conduct"``); None for anything else, including
        multi-part prompts, several targets ("... and ..."), the whole hub ("all documents"),
        and questions about a document's content.
    """
    stripped = question.strip()
    if len(re.findall(r"[?!.](?:\s|$)", stripped)) > 1 or len(stripped) > 160:
        return None
    text = _normalise(stripped)
    match = _SUMMARY_PATTERN.match(text)
    if match is None:
        return None
    target = (match.group("target") or "").strip()
    target = re.sub(r"\s+please$", "", target)
    target = _LEADING_DETERMINER.sub("", target, count=1)
    target = re.sub(
        r"^(?:(?:document|doc|file|paper|report)\s+)?(?:titled|called|named)\s+", "", target
    )
    target = _TRAILING_KIND.sub("", target).strip().strip("\"'")
    if _NOT_SINGLE_TARGET.search(target):
        return None
    if target in _GENERIC_TARGETS:
        return SummaryRequest(None)
    return SummaryRequest(target)


# --- Multi-part prompts -----------------------------------------------------------------------

_SENTENCE_BREAK = re.compile(r"(?<=[?!])\s+|(?<=\.)\s+(?=[A-Z0-9\"'(])")
_LIST_LINE = re.compile(r"^\s*(?:\d{1,2}[.)]|[-*•])\s+(.*\S)\s*$")
_REQUEST_WORDS = frozenset(
    {
        "what", "which", "who", "whom", "whose", "how", "when", "where", "why", "is", "are",
        "was", "were", "can", "could", "does", "do", "did", "will", "would", "should", "list",
        "show", "give", "tell", "describe", "explain", "name", "summarize", "summarise",
        "find", "compare", "identify", "outline", "define", "provide", "enumerate",
    }
)  # fmt: skip
# A part that starts like this continues the previous one and is not asked on its own.
_CONTINUATION = re.compile(r"^(?:and|also|but|then|plus|what about|how about|or)\b", re.IGNORECASE)
_ENUMERATION = re.compile(
    r"\b(?:list|name|enumerate|show|give)\b.*\b(?:all|every|each)\b|\bhow many\b|\bevery\b",
    re.IGNORECASE,
)


class PartSplit(NamedTuple):
    """The questions found in a multi-part prompt and how many were left over."""

    parts: list[str]
    overflow: int


def _looks_like_request(segment: str) -> bool:
    words = re.findall(r"[a-z']+", segment.lower())
    if len(words) < 2:
        return False
    return segment.rstrip().endswith("?") or words[0] in _REQUEST_WORDS


def split_parts(question: str, max_parts: int = 4) -> PartSplit | None:
    """Split a prompt that asks several separate questions into its parts.

    Args:
        question: The standalone question text (after any follow-up rewrite).
        max_parts: The most parts kept; further ones are only counted in ``overflow``.

    Returns:
        ``PartSplit(parts, overflow)`` when at least two separate requests are found;
        None for a single question (including one with scene-setting sentences or a
        continuation such as "And how many days?", which stays with the part before it).
    """
    text = question.strip()
    lines = [m.group(1) for line in text.splitlines() if (m := _LIST_LINE.match(line))]
    if len(lines) >= 2:
        segments = lines
    else:
        segments = [s.strip() for s in _SENTENCE_BREAK.split(" ".join(text.split())) if s.strip()]

    parts: list[str] = []
    for segment in segments:
        if not _looks_like_request(segment):
            continue  # scene-setting text, not a request of its own
        if parts and _CONTINUATION.match(segment):
            parts[-1] = f"{parts[-1]} {segment}"
        else:
            parts.append(segment)
    if len(parts) < 2:
        return None
    return PartSplit(parts[:max_parts], max(0, len(parts) - max_parts))


def is_enumeration(part: str) -> bool:
    """True for "list all X", "how many X" or "every X": answers retrieval cannot complete."""
    return _ENUMERATION.search(part) is not None
