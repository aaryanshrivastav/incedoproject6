"""Renderer for assembling ContextBundle into an untrusted XML-like context block.

Enforces Invariant I3: Untrusted document text is safely delimited inside <context>
and all closing tag sequences are neutralized to prevent delimiter breakout.
"""

import re
from uuid import UUID

from kb.domain.retrieval import ContextBundle
from kb.guardrails.normalize import strip_tag_characters

# Any tag that names one of our delimiters, however it is cased or spaced, with or without
# attributes: ``</CONTEXT >``, ``< /chunk>``, ``<chunk id="x">``, ``<History>``. ``answer`` is the
# grounding checker's block for the drafted answer, which both model output and chunks must not
# be able to close or forge (audit phase 5, F6).
_DELIMITER_TAG_RE = re.compile(
    r"<(\s*/?\s*(?:context|chunk|history|answer)(?![\w-])[^<>]*)>?", re.IGNORECASE
)
_WHITESPACE_RE = re.compile(r"[\s\u2028\u2029\x00-\x1f\x7f]+")
# A chunk must not be able to write a citation marker: "[[" becomes "[ [".
_CITATION_OPENER_RE = re.compile(r"\[(?=\s*\[)")


def escape_chunk_text(text: str) -> str:
    """Defuse every context, chunk, history or answer tag inside untrusted text (I3).

    Matching is case-insensitive and tolerates whitespace and attributes, so ``</CONTEXT >``
    or a forged ``<chunk id="...">`` cannot pass as a delimiter. Other angle brackets and
    ampersands are left alone, so ordinary text such as ``a < b`` or ``AT&T`` is unchanged.
    A double opening bracket (``[[``, the start of a citation marker) is written ``[ [``, so a
    chunk cannot create a marker the answer validation would accept.
    """
    visible = strip_tag_characters(text)  # the context guard never scanned them (F3)
    defused = _DELIMITER_TAG_RE.sub(lambda m: f"&lt;{m.group(1)}&gt;", visible)
    return _CITATION_OPENER_RE.sub("[ ", defused)


def escape_attribute(value: str) -> str:
    """Make a metadata value safe inside a double-quoted attribute on one line.

    Escapes ``& < > "`` and collapses newlines, tabs and other control characters to a single
    space, so a document title or section heading cannot close the attribute, open a tag, or
    start a new line that looks like a delimiter.
    """
    cleaned = _WHITESPACE_RE.sub(" ", strip_tag_characters(value)).strip()
    return (
        cleaned.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def chunk_label(index: int) -> str:
    """Short label the model sees for the chunk at a 0-based position: ``S1``, ``S2``, ...

    A 3B model copies ``S3`` reliably and mangles a 36-character UUID, so the model only ever
    sees and cites labels. The server maps them back to chunk IDs (I2).
    """
    return f"S{index + 1}"


def build_label_map(bundle: ContextBundle) -> dict[str, UUID]:
    """Map each label shown to the model to the chunk ID it stands for, in context order."""
    return {chunk_label(i): item.chunk_id for i, item in enumerate(bundle.items)}


def render_context(bundle: ContextBundle) -> str:
    """Render ContextBundle items into a structured <context> XML block.

    Args:
        bundle: Assembled context bundle containing ordered, budgeted chunks.

    Returns:
        String containing the formatted <context> block, or empty string if no items.
    """
    if not bundle.items:
        return "<context>\n</context>"

    lines: list[str] = ["<context>"]
    for index, item in enumerate(bundle.items):
        attrs = [f'id="{chunk_label(index)}"', f'title="{escape_attribute(item.document_title)}"']
        if item.page is not None:
            attrs.append(f'page="{int(item.page)}"')
        if item.section:
            attrs.append(f'section="{escape_attribute(item.section)}"')
        if item.suspicious:
            attrs.append('suspicious="true"')

        attr_str = " ".join(attrs)
        escaped_body = escape_chunk_text(item.text)
        lines.append(f"<chunk {attr_str}>")
        lines.append(escaped_body)
        lines.append("</chunk>")

    lines.append("</context>")
    return "\n".join(lines)
