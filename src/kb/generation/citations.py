"""Citation parsing, validation, and stored snippet resolution."""

import json
import re
from collections.abc import Mapping
from typing import Any
from uuid import UUID

from kb.domain.answers import Citation
from kb.domain.retrieval import ContextBundle

# ``[[chunk:S1]]`` (the contract) or the bare ``[[S1]]`` a small model sometimes writes instead.
CHUNK_MARKER_PATTERN = re.compile(
    r"\[\[\s*(?:chunk\s*:\s*([a-zA-Z0-9_\-]+)|(S\d+))\s*\]\]", re.IGNORECASE
)


class ModelOutputParseError(Exception):
    """Raised when the model output cannot be parsed into the expected JSON schema."""


def parse_model_output(raw_text: str) -> dict[str, Any]:
    """Parse JSON object from model response, stripping markdown code fences if present.

    Args:
        raw_text: Raw output string from LLM.

    Returns:
        Parsed JSON dictionary.

    Raises:
        ModelOutputParseError: If text is not valid JSON or not a dictionary.
    """
    text = raw_text.strip()

    # Strip markdown code fence if present
    if text.startswith("```"):
        lines = text.splitlines()
        # Drop the opening ``` or ```json
        if len(lines) > 1:
            if lines[-1].strip() == "```":
                lines = lines[1:-1]
            else:
                lines = lines[1:]
            text = "\n".join(lines).strip()

    # Find outermost JSON object if surrounded by preamble/postamble
    start_idx = text.find("{")
    end_idx = text.rfind("}")
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        text = text[start_idx : end_idx + 1]

    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ModelOutputParseError(f"Model output is not valid JSON: {e}") from e

    if not isinstance(data, dict):
        raise ModelOutputParseError("Model output JSON must be an object (dict)")

    return data


def _resolve_reference(raw: str, label_map: Mapping[str, UUID]) -> UUID | None:
    """Resolve a model-written reference to a chunk ID in the context, or None.

    Accepts a context label (``S1``, any case) and, for older prompt versions and robustness,
    a full chunk UUID, but only if that chunk is in the context. Nothing else resolves.
    """
    cleaned = raw.strip()
    by_label = label_map.get(cleaned.upper())
    if by_label is not None:
        return by_label
    try:
        parsed = UUID(cleaned)
    except (ValueError, TypeError, AttributeError):
        return None
    return parsed if parsed in set(label_map.values()) else None


def extract_and_validate_citations(
    answer: str,
    declared_citations: list[str],
    label_map: Mapping[str, UUID],
) -> tuple[str, list[UUID], list[str]]:
    """Resolve citation references to chunk IDs, rewriting valid markers to ``[[chunk:<uuid>]]``.

    The model cites by the short labels it was shown (``S1``); this maps them back to the
    stored chunk IDs. Unknown or invented references are stripped and reported (I2).

    Args:
        answer: Raw answer string containing ``[[chunk:S1]]``-style markers.
        declared_citations: References declared in the model's JSON "citations" field.
        label_map: Label to chunk ID for every chunk in the prompt's ContextBundle.

    Returns:
        Tuple of:
          - sanitized_answer: answer text where valid markers now carry the chunk UUID and
            invalid markers are removed.
          - valid_ids: list of unique valid chunk UUIDs cited, in order of first citation.
          - invalid_citations: list of unrecognized reference strings.
    """
    found_markers = [m.group(1) or m.group(2) for m in CHUNK_MARKER_PATTERN.finditer(answer)]
    all_raw_ids = list(declared_citations) + found_markers

    valid_ids: list[UUID] = []
    seen_valid: set[UUID] = set()
    invalid_ids: list[str] = []
    seen_invalid: set[str] = set()

    for raw_id in all_raw_ids:
        raw_clean = str(raw_id).strip()
        resolved = _resolve_reference(raw_clean, label_map)
        if resolved is not None:
            if resolved not in seen_valid:
                seen_valid.add(resolved)
                valid_ids.append(resolved)
        elif raw_clean not in seen_invalid:
            seen_invalid.add(raw_clean)
            invalid_ids.append(raw_clean)

    def _replace_marker(match: re.Match[str]) -> str:
        resolved = _resolve_reference(match.group(1) or match.group(2), label_map)
        return f"[[chunk:{resolved}]]" if resolved is not None else ""

    sanitized_answer = CHUNK_MARKER_PATTERN.sub(_replace_marker, answer)
    # Clean up any leftover double spaces from stripped markers
    sanitized_answer = re.sub(r" +", " ", sanitized_answer).strip()

    return sanitized_answer, valid_ids, invalid_ids


def make_snippet(text: str, max_chars: int = 240) -> tuple[str, bool]:
    """Create a snippet cut at a word boundary strictly as an exact prefix of text.

    Args:
        text: Full chunk text.
        max_chars: Maximum character limit.

    Returns:
        Tuple of (snippet, is_truncated).
    """
    if len(text) <= max_chars:
        return text, False

    # Cut up to max_chars
    candidate = text[:max_chars]
    # Find last word boundary
    last_space = candidate.rfind(" ")
    if last_space > 0:
        snippet = candidate[:last_space]
    else:
        snippet = candidate

    return snippet, True


def resolve_citations(
    valid_ids: list[UUID],
    bundle: ContextBundle,
    max_chars: int = 240,
) -> list[Citation]:
    """Resolve validated chunk UUIDs to Citation objects with stored chunk text provenance.

    Args:
        valid_ids: List of validated chunk UUIDs.
        bundle: ContextBundle containing stored chunk metadata and text.
        max_chars: Snippet character limit.

    Returns:
        List of Citation models.
    """
    item_map = {item.chunk_id: item for item in bundle.items}
    citations: list[Citation] = []

    for cid in valid_ids:
        if cid in item_map:
            item = item_map[cid]
            snippet, truncated = make_snippet(item.text, max_chars=max_chars)
            citations.append(
                Citation(
                    chunk_id=item.chunk_id,
                    document_id=item.document_id,
                    document_title=item.document_title,
                    source_uri=item.source_uri,
                    page=item.page,
                    section=item.section,
                    snippet=snippet,
                    snippet_truncated=truncated,
                )
            )

    return citations
