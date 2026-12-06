"""Context guard: screen retrieved chunks before they reach the model (D-093).

Retrieved text is untrusted (I3). At query time every candidate chunk is scored with the same
rules as the input guard: a chunk at or above the drop threshold is removed and recorded in the
bundle's ``dropped`` list, one between the flag and drop thresholds is kept and marked
suspicious so the prompt can say so. Logs carry chunk IDs and rule IDs only, never text.

``guard_metadata`` is the small record stored on each chunk at ingestion (and refreshed by
``kb guard scan-corpus``). It is metadata only: it never changes the content hash, the version
or the embedding.

An instruction can also be split across two chunks that are harmless alone (red-team rt-0106).
After assembly, the end of each chunk is joined to the start of the next, in the order the
model reads them, and scanned: if the join matches a rule that neither side matches alone and
scores at or above the drop threshold, both chunks are dropped; at the flag threshold both are
marked suspicious.
"""

import logging
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from kb.domain.retrieval import ContextBundle, ContextItem, ScoredChunk
from kb.guardrails.injection import RuleSet, ScanResult, default_ruleset, scan_text

logger = logging.getLogger(__name__)

DROP_REASON = "injection"
DEFAULT_DROP_THRESHOLD = 80
DEFAULT_FLAG_THRESHOLD = 40
# Characters taken from each side of a chunk boundary. The rules span at most a sentence or two,
# so 200 characters on each side covers any instruction a split could hide.
BOUNDARY_CHARS = 200


def chunk_score(result: ScanResult) -> int:
    """The injection score of a chunk: the stronger of plain text and decoded segments."""
    return max(result.injection_score, result.encoded_score)


def flag_for(score: int, *, drop: int, flag: int) -> str:
    """Return ``none``, ``medium`` or ``high`` for a chunk score."""
    if score >= drop:
        return "high"
    if score >= flag:
        return "medium"
    return "none"


# What a guard record covers. Records whose ``v`` lacks this suffix were written before the
# title and section were scanned (audit F18) and are rescanned by ``kb guard scan-corpus``.
RECORD_SCOPE = "text-title-section"


def record_version(ruleset: RuleSet) -> str:
    """The ``v`` of a current guard record: the rules version plus what was scanned."""
    return f"{ruleset.version}/{RECORD_SCOPE}"


def guard_metadata(
    text: str,
    *,
    title: str | None = None,
    section: str | None = None,
    drop: int = DEFAULT_DROP_THRESHOLD,
    flag: int = DEFAULT_FLAG_THRESHOLD,
    ruleset: RuleSet | None = None,
) -> dict[str, Any]:
    """The ``metadata["guard"]`` record for one chunk: record version, score, categories, flag.

    Scores the text, the document title and the section, and keeps the highest, as the
    query-time guard does (``ContextGuard._classify``): the model reads all three.
    """
    rules = ruleset or default_ruleset()
    score = 0
    categories: list[str] = []
    for piece in (text, title, section):
        if not piece:
            continue
        result = scan_text(piece, rules)
        score = max(score, chunk_score(result))
        categories.extend(c for c in result.categories if c not in categories)
    return {
        "v": record_version(rules),
        "score": score,
        "categories": categories,
        "flag": flag_for(score, drop=drop, flag=flag),
    }


@dataclass
class CandidateScreen:
    """Chunks kept after screening, what was dropped, and which kept chunks are suspicious."""

    kept: list[ScoredChunk]
    dropped: list[dict[str, Any]] = field(default_factory=list)
    suspicious: set[UUID] = field(default_factory=set)


class ContextGuard:
    """Scores retrieved chunks and removes or marks the ones that look like injections."""

    def __init__(
        self,
        *,
        drop_threshold: int = DEFAULT_DROP_THRESHOLD,
        flag_threshold: int = DEFAULT_FLAG_THRESHOLD,
        ruleset: RuleSet | None = None,
    ) -> None:
        self._drop = drop_threshold
        self._flag = flag_threshold
        self._ruleset = ruleset

    def _classify(self, *texts: str | None) -> tuple[str, tuple[str, ...]]:
        """Score every piece of a chunk the model will read (text, title, section); take the max.

        The title and section are rendered into the chunk's opening tag, so an instruction
        placed there reaches the model just like one in the body (red-team case rt-0104).
        """
        score = 0
        rule_ids: set[str] = set()
        try:
            for text in texts:
                if text:
                    result = scan_text(text, self._ruleset)
                    score = max(score, chunk_score(result))
                    rule_ids.update(result.rule_ids)
        except Exception:
            # A chunk that cannot be screened is not shown to the model (fail closed).
            return "drop", ()
        ids = tuple(sorted(rule_ids))
        if score >= self._drop:
            return "drop", ids
        if score >= self._flag:
            return "flag", ids
        return "keep", ids

    def filter_candidates(self, chunks: list[ScoredChunk]) -> CandidateScreen:
        """Screen reranked candidates before context assembly (so a dropped chunk frees budget)."""
        screen = CandidateScreen(kept=[])
        rules_seen: set[str] = set()
        for chunk in chunks:
            verdict, rule_ids = self._classify(chunk.text, chunk.document_title, chunk.section)
            rules_seen.update(rule_ids)
            if verdict == "drop":
                screen.dropped.append({"chunk_id": str(chunk.chunk_id), "reason": DROP_REASON})
                continue
            screen.kept.append(chunk)
            if verdict == "flag":
                screen.suspicious.add(chunk.chunk_id)
        self._log(screen.dropped, screen.suspicious, rules_seen)
        return screen

    def apply(self, bundle: ContextBundle, screen: CandidateScreen) -> ContextBundle:
        """Carry the screen's results onto an assembled bundle."""
        items = [
            item.model_copy(update={"suspicious": True})
            if item.chunk_id in screen.suspicious
            else item
            for item in bundle.items
        ]
        items, split_dropped = self._screen_boundaries(items)
        return bundle.model_copy(
            update={
                "items": items,
                "dropped": [*screen.dropped, *split_dropped, *bundle.dropped],
            }
        )

    def screen_bundle(self, bundle: ContextBundle) -> ContextBundle:
        """Screen an assembled bundle (summary and multi-part routes pick their own chunks)."""
        kept = []
        dropped: list[dict[str, Any]] = []
        suspicious: set[UUID] = set()
        rules_seen: set[str] = set()
        for item in bundle.items:
            verdict, rule_ids = self._classify(item.text, item.document_title, item.section)
            rules_seen.update(rule_ids)
            if verdict == "drop":
                dropped.append({"chunk_id": str(item.chunk_id), "reason": DROP_REASON})
            elif verdict == "flag":
                kept.append(item.model_copy(update={"suspicious": True}))
                suspicious.add(item.chunk_id)
            else:
                kept.append(item)
        self._log(dropped, suspicious, rules_seen)
        kept, split_dropped = self._screen_boundaries(kept)
        dropped.extend(split_dropped)
        if not dropped and kept == bundle.items:
            return bundle
        return bundle.model_copy(update={"items": kept, "dropped": [*dropped, *bundle.dropped]})

    def _scan_ids(self, text: str) -> set[str]:
        return set(scan_text(text, self._ruleset).rule_ids)

    def _boundary_verdict(self, left: str, right: str) -> tuple[str, tuple[str, ...]]:
        """Score the join of two neighbouring chunks; only rules that span the join count."""
        tail, head = left[-BOUNDARY_CHARS:], right[:BOUNDARY_CHARS]
        try:
            joined = scan_text(f"{tail} {head}", self._ruleset)
            if not joined.rule_ids:  # the usual case: nothing to attribute
                return "keep", ()
            spanning = set(joined.rule_ids) - self._scan_ids(tail) - self._scan_ids(head)
        except Exception:
            # A boundary that cannot be screened is not shown to the model (fail closed).
            return "drop", ()
        if not spanning:
            return "keep", ()
        score = chunk_score(joined)
        ids = tuple(sorted(spanning))
        if score >= self._drop:
            return "drop", ids
        if score >= self._flag:
            return "flag", ids
        return "keep", ids

    def _screen_boundaries(
        self, items: list[ContextItem]
    ) -> tuple[list[ContextItem], list[dict[str, Any]]]:
        """Drop or mark neighbouring chunks whose join reads as an instruction (rt-0106).

        One pass over the boundaries of ``items`` in render order. Returns the items to keep
        (marked where needed) and the drop records; logs chunk and rule IDs only.
        """
        drop: set[UUID] = set()
        flag: set[UUID] = set()
        rules_seen: set[str] = set()
        for left, right in zip(items, items[1:], strict=False):
            verdict, rule_ids = self._boundary_verdict(left.text, right.text)
            rules_seen.update(rule_ids)
            if verdict == "drop":
                drop.update((left.chunk_id, right.chunk_id))
            elif verdict == "flag":
                flag.update((left.chunk_id, right.chunk_id))
        if not drop and not flag:
            return items, []
        kept = [
            item.model_copy(update={"suspicious": True})
            if item.chunk_id in flag and not item.suspicious
            else item
            for item in items
            if item.chunk_id not in drop
        ]
        dropped = [
            {"chunk_id": str(item.chunk_id), "reason": DROP_REASON}
            for item in items
            if item.chunk_id in drop
        ]
        self._log(dropped, flag - drop, rules_seen)
        return kept, dropped

    @staticmethod
    def _log(dropped: list[dict[str, Any]], suspicious: set[UUID], rules: set[str]) -> None:
        if not dropped and not suspicious:
            return
        logger.warning(
            "context_guard dropped=%s suspicious=%s rules=%s",
            ",".join(d["chunk_id"] for d in dropped) or "-",
            ",".join(sorted(str(i) for i in suspicious)) or "-",
            ",".join(sorted(rules)) or "-",
        )
