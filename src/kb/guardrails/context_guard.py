"""Context guard: screen retrieved chunks before they reach the model (D-093).

Retrieved text is untrusted (I3). At query time every candidate chunk is scored with the same
rules as the input guard: a chunk at or above the drop threshold is removed and recorded in the
bundle's ``dropped`` list, one between the flag and drop thresholds is kept and marked
suspicious so the prompt can say so. Logs carry chunk IDs and rule IDs only, never text.

``guard_metadata`` is the small record stored on each chunk at ingestion (and refreshed by
``kb guard scan-corpus``). It is metadata only: it never changes the content hash, the version
or the embedding.
"""

import logging
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from kb.domain.retrieval import ContextBundle, ScoredChunk
from kb.guardrails.injection import RuleSet, ScanResult, default_ruleset, scan_text

logger = logging.getLogger(__name__)

DROP_REASON = "injection"
DEFAULT_DROP_THRESHOLD = 80
DEFAULT_FLAG_THRESHOLD = 40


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


def guard_metadata(
    text: str,
    *,
    drop: int = DEFAULT_DROP_THRESHOLD,
    flag: int = DEFAULT_FLAG_THRESHOLD,
    ruleset: RuleSet | None = None,
) -> dict[str, Any]:
    """The ``metadata["guard"]`` record for one chunk: rules version, score, categories, flag."""
    rules = ruleset or default_ruleset()
    result = scan_text(text, rules)
    score = chunk_score(result)
    return {
        "v": rules.version,
        "score": score,
        "categories": list(result.categories),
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
        return bundle.model_copy(
            update={"items": items, "dropped": [*screen.dropped, *bundle.dropped]}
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
        if not dropped and not suspicious:
            return bundle
        return bundle.model_copy(update={"items": kept, "dropped": [*dropped, *bundle.dropped]})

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
