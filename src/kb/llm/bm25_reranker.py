"""Real Okapi BM25 + phrase-proximity reranker (zero external SDK dependencies)."""

import math
import re

from kb.domain.protocols import RerankerProtocol, ScoredCandidate

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Reranker(RerankerProtocol):
    """Okapi BM25 reranker with exact-phrase bonus over candidate passages."""

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        phrase_boost: float = 0.5,
        model_name: str = "okapi-bm25",
    ) -> None:
        self.k1 = k1
        self.b = b
        self.phrase_boost = phrase_boost
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        """Return the reranker identifier."""
        return self._model_name

    async def rerank(self, query: str, candidates: list[str]) -> list[ScoredCandidate]:
        """Score and rank candidates using Okapi BM25 + normalized phrase match."""
        if not candidates:
            return []

        q_tokens = _tokenize(query)
        doc_tokens_list = [_tokenize(c) for c in candidates]
        n_docs = len(doc_tokens_list)
        avg_dl = sum(len(dt) for dt in doc_tokens_list) / n_docs if n_docs else 1.0
        avg_dl = max(avg_dl, 1.0)

        # Document frequency for query terms across candidate pool
        unique_q = set(q_tokens)
        df: dict[str, int] = {
            term: sum(1 for dt in doc_tokens_list if term in dt) for term in unique_q
        }

        q_norm = " ".join(q_tokens)
        scored: list[ScoredCandidate] = []
        raw_scores: list[float] = []

        for _idx, doc_tokens in enumerate(doc_tokens_list):
            dl = len(doc_tokens)
            tf_map: dict[str, int] = {}
            for tok in doc_tokens:
                tf_map[tok] = tf_map.get(tok, 0) + 1

            bm25_score = 0.0
            for term in unique_q:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avg_dl))
                bm25_score += idf * ((tf * (self.k1 + 1.0)) / denom)

            if q_norm and q_norm in " ".join(doc_tokens):
                bm25_score += self.phrase_boost

            raw_scores.append(bm25_score)

        # Normalize to [0, 1] via sigmoid-like scaling (score / (1 + score)) so
        # REFUSAL_MIN_SCORE remains bounded in [0, 1)
        for idx, raw in enumerate(raw_scores):
            norm_score = raw / (1.0 + raw) if raw > 0.0 else 0.0
            scored.append(ScoredCandidate(index=idx, text=candidates[idx], score=norm_score))

        scored.sort(key=lambda c: (-c.score, c.index))
        return scored
