"""Token counting protocols and lightweight implementations."""

import math
from typing import Protocol, cast


class TokenCounter(Protocol):
    """Protocol for counting tokens in text."""

    def count_tokens(self, text: str) -> int:
        """Return the number of tokens in the given text."""
        ...


class ApproxTokenCounter:
    """Lightweight token counter estimating tokens as ceil(len(text) / 4)."""

    def count_tokens(self, text: str) -> int:
        """Estimate token count based on character length."""
        if not text:
            return 0
        return math.ceil(len(text) / 4)


def counter_for(embedder: object) -> TokenCounter:
    """Return the embedder itself when it can count its own tokens, else the approximation.

    Chunk sizes only mean something in the embedder's tokens (audit M7). Fakes and any adapter
    without ``count_tokens`` keep the cheap character estimate.
    """
    if callable(getattr(embedder, "count_tokens", None)):
        return cast(TokenCounter, embedder)
    return ApproxTokenCounter()


def embedder_input_limit(embedder: object) -> int | None:
    """The embedder's maximum input length in tokens, if it reports one."""
    limit = getattr(embedder, "max_input_tokens", None)
    return limit if isinstance(limit, int) and limit > 0 else None
