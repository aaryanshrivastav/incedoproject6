"""Query-embedding cache (D-152).

Key ``emb:{embedding_model_id}:{sha256(normalized query)}``. The value is the vector only,
packed as float64 and base64-coded, so no query text is stored anywhere in Redis, and the key
holds only a hash. A different embedding model, dimension or query prefix has a different
``embedding_model_id``, so it never reads another model's vectors. Any Redis failure is a
bypass: the caller embeds as usual.
"""

import base64
import hashlib
import re
import struct
import unicodedata
from typing import Any

from kb.cache.store import RedisStore
from kb.observability import metrics as obs_metrics

_SPACES = re.compile(r"\s+")


def normalize_query(text: str) -> str:
    """NFC, collapsed whitespace, trimmed: what two queries that mean the same share.

    Case and compatibility characters are kept: ``US`` and ``us``, or ``10²`` and ``102``, are
    different questions, and a cache must not answer one with the other (audit phase 7, F8).
    """
    return _SPACES.sub(" ", unicodedata.normalize("NFC", text)).strip()


def query_digest(text: str) -> str:
    """sha256 of the normalized query (hex)."""
    return hashlib.sha256(normalize_query(text).encode("utf-8")).hexdigest()


def embedding_model_id(provider: str, model: str, dimension: int, query_prefix: str = "") -> str:
    """Identify an embedding setup: provider, model, dimension and a hash of the query prefix."""
    prefix_hash = hashlib.sha256(query_prefix.encode("utf-8")).hexdigest()[:8]
    return f"{provider}.{model}.{dimension}.{prefix_hash}".replace(":", "_")


def pack_vector(vector: list[float]) -> str:
    """A vector as base64 of big-endian float64."""
    return base64.b64encode(struct.pack(f">{len(vector)}d", *vector)).decode("ascii")


def unpack_vector(value: str, dimension: int) -> list[float] | None:
    """The vector in ``value``, or None when it is malformed or has the wrong length."""
    try:
        raw = base64.b64decode(value.encode("ascii"), validate=True)
    except (ValueError, UnicodeEncodeError):
        return None
    if len(raw) != dimension * 8:
        return None
    return list(struct.unpack(f">{dimension}d", raw))


class EmbeddingCache:
    """Caches ``embed_query`` results for one embedding model id."""

    def __init__(
        self,
        redis_client: Any,
        *,
        model_id: str,
        dimension: int,
        ttl_seconds: int,
        max_keys: int,
    ) -> None:
        self.model_id = model_id
        self._dimension = dimension
        self._store = RedisStore(
            redis_client, prefix="emb:", ttl_seconds=ttl_seconds, max_keys=max_keys
        )

    def key(self, text: str) -> str:
        """The Redis key for ``text`` under this model id."""
        return self._store.key(f"{self.model_id}:{query_digest(text)}")

    async def get(self, text: str) -> list[float] | None:
        """The cached vector, or None (miss, bad value or Redis error); counts the result."""
        value = await self._store.get(self.key(text))
        if self._store.failed:
            obs_metrics.cache_request("embedding", "bypass")
            return None
        if value is None:
            obs_metrics.cache_request("embedding", "miss")
            return None
        vector = unpack_vector(value, self._dimension)
        if vector is None:
            obs_metrics.cache_request("embedding", "invalid")
            await self._store.delete(self.key(text))
            return None
        obs_metrics.cache_request("embedding", "hit")
        return vector

    async def put(self, text: str, vector: list[float]) -> None:
        """Store ``vector`` (never the text); a Redis error is swallowed and logged."""
        if len(vector) != self._dimension:
            return
        await self._store.set(self.key(text), pack_vector(vector))
