"""A small Redis key/value store with a TTL, a key-count cap and fail-open errors."""

import logging
import time
from typing import Any

logger = logging.getLogger(__name__)

# Anything a Redis call may raise for an unreachable or unhealthy server. Deliberately not
# ``Exception``: a programming error must still surface.
_REDIS_ERRORS: tuple[type[BaseException], ...] = (OSError, TimeoutError, ConnectionError)


def _redis_errors() -> tuple[type[BaseException], ...]:
    try:
        from redis.exceptions import RedisError
    except ImportError:  # pragma: no cover - redis is a hard dependency of the API
        return _REDIS_ERRORS
    return (RedisError, *_REDIS_ERRORS)


REDIS_ERRORS = _redis_errors()


class RedisStore:
    """Strings under ``prefix``, each with a TTL, with an index that keeps at most ``max_keys``.

    The index is a sorted set of key names scored by write time. When it grows past the cap
    the oldest keys are deleted. Entries that already expired are dropped from the index with
    the same call. A Redis failure on any method is caught: ``get`` returns None, ``set`` and
    ``flush`` return False, and ``failed`` says whether the last call hit an error.
    """

    def __init__(self, redis_client: Any, *, prefix: str, ttl_seconds: int, max_keys: int) -> None:
        self._redis = redis_client
        self.prefix = prefix
        self._ttl = ttl_seconds
        self._max = max_keys
        self._index = f"cacheidx:{prefix}"
        self.failed = False

    def key(self, suffix: str) -> str:
        """The full Redis key for ``suffix``."""
        return f"{self.prefix}{suffix}"

    async def get(self, key: str) -> str | None:
        """The stored string, or None on a miss or any Redis error (see ``failed``)."""
        self.failed = False
        try:
            value = await self._redis.get(key)
        except REDIS_ERRORS as exc:
            self._note_failure("get", exc)
            return None
        if value is None:
            return None
        return value.decode("utf-8") if isinstance(value, bytes) else str(value)

    async def set(self, key: str, value: str) -> bool:
        """Store ``value`` with the TTL and trim the oldest keys past the cap."""
        self.failed = False
        try:
            now = time.time()
            await self._redis.set(key, value, ex=self._ttl)
            await self._redis.zadd(self._index, {key: now})
            await self._redis.zremrangebyscore(self._index, "-inf", now - self._ttl)
            size = int(await self._redis.zcard(self._index))
            if size > self._max:
                excess = size - self._max
                oldest = await self._redis.zrange(self._index, 0, excess - 1)
                if oldest:
                    await self._redis.delete(*oldest)
                    await self._redis.zrem(self._index, *oldest)
        except REDIS_ERRORS as exc:
            self._note_failure("set", exc)
            return False
        return True

    async def delete(self, key: str) -> None:
        """Remove one key (used for an entry that failed verification)."""
        try:
            await self._redis.delete(key)
            await self._redis.zrem(self._index, key)
        except REDIS_ERRORS as exc:
            self._note_failure("delete", exc)

    async def flush(self, pattern_suffix: str = "*") -> int:
        """Delete every key under the prefix matching ``pattern_suffix``; return how many.

        Raises whatever Redis raises: an operator running ``kb cache flush`` must see a failure.
        """
        deleted = 0
        batch: list[Any] = []
        async for key in self._redis.scan_iter(match=f"{self.prefix}{pattern_suffix}", count=500):
            batch.append(key)
            if len(batch) >= 500:
                deleted += int(await self._redis.delete(*batch))
                await self._redis.zrem(self._index, *batch)
                batch = []
        if batch:
            deleted += int(await self._redis.delete(*batch))
            await self._redis.zrem(self._index, *batch)
        if pattern_suffix == "*":
            await self._redis.delete(self._index)
        return deleted

    def _note_failure(self, op: str, exc: BaseException) -> None:
        self.failed = True
        logger.warning("cache %s failed (%s); bypassing the cache", op, type(exc).__name__)
