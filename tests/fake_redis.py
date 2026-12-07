"""A tiny in-memory stand-in for the Redis calls the caches make (unit tests, no container)."""

import fnmatch
from collections.abc import AsyncIterator
from typing import Any


class FakeRedis:
    """Strings and sorted sets only; ``fail`` makes every call raise like a dead server."""

    def __init__(self, *, fail: bool = False) -> None:
        self.kv: dict[str, str] = {}
        self.zsets: dict[str, dict[str, float]] = {}
        self.ttls: dict[str, int] = {}
        self.fail = fail
        self.calls = 0

    def _check(self) -> None:
        self.calls += 1
        if self.fail:
            raise ConnectionError("redis is down")

    async def get(self, key: str) -> str | None:
        self._check()
        return self.kv.get(key)

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self._check()
        self.kv[key] = value
        if ex is not None:
            self.ttls[key] = ex
        return True

    async def delete(self, *keys: str) -> int:
        self._check()
        removed = 0
        for key in keys:
            removed += int(self.kv.pop(key, None) is not None)
            removed += int(self.zsets.pop(key, None) is not None)
        return removed

    async def zadd(self, name: str, mapping: dict[str, float]) -> int:
        self._check()
        self.zsets.setdefault(name, {}).update(mapping)
        return len(mapping)

    async def zrem(self, name: str, *members: str) -> int:
        self._check()
        zset = self.zsets.get(name, {})
        return sum(int(zset.pop(m, None) is not None) for m in members)

    async def zcard(self, name: str) -> int:
        self._check()
        return len(self.zsets.get(name, {}))

    async def zremrangebyscore(self, name: str, low: Any, high: float) -> int:
        self._check()
        zset = self.zsets.get(name, {})
        doomed = [m for m, score in zset.items() if score <= high]
        for member in doomed:
            del zset[member]
        return len(doomed)

    async def zrange(self, name: str, start: int, stop: int) -> list[str]:
        self._check()
        ordered = [m for m, _ in sorted(self.zsets.get(name, {}).items(), key=lambda kv: kv[1])]
        return ordered[start : stop + 1]

    async def scan_iter(self, match: str = "*", count: int = 100) -> AsyncIterator[str]:
        self._check()
        for key in list(self.kv):
            if fnmatch.fnmatch(key, match):
                yield key
