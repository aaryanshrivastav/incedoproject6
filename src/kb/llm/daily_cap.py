"""A shared daily cap on hosted model calls (D-175).

OpenRouter's free tier allows a fixed number of requests a day, counted per account and reset at
00:00 UTC. ``DailyCallCap`` counts every request this service is about to send, in one Redis
counter per UTC day shared by all processes, and refuses the request once the day's budget is
spent. The refusal happens before anything is sent, so a refused call costs the provider nothing.

Rules:

* **Every request counts**, whatever it is for (answer, rewrite, retry, guard or judge) and
  whether it then succeeds or fails, because the provider counts it the same way.
* **Fail closed.** If Redis cannot be reached the call is refused with ``ServiceBusyError``:
  without the counter the cap cannot be enforced.
* No question text, user or model id is stored: the key is the day and the value is a number.
"""

import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from redis.exceptions import RedisError

from kb.domain.protocols import DailyCapReachedError, ServiceBusyError

logger = logging.getLogger(__name__)

KEY_PREFIX = "llm_cap:"


def seconds_until_utc_midnight(now: datetime | None = None) -> int:
    """Whole seconds until the next 00:00 UTC (at least 1), when the provider resets its quota."""
    current = now or datetime.now(UTC)
    midnight = (current + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return max(1, int((midnight - current).total_seconds()))


class DailyCallCap:
    """At most ``limit`` hosted model calls per UTC day, counted in Redis.

    Args:
        redis_client: An async Redis client (``redis.asyncio``) or a compatible double.
        limit: Calls allowed per UTC day; must be at least 1.
        name: Counter name, so separate budgets cannot share a key.
        clock: Returns the current UTC time; tests inject a fixed one.

    Raises:
        ValueError: ``limit`` is below 1.
    """

    def __init__(
        self,
        redis_client: Any,
        limit: int,
        *,
        name: str = "openrouter",
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        if limit < 1:
            raise ValueError("The daily call cap must be at least 1.")
        self._redis = redis_client
        self.limit = limit
        self._name = name
        self._clock = clock

    def key(self, now: datetime | None = None) -> str:
        """The counter key for the UTC day of ``now`` (default: the current time)."""
        return f"{KEY_PREFIX}{self._name}:{(now or self._clock()):%Y%m%d}"

    async def take(self) -> None:
        """Count one call, or refuse it when the day's budget is already spent.

        Raises:
            DailyCapReachedError: This call would exceed ``limit`` for today.
            ServiceBusyError: Redis could not be reached (fail closed).
        """
        now = self._clock()
        key = self.key(now)
        try:
            async with self._redis.pipeline(transaction=True) as pipe:
                pipe.incr(key)
                # Keep the counter a little past midnight; it is never read after its day.
                pipe.expire(key, seconds_until_utc_midnight(now) + 3600)
                count, _ = await pipe.execute()
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("daily call cap: counter unavailable (%s)", type(exc).__name__)
            raise ServiceBusyError("the daily call counter is unavailable") from exc
        if int(count) > self.limit:
            logger.warning("daily call cap reached (limit=%d)", self.limit)
            raise DailyCapReachedError(f"the daily budget of {self.limit} model calls is spent")
