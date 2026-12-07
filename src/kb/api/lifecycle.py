"""Warm-up state behind ``/health/ready`` (7.2, D-150).

The service must not be reported ready until its models are loaded: on this CPU the first request
used to pay about 26 s for Presidio alone. ``WarmUp`` loads each component with a tiny input, twice,
so the log shows the cold and the warm time of every one. A failed or timed-out warm-up leaves the
service not ready (it is logged, never retried silently); a restart is the recovery.
"""

import asyncio
import logging
import time
import weakref
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Literal

from fastapi import FastAPI

logger = logging.getLogger(__name__)

WarmState = Literal["pending", "running", "ready", "failed"]
WarmStep = tuple[str, Callable[[], Awaitable[None]]]


@dataclass
class WarmUp:
    """Runs the warm-up steps once and records how it went.

    Attributes:
        state: ``pending`` until run, ``running`` while loading, then ``ready`` or ``failed``.
        timings: Per component, the cold (first) and warm (second) call in milliseconds.
        failed_component: The step that raised or was running at the timeout, if any.
        error: The exception class name (never its message) of a failure.
    """

    steps: list[WarmStep]
    timeout_seconds: float
    state: WarmState = "pending"
    timings: dict[str, dict[str, float]] = field(default_factory=dict)
    failed_component: str | None = None
    error: str | None = None
    _current: str | None = None

    @property
    def ready(self) -> bool:
        """True once every step has completed."""
        return self.state == "ready"

    async def run(self) -> None:
        """Run every step, bounded by ``timeout_seconds`` in total. Never raises."""
        self.state = "running"
        started = time.perf_counter()
        try:
            await asyncio.wait_for(self._run_steps(), self.timeout_seconds)
        except TimeoutError:
            self._fail(self._current, "TimeoutError")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._fail(self._current, type(exc).__name__)
        else:
            self.state = "ready"
            logger.info("warm-up finished in %.1f s", time.perf_counter() - started)

    def _fail(self, component: str | None, error: str) -> None:
        self.state = "failed"
        self.failed_component = component
        self.error = error
        logger.error(
            "warm-up failed (component=%s error=%s); the service stays not ready",
            component or "-",
            error,
        )

    async def _run_steps(self) -> None:
        for name, step in self.steps:
            self._current = name
            cold = await _timed(step)
            warm = await _timed(step)
            self.timings[name] = {"cold_ms": cold, "warm_ms": warm}
            logger.info("warm-up component=%s cold_ms=%.0f warm_ms=%.0f", name, cold, warm)
        self._current = None


async def _timed(step: Callable[[], Awaitable[None]]) -> float:
    started = time.perf_counter()
    await step()
    return (time.perf_counter() - started) * 1000.0


_APPS: "weakref.WeakSet[FastAPI]" = weakref.WeakSet()


def register_app(app: FastAPI) -> None:
    """Remember an app so ``begin_shutdown`` can reach it from a signal handler."""
    _APPS.add(app)


def begin_shutdown() -> int:
    """Mark every registered app not ready and closed to new work; returns how many.

    Called by ``kb serve`` the moment SIGTERM or SIGINT arrives, before uvicorn closes its
    listeners and waits for in-flight requests (D-150). Safe to call more than once.
    """
    count = 0
    for app in list(_APPS):
        app.state.shutting_down = True
        count += 1
    return count
