"""``kb serve``: run the API with graceful shutdown (7.2, D-150).

On SIGTERM or SIGINT the server first marks the app not ready and closed to new ``/v1`` work, so a
load balancer stops sending traffic, then uvicorn closes its listeners and waits up to
``SHUTDOWN_GRACE_SECONDS`` for in-flight requests and streams. Whatever is still running after that
is cancelled: a cancelled stream stores no assistant message and releases its slots. The app's
lifespan then drains the online-evaluation queue, flushes the trace exporter and closes the
database and Redis pools.
"""

import logging
from types import FrameType

import uvicorn

from kb.api.lifecycle import begin_shutdown
from kb.config import Settings

logger = logging.getLogger(__name__)


class GracefulServer(uvicorn.Server):
    """A uvicorn server that stops reporting ready before it stops accepting connections."""

    def request_shutdown(self) -> None:
        """Start a graceful shutdown without a signal (tests, and a signal-free embedding)."""
        begin_shutdown()
        self.should_exit = True

    def handle_exit(self, sig: int, frame: FrameType | None) -> None:
        """Mark apps not ready, then let uvicorn start its own shutdown."""
        begin_shutdown()
        logger.warning("signal %s received: not ready, finishing in-flight requests", sig)
        super().handle_exit(sig, frame)


def build_server(settings: Settings, host: str, port: int) -> GracefulServer:
    """A server for ``kb.api.app:create_app`` with the configured shutdown grace period."""
    config = uvicorn.Config(
        "kb.api.app:create_app",
        factory=True,
        host=host,
        port=port,
        # psycopg's async mode needs the selector loop on Windows; harmless elsewhere.
        loop="asyncio:SelectorEventLoop",
        timeout_graceful_shutdown=max(1, int(settings.SHUTDOWN_GRACE_SECONDS)),
        log_level=settings.LOG_LEVEL.lower(),
    )
    return GracefulServer(config)


def run(settings: Settings, host: str, port: int) -> None:
    """Serve until a stop signal arrives, then shut down gracefully."""
    build_server(settings, host, port).run()


__all__ = ["GracefulServer", "build_server", "run"]
