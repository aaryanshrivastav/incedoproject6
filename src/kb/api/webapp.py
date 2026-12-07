"""Serve the built web app from the API process (7.4, D-156).

Enabled by ``SERVE_WEB``. It adds no route: ``errors.register_exception_handlers`` asks
``app.state.web_fallback`` first when a request matches nothing (a 404), so every real route, its
405 and its JSON error envelope behave exactly as before. A request is served as a web file only
when it is a GET or HEAD outside the API prefixes; anything under ``/v1``, ``/health``,
``/metrics``, ``/docs``, ``/redoc`` or ``/openapi.json`` that matches no route keeps the JSON 404.

Files come only from ``WEB_DIST_DIR``: the resolved path must stay inside it, dotfiles, parent
segments, backslashes and NUL are refused, and a missing file with an extension is a 404 (never
``index.html``, so a broken asset URL is not hidden). An extensionless path gets the SPA's
``index.html``. Hashed ``assets/*`` are cached for a year; ``index.html`` and the rest are
``no-cache``.

The Content-Security-Policy follows Google Identity Services' own guidance (see docs/SECURITY.md)
and adds the Google origins only when ``GOOGLE_CLIENT_ID`` is set.
"""

from __future__ import annotations

import logging
from pathlib import Path

from starlette.requests import Request
from starlette.responses import FileResponse, Response

from kb.config import Settings

logger = logging.getLogger(__name__)

API_PREFIXES = ("/v1", "/health", "/metrics", "/docs", "/redoc", "/openapi.json")
ASSET_CACHE = "public, max-age=31536000, immutable"
NO_CACHE = "no-cache"

# https://developers.google.com/identity/gsi/web/guides/client-library (Content Security Policy)
GSI_SCRIPT = "https://accounts.google.com/gsi/client"
GSI_PARENT = "https://accounts.google.com/gsi/"
GSI_STYLE = "https://accounts.google.com/gsi/style"


def is_api_path(path: str) -> bool:
    """True for a path the API owns (so an unknown one must stay a JSON 404)."""
    return any(path == prefix or path.startswith(prefix + "/") for prefix in API_PREFIXES)


def content_security_policy(google: bool) -> str:
    """The CSP for web responses; Google's documented origins are added only with Google sign-in."""
    script = ["'self'"]
    connect = ["'self'"]
    style = ["'self'"]
    frame = ["'none'"]
    if google:
        script.append(GSI_SCRIPT)
        connect.append(GSI_PARENT)
        style.append(GSI_STYLE)
        frame = [GSI_PARENT]
    directives = [
        "default-src 'self'",
        f"script-src {' '.join(script)}",
        f"connect-src {' '.join(connect)}",
        f"style-src {' '.join(style)}",
        f"frame-src {' '.join(frame)}",
        "img-src 'self' data:",
        "font-src 'self' data:",
        "object-src 'none'",
        "base-uri 'self'",
        "form-action 'self'",
        "frame-ancestors 'none'",
    ]
    return "; ".join(directives)


class WebApp:
    """Answers GET/HEAD requests for the built web app, or returns None to leave them alone."""

    def __init__(self, dist_dir: Path, *, google: bool) -> None:
        self.root = dist_dir.resolve()
        self.index = self.root / "index.html"
        self.csp = content_security_policy(google)
        self.google = google

    def _headers(self, cache: str) -> dict[str, str]:
        headers = {"Cache-Control": cache, "Content-Security-Policy": self.csp}
        if self.google:
            # Google asks for strict-origin-when-cross-origin: gsi/client is a cross-origin load.
            headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return headers

    def _safe(self, path: str) -> Path | None:
        """The file for a request path, or None when it is unsafe or outside the web directory."""
        if "\x00" in path or "\\" in path:
            return None
        segments = [s for s in path.split("/") if s]
        if any(s == ".." or s.startswith(".") for s in segments):
            return None
        candidate = self.root.joinpath(*segments).resolve()
        if candidate != self.root and not candidate.is_relative_to(self.root):
            return None
        return candidate

    def __call__(self, request: Request) -> Response | None:
        path = request.url.path
        if request.method not in ("GET", "HEAD") or is_api_path(path):
            return None
        candidate = self._safe(path)
        if candidate is None:
            return None
        if candidate.is_file():
            cache = ASSET_CACHE if path.startswith("/assets/") else NO_CACHE
            return FileResponse(candidate, headers=self._headers(cache))
        last = path.rstrip("/").rsplit("/", 1)[-1]
        if "." in last:
            return None  # a missing file is a 404, not the app shell
        return FileResponse(self.index, headers=self._headers(NO_CACHE))


def build_web_app(settings: Settings) -> WebApp | None:
    """The web handler for ``settings``, or None when SERVE_WEB is off.

    Raises:
        RuntimeError: SERVE_WEB is on but ``WEB_DIST_DIR`` has no ``index.html`` (fail fast rather
            than serve a blank page).
    """
    if not settings.SERVE_WEB:
        return None
    dist = Path(settings.WEB_DIST_DIR)
    if not (dist / "index.html").is_file():
        raise RuntimeError(
            f"SERVE_WEB is true but {dist}/index.html does not exist; build the web app "
            "(npm --prefix web run build) or set WEB_DIST_DIR"
        )
    logger.info("serving the web app from %s", dist)
    return WebApp(dist, google=bool(settings.GOOGLE_CLIENT_ID.strip()))


__all__ = ["API_PREFIXES", "WebApp", "build_web_app", "content_security_policy", "is_api_path"]
