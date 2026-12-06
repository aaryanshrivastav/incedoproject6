"""Apply LOG_LEVEL to the application's loggers (audit M10).

Before this, nothing configured logging, so INFO logs from ``kb.*`` (access log, retrieval
timings) were dropped under uvicorn and LOG_LEVEL was ignored. Call ``configure_logging`` once
at startup: from ``create_app`` for the API and from the CLI callback for commands.

Invariant I4 applies: the INFO logs in this codebase record route templates, IDs, counts and
timings, never raw query text or document content.
"""

import logging

VALID_LEVELS: tuple[str, ...] = ("CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG")
# Third-party HTTP clients log one INFO line per request (every Ollama call). Keep them at
# WARNING so INFO stays readable; failures still show (audit L6).
_NOISY_LOGGERS: tuple[str, ...] = ("httpx", "httpcore")
# The PII engine logs the text it inspects at DEBUG (Presidio's "Context list is: ..." holds the
# words around each match). Pinned to WARNING at every LOG_LEVEL so raw PII never reaches a log
# (I4, audit phase 5 F13). "decision_process" is Presidio's tracer.
_PII_LOGGERS: tuple[str, ...] = (
    "presidio-analyzer",
    "presidio-anonymizer",
    "decision_process",
    "spacy",
)
_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def configure_logging(level: str) -> None:
    """Set the ``kb`` logger hierarchy to ``level`` and give it a handler if none exists.

    Raises ValueError for an unknown level, so a typo in LOG_LEVEL fails at startup.
    """
    name = level.strip().upper()
    if name not in VALID_LEVELS:
        raise ValueError(f"LOG_LEVEL must be one of {', '.join(VALID_LEVELS)}, got {level!r}")
    logging.basicConfig(level=name, format=_LOG_FORMAT)
    logging.getLogger("kb").setLevel(name)
    for noisy in (*_NOISY_LOGGERS, *_PII_LOGGERS):
        logging.getLogger(noisy).setLevel(logging.WARNING)
