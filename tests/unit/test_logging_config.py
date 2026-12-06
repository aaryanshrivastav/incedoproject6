"""Unit tests for LOG_LEVEL being applied to the kb loggers (audit M10)."""

import logging
from collections.abc import Iterator

import pytest

from kb.logging_config import configure_logging


@pytest.fixture
def restore_kb_logger() -> Iterator[None]:
    """Put the kb logger back the way it was, so other tests are not affected."""
    names = (
        "kb",
        "httpx",
        "httpcore",
        "presidio-analyzer",
        "presidio-anonymizer",
        "decision_process",
        "spacy",
    )
    before = {n: logging.getLogger(n).level for n in names}
    yield
    for n, lvl in before.items():
        logging.getLogger(n).setLevel(lvl)


@pytest.mark.parametrize(
    ("name", "expected"), [("debug", logging.DEBUG), (" warning ", logging.WARNING)]
)
def test_level_is_applied_case_and_space_insensitively(
    name: str, expected: int, restore_kb_logger: None
) -> None:
    """LOG_LEVEL values are normalised, then applied to the kb logger hierarchy."""
    configure_logging(name)
    assert logging.getLogger("kb").level == expected
    assert logging.getLogger("kb.retrieval.hybrid").getEffectiveLevel() == expected


def test_unknown_level_fails_fast(restore_kb_logger: None) -> None:
    """A typo in LOG_LEVEL is rejected with a message naming the valid levels."""
    with pytest.raises(ValueError, match="LOG_LEVEL must be one of"):
        configure_logging("VERBOSE")


def test_create_app_applies_log_level(restore_kb_logger: None) -> None:
    """Building the app applies LOG_LEVEL from settings."""
    from kb.api.app import create_app
    from kb.config import Settings
    from kb.llm.fakes import FakeEmbedder

    settings = Settings(
        DATABASE_URL="postgresql+psycopg://u:p@localhost:5432/db",
        REDIS_URL="redis://localhost:6379/0",
        JWT_SECRET="test-secret-key-minimum-32-chars",
        EMBEDDING_DIM=768,
        LOG_LEVEL="ERROR",
    )
    create_app(settings, embedder=FakeEmbedder(dimension=768))
    assert logging.getLogger("kb").level == logging.ERROR


@pytest.mark.parametrize("level", ["INFO", "DEBUG"])
def test_httpx_and_httpcore_stay_at_warning_so_per_call_lines_do_not_appear(
    level: str, restore_kb_logger: None, caplog: pytest.LogCaptureFixture
) -> None:
    """An INFO-level app does not emit httpx's one-line-per-request logs (audit L6)."""
    configure_logging(level)

    assert logging.getLogger("httpx").level == logging.WARNING
    assert logging.getLogger("httpcore").level == logging.WARNING
    with caplog.at_level(logging.DEBUG):
        logging.getLogger("httpx").info('HTTP Request: POST http://localhost:11434 "200 OK"')
        logging.getLogger("kb.llm").info("kb info still appears")
    assert "HTTP Request" not in caplog.text
    assert "kb info still appears" in caplog.text


@pytest.mark.parametrize(
    "name", ["presidio-analyzer", "presidio-anonymizer", "decision_process", "spacy"]
)
def test_pii_libraries_stay_at_warning_even_at_debug(name: str, restore_kb_logger: None) -> None:
    """The PII engine's own loggers never inherit DEBUG (audit phase 5, F13)."""
    configure_logging("DEBUG")

    assert logging.getLogger(name).level == logging.WARNING


def test_redacting_at_debug_logs_no_raw_pii(
    restore_kb_logger: None, caplog: pytest.LogCaptureFixture
) -> None:
    """With LOG_LEVEL=DEBUG, the real Presidio engine writes none of the text it redacts.

    Presidio's analyzer logs the words around each match at DEBUG ("Context list is: ...").
    Needs `make setup-nlp`.
    """
    from kb.guardrails.pii import PresidioRedactor

    email, ssn = "zed.audit@northwind.com", "536-22-8841"
    redactor = PresidioRedactor(entities=["EMAIL_ADDRESS", "US_SSN"], score_threshold=0.4)
    configure_logging("DEBUG")

    with caplog.at_level(logging.DEBUG):
        result = redactor.redact(f"contact {email} about SSN {ssn} for the form")

    assert email not in result.text and ssn not in result.text
    assert email not in caplog.text
    assert ssn not in caplog.text
    assert "northwind" not in caplog.text
