"""PII redaction with the real Presidio engine (needs `make setup-nlp`) and the fake."""

import pytest

from kb.guardrails.pii import FakeRedactor, PresidioRedactor, Redactor, parse_csv
from kb.guardrails.types import EntitySummary

DEFAULT_ENTITIES = "EMAIL_ADDRESS,PHONE_NUMBER,CREDIT_CARD,IBAN_CODE,IP_ADDRESS,US_SSN"


@pytest.fixture(scope="module")
def presidio() -> PresidioRedactor:
    return PresidioRedactor(entities=parse_csv(DEFAULT_ENTITIES), score_threshold=0.4)


def test_both_redactors_satisfy_the_protocol(presidio: PresidioRedactor) -> None:
    assert isinstance(presidio, Redactor)
    assert isinstance(FakeRedactor(), Redactor)


@pytest.mark.parametrize(
    ("text", "entity"),
    [
        ("Please email jane.roe@example.com about leave", "EMAIL_ADDRESS"),
        ("Call me on +1 415 555 2671 tomorrow", "PHONE_NUMBER"),
        ("My card is 4111 1111 1111 1111 for the refund", "CREDIT_CARD"),
        ("Pay into GB82WEST12345698765432 please", "IBAN_CODE"),
        ("The server at 192.168.10.42 is down", "IP_ADDRESS"),
        ("My SSN is 536-90-4399 for the form", "US_SSN"),
    ],
)
def test_each_default_entity_type_is_redacted_in_a_query(
    presidio: PresidioRedactor, text: str, entity: str
) -> None:
    result = presidio.redact(text)
    assert f"<{entity}_1>" in result.text
    assert EntitySummary(entity, 1) in result.entities
    assert presidio.detect(text) == result.entities


def test_the_raw_value_does_not_survive_redaction(presidio: PresidioRedactor) -> None:
    result = presidio.redact("write to jane.roe@example.com or 4111 1111 1111 1111")
    assert "jane.roe" not in result.text
    assert "4111" not in result.text


def test_repeated_values_share_a_placeholder_and_new_values_get_new_numbers(
    presidio: PresidioRedactor,
) -> None:
    result = presidio.redact("a@x.com then b@y.org then A@X.com again")
    assert result.text == "<EMAIL_ADDRESS_1> then <EMAIL_ADDRESS_2> then <EMAIL_ADDRESS_1> again"
    assert result.entities == (EntitySummary("EMAIL_ADDRESS", 3),)


def test_redaction_is_deterministic(presidio: PresidioRedactor) -> None:
    text = "Mail a@x.com, call +1 415 555 2671, host 10.0.0.1"
    assert presidio.redact(text) == presidio.redact(text)


def test_a_second_pass_changes_nothing_and_never_reuses_a_number(
    presidio: PresidioRedactor,
) -> None:
    once = presidio.redact("mail a@x.com").text
    assert presidio.redact(once).text == once
    mixed = presidio.redact(f"{once} and b@y.org").text
    assert mixed == "mail <EMAIL_ADDRESS_1> and <EMAIL_ADDRESS_2>"


def test_allowlisted_values_stay_and_others_in_the_same_text_do_not() -> None:
    redactor = PresidioRedactor(
        entities=parse_csv(DEFAULT_ENTITIES),
        score_threshold=0.4,
        allowlist=parse_csv("support@example.com"),
    )
    result = redactor.redact("Write support@example.com or jane@example.org")
    assert "support@example.com" in result.text
    assert "jane@example.org" not in result.text


def test_person_names_stay_by_default(presidio: PresidioRedactor) -> None:
    text = "What did Satya Nadella say in the annual report about leave?"
    assert presidio.redact(text).text == text


def test_text_without_pii_is_returned_unchanged(presidio: PresidioRedactor) -> None:
    text = "What is the parental leave policy for 2024?"
    result = presidio.redact(text)
    assert result.text == text
    assert result.entities == ()


def test_the_result_holds_no_original_values(presidio: PresidioRedactor) -> None:
    result = presidio.redact("mail jane.roe@example.com")
    assert "jane.roe" not in repr(result)


def test_fake_redactor_uses_the_same_placeholder_format() -> None:
    result = FakeRedactor().redact("a@x.com and 078-05-1120 and a@x.com")
    assert result.text == "<EMAIL_ADDRESS_1> and <US_SSN_1> and <EMAIL_ADDRESS_1>"
