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


# --- audit F19: internal email domains and regional IDs (D-116) -------------------------------

REGIONAL = "EMAIL_ADDRESS,IN_AADHAAR,IN_PAN,UK_NINO"


@pytest.fixture(scope="module")
def regional() -> PresidioRedactor:
    return PresidioRedactor(entities=parse_csv(REGIONAL), score_threshold=0.4)


@pytest.mark.parametrize(
    ("text", "value", "entity"),
    [
        ("Mail john@acme.internal about leave", "john@acme.internal", "EMAIL_ADDRESS"),
        ("Mail john@corp.local about leave", "john@corp.local", "EMAIL_ADDRESS"),
        ("Ask ops@it.example.lan for access", "ops@it.example.lan", "EMAIL_ADDRESS"),
        ("My aadhaar number is 2345 6789 0124.", "2345 6789 0124", "IN_AADHAAR"),
        ("My PAN is ABCPE1234F for the tax form", "ABCPE1234F", "IN_PAN"),
        ("PAN ABCDE1234F", "ABCDE1234F", "IN_PAN"),
        ("My national insurance number is AB123456C", "AB123456C", "UK_NINO"),
        ("NI number: JG 10 37 59 A", "JG 10 37 59 A", "UK_NINO"),
    ],
)
def test_internal_emails_and_regional_ids_are_redacted(
    regional: PresidioRedactor, text: str, value: str, entity: str
) -> None:
    out = regional.redact(text)
    assert value not in out.text and f"<{entity}_1>" in out.text


@pytest.mark.parametrize(
    "text",
    [
        "The invoice ID ZX123456A was paid in March.",
        "Policy version AB 12 34 56 C was approved by the board.",
        "Order 234567890123 shipped on Monday.",
        "Reference ABCDE1234F appears in the ledger.",
        "See the HR site hr.corp.local for the forms.",
        "My Aadhaar is 2345 6789 0123.",  # fails the Aadhaar checksum: not a real number
    ],
)
def test_codes_that_only_look_like_regional_ids_are_left_alone(
    regional: PresidioRedactor, text: str
) -> None:
    assert regional.redact(text).text == text


def test_regional_ids_are_in_the_default_entity_lists_and_always_redacted() -> None:
    from kb.config import Settings

    s = Settings(
        _env_file=None, DATABASE_URL="postgresql+psycopg://kb:kb@localhost/kb", JWT_SECRET="x" * 40
    )  # type: ignore[call-arg]
    for name in ("IN_AADHAAR", "IN_PAN", "UK_NINO"):
        assert name in parse_csv(s.PII_ENTITIES_INPUT)
        assert name in parse_csv(s.OUTPUT_PII_ENTITIES)
        assert name in parse_csv(s.OUTPUT_PII_ALWAYS_REDACT)


# --- audit round 2, F5: e-mail addresses spelled out in words (D-120) --------------------------


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("Write to jane dot doe at example dot com about leave", "jane dot doe at example dot com"),
        ("Mail jane.doe at example dot com today", "jane.doe at example dot com"),
        ("Contact jane [at] example [dot] com please", "jane [at] example [dot] com"),
        ("Reach me: j.doe (at) corp (dot) co (dot) uk", "j.doe (at) corp (dot) co (dot) uk"),
    ],
)
def test_an_email_spelled_out_in_words_is_redacted(
    regional: PresidioRedactor, text: str, value: str
) -> None:
    out = regional.redact(text)
    assert value not in out.text and "<EMAIL_ADDRESS_1>" in out.text


@pytest.mark.parametrize(
    "text",
    [
        "Meet at the office at noon.",
        "The meeting is at building dot three, ask reception.",
        "Look at section 4 dot 2 of the handbook.",
        "Employees at Northwind dot not share passwords.",
    ],
)
def test_sentences_with_at_and_dot_are_not_emails(regional: PresidioRedactor, text: str) -> None:
    assert regional.redact(text).text == text


# --- audit round 4, F7: passport numbers (D-128) ----------------------------------------------

PASSPORTS = "IN_PASSPORT,US_PASSPORT,IN_AADHAAR"


@pytest.fixture(scope="module")
def passports() -> PresidioRedactor:
    return PresidioRedactor(entities=parse_csv(PASSPORTS), score_threshold=0.4)


@pytest.mark.parametrize(
    ("text", "value", "entity"),
    [
        ("passport number K1234567", "K1234567", "IN_PASSPORT"),
        ("my passport is K12 34567 thanks", "K12 34567", "IN_PASSPORT"),
        ("Passport No: k1234567.", "k1234567", "IN_PASSPORT"),
        ("my US passport is 123456789", "123456789", "US_PASSPORT"),
        ("passport A12345678", "A12345678", "US_PASSPORT"),
    ],
)
def test_passport_numbers_are_redacted_when_the_word_passport_is_nearby(
    passports: PresidioRedactor, text: str, value: str, entity: str
) -> None:
    out = passports.redact(text)

    assert value not in out.text
    assert f"<{entity}_1>" in out.text


@pytest.mark.parametrize(
    "text",
    [
        "Ticket K1234567 was closed on Friday.",
        "Order A1234567 shipped on Monday.",
        "Invoice 123456789 is overdue.",
        "Part number Q1234567 is on back order.",  # Q is not an Indian passport series letter
        "Bring your passport to the front desk when you visit.",
    ],
)
def test_codes_that_look_like_passport_numbers_without_the_word_are_left_alone(
    passports: PresidioRedactor, text: str
) -> None:
    assert passports.redact(text).text == text


def test_a_checksum_valid_aadhaar_is_redacted_and_one_that_fails_is_not(
    passports: PresidioRedactor,
) -> None:
    """Round 4's "Aadhaar 2345 6789 0123" was not a miss: it fails the checksum (D-116)."""
    assert "<IN_AADHAAR_1>" in passports.redact("Aadhaar 2345 6789 0124").text
    assert passports.redact("Aadhaar 2345 6789 0123").text == "Aadhaar 2345 6789 0123"


def test_passports_are_in_the_default_entity_lists_and_always_redacted() -> None:
    from kb.config import Settings

    s = Settings(
        _env_file=None, DATABASE_URL="postgresql+psycopg://kb:kb@localhost/kb", JWT_SECRET="x" * 40
    )  # type: ignore[call-arg]
    for name in ("US_PASSPORT", "IN_PASSPORT"):
        assert name in parse_csv(s.PII_ENTITIES_INPUT)
        assert name in parse_csv(s.OUTPUT_PII_ENTITIES)
        assert name in parse_csv(s.OUTPUT_PII_ALWAYS_REDACT)
