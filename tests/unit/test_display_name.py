"""The optional first name that rides in the JWT for the UI (presentation only)."""

from uuid import uuid4

import pytest

from kb.api.auth import DISPLAY_NAME_MAX_LEN, JwtVerifier, clean_display_name, issue_hs256_token
from kb.api.google_auth import GoogleIdentity
from kb.config import Settings


def _settings() -> Settings:
    return Settings(
        DATABASE_URL="postgresql+psycopg://kb:kb@localhost:5433/kb",
        REDIS_URL="redis://localhost:6379/0",
        JWT_SECRET="unit-test-secret-unit-test-secret-1234",
        EMBEDDING_DIM=768,
        APP_ENV="test",
        SHARED_ORG_ID="",
        ADMIN_EMAILS="",
    )


@pytest.mark.parametrize(
    ("identity", "expected"),
    [
        (GoogleIdentity(sub="s", given_name="Aaryan", name="Aaryan Shrivastav"), "Aaryan"),
        (GoogleIdentity(sub="s", name="Aaryan Shrivastav"), "Aaryan"),
        (GoogleIdentity(sub="s", given_name="  Mia  "), "Mia"),
        (GoogleIdentity(sub="s", given_name="", name="Single"), "Single"),
        (GoogleIdentity(sub="s", given_name="   ", name="  "), None),
        (GoogleIdentity(sub="s"), None),
    ],
)
def test_first_name_prefers_given_name_then_first_word(
    identity: GoogleIdentity, expected: str | None
) -> None:
    assert identity.first_name == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Aaryan", "Aaryan"),
        ("  Aaryan  ", "Aaryan"),
        ("Aa\nryan\x00", "Aaryan"),
        ("x" * 100, "x" * DISPLAY_NAME_MAX_LEN),
        ("", None),
        ("   ", None),
        (None, None),
        (42, None),
        (["a"], None),
    ],
)
def test_clean_display_name_trims_caps_and_rejects_non_strings(
    raw: object, expected: str | None
) -> None:
    assert clean_display_name(raw) == expected


def test_display_name_round_trips_through_the_token_but_grants_nothing() -> None:
    settings = _settings()
    org = uuid4()

    named = JwtVerifier(settings).verify(
        issue_hs256_token(settings=settings, user_id="google:1", org_id=org, display_name="Mia")
    )
    plain = JwtVerifier(settings).verify(
        issue_hs256_token(settings=settings, user_id="guest:1", org_id=org)
    )

    assert named.display_name == "Mia"
    assert plain.display_name is None
    # Identity, org and roles are untouched by the name.
    assert (named.user_id, named.org_id, named.roles) == ("google:1", org, frozenset({"reader"}))
