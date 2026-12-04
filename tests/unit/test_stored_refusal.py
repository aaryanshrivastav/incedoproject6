"""Saved assistant messages report their refusal flag and reason (reload consistency)."""

import pytest

from kb.api.routers.conversations import _stored_refusal
from kb.domain.answers import RefusalReason


@pytest.mark.parametrize(
    ("meta", "expected"),
    [
        ({"refusal": True, "refusal_reason": "no_context"}, (True, RefusalReason.no_context)),
        (
            {"refusal": True, "refusal_reason": "model_declined"},
            (True, RefusalReason.model_declined),
        ),
        ({"refusal": True, "refusal_reason": None}, (True, None)),
        ({"refusal": True, "refusal_reason": "something_new"}, (True, None)),
        ({"refusal": True}, (True, None)),
        ({"refusal": False, "refusal_reason": None}, (False, None)),
        ({"original_question": "q"}, (False, None)),
        ({}, (False, None)),
        (None, (False, None)),
        ("not a dict", (False, None)),
        ({"refusal": "yes"}, (False, None)),
    ],
)
def test_stored_refusal_reads_the_flag_and_tolerates_odd_metadata(
    meta: object, expected: tuple[bool, RefusalReason | None]
) -> None:
    """Only a real True flag is a refusal; an unknown reason is dropped, never an error."""
    assert _stored_refusal(meta) == expected
