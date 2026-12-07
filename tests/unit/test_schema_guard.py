"""P5-F6 (7.1): an unmigrated test database stops the run with the command that fixes it."""

from __future__ import annotations

from typing import Any

import pytest

from tests.db_guard import NO_SCHEMA_MESSAGE, migration_head, schema_problem

URL = "postgresql+psycopg://kb:kb@localhost:5433/kb"


class _Result:
    def __init__(self, row: tuple[Any, ...] | None) -> None:
        self._row = row

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._row


class _Conn:
    def __init__(self, regclass: str | None, version: str | None) -> None:
        self.regclass, self.version = regclass, version
        self.statements: list[str] = []

    def __enter__(self) -> _Conn:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute(self, sql: str) -> _Result:
        self.statements.append(sql)
        if "to_regclass" in sql:
            return _Result((self.regclass,))
        return _Result((self.version,) if self.version is not None else None)


def _connect(regclass: str | None, version: str | None) -> Any:
    seen: list[str] = []

    def connect(plain_url: str) -> _Conn:
        seen.append(plain_url)
        return _Conn(regclass, version)

    connect.seen = seen  # type: ignore[attr-defined]
    return connect


def test_a_database_with_no_alembic_table_has_no_schema() -> None:
    assert schema_problem(URL, connect=_connect(None, None)) == NO_SCHEMA_MESSAGE
    assert "make db-migrate" in NO_SCHEMA_MESSAGE


def test_an_empty_alembic_table_has_no_schema() -> None:
    assert schema_problem(URL, connect=_connect("alembic_version", None)) == NO_SCHEMA_MESSAGE


def test_a_database_behind_the_newest_revision_is_out_of_date() -> None:
    message = schema_problem(
        URL, expected_head="007_x", connect=_connect("alembic_version", "006_x")
    )
    assert message is not None
    assert "out of date" in message and "006_x" in message and "007_x" in message
    assert "make db-migrate" in message


def test_a_database_at_the_newest_revision_is_fine() -> None:
    assert (
        schema_problem(URL, expected_head="007_x", connect=_connect("alembic_version", "007_x"))
        is None
    )


def test_the_head_check_is_skipped_when_no_head_is_given() -> None:
    assert schema_problem(URL, connect=_connect("alembic_version", "anything")) is None


def test_an_unreachable_database_says_how_to_start_it() -> None:
    def refuse(_url: str) -> Any:
        raise ConnectionRefusedError("nope")

    message = schema_problem(URL, connect=refuse)
    assert message is not None
    assert "unreachable" in message and "docker compose up -d" in message


def test_the_driver_is_removed_from_the_url_and_the_password_is_kept() -> None:
    connect = _connect("alembic_version", "x")
    schema_problem(URL, connect=connect)
    assert connect.seen == ["postgresql://kb:kb@localhost:5433/kb"]


def test_the_migration_head_is_found() -> None:
    head = migration_head()
    assert head is not None and head[:3].isdigit()


@pytest.mark.integration
def test_the_local_test_database_is_migrated_to_the_newest_revision() -> None:
    from tests.db_guard import resolve_test_database_url

    assert schema_problem(resolve_test_database_url(), expected_head=migration_head()) is None
