"""The red-team runner writes data, so it may only talk to a local database (D-096)."""

from sqlalchemy.engine import make_url

DEFAULT_REDTEAM_DATABASE_URL = "postgresql+psycopg://kb:kb@localhost:5433/kb"
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class UnsafeDatabaseError(RuntimeError):
    """The database URL does not point at this machine."""


def assert_local(url: str, what: str = "database") -> str:
    """Return ``url`` if its host is this machine, else raise ``UnsafeDatabaseError``."""
    try:
        host = make_url(url).host
    except Exception as exc:
        raise UnsafeDatabaseError(f"The {what} URL cannot be parsed.") from exc
    if host is None or host.lower() not in _LOCAL_HOSTS:
        raise UnsafeDatabaseError(
            f"Refusing to run the red-team suite: the {what} host is {host!r}, not this machine. "
            "It creates organizations, documents and conversations; use the local test "
            "Postgres (docker compose up -d) via TEST_DATABASE_URL."
        )
    return url
