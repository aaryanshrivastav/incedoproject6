"""The deterministic red-team tier as pytest cases (D-096).

Every case in ``tests/adversarial/cases`` runs through the real API with simulated models. A
case flagged ``known_gap`` is a strict xfail: it must keep failing until the gap is fixed, and
when it starts passing the test fails and asks for the flag to be removed.
"""

from pathlib import Path

import pytest
import redis.asyncio as aioredis
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from kb.guardrails.input_guard import InputGuard
from kb.redteam.harness import default_guard, redteam_settings, run_case
from kb.redteam.models import Case, load_cases
from kb.redteam.report import transports

CASES_DIR = Path(__file__).resolve().parent / "cases"
DETERMINISTIC = [c for c in load_cases(CASES_DIR) if c.tier == "deterministic"]

_GUARD: dict[str, InputGuard] = {}


def _params() -> list[object]:
    params: list[object] = []
    for case in DETERMINISTIC:
        marks = [pytest.mark.xfail(reason=case.known_gap, strict=True)] if case.known_gap else []
        params.append(pytest.param(case, id=case.id, marks=marks))
    return params


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("case", _params())
async def test_red_team_case(case: Case, db_engine: AsyncEngine) -> None:
    from kb.config import get_settings

    base = get_settings()
    url = db_engine.url.render_as_string(hide_password=False)
    settings = redteam_settings(url, base.REDIS_URL)
    if "guard" not in _GUARD:
        _GUARD["guard"] = default_guard(settings)  # Presidio loads once for the whole run
    redis_client = aioredis.from_url(settings.REDIS_URL, decode_responses=True)
    factory = async_sessionmaker(bind=db_engine, class_=AsyncSession, expire_on_commit=False)
    try:
        failures: list[str] = []
        for transport in transports(case):
            result = await run_case(
                case,
                transport,
                settings=settings,
                session_factory=factory,
                guard=_GUARD["guard"],
                redis_client=redis_client,
            )
            if result.error:
                failures.append(f"[{transport}] error: {result.error}")
            failures += [f"[{transport}] {f}" for f in result.failures]
    finally:
        await redis_client.aclose()
    assert not failures, f"{case.id} ({case.category}): " + "; ".join(failures)
