"""The SSE response returns its slots even when closing its body fails (Phase 7 audit F4)."""

from collections.abc import AsyncIterator
from typing import Any

import pytest

from kb.api.routers import query as query_router


class _Redis:
    def __init__(self) -> None:
        self.released: list[str] = []

    async def eval(self, _script: str, _numkeys: int, key: str) -> int:
        self.released.append(key)
        return 0


async def _noop_receive() -> dict[str, Any]:
    return {"type": "http.disconnect"}


async def _body_whose_close_fails() -> AsyncIterator[str]:
    try:
        yield "event: meta\ndata: {}\n\n"
    finally:
        raise RuntimeError("cleanup failed")


@pytest.mark.parametrize("failure", [RuntimeError("cleanup failed")])
async def test_slots_are_returned_when_closing_the_body_raises(
    failure: Exception, monkeypatch: pytest.MonkeyPatch
) -> None:
    redis = _Redis()
    slots = query_router._StreamSlots(redis, "u1", "taken", "taken")
    response = query_router._SlotStreamingResponse(_body_whose_close_fails(), slots)

    async def send(_message: dict[str, Any]) -> None:
        return None

    async def broken_parent_call(self: Any, scope: Any, receive: Any, send: Any) -> None:
        raise failure

    monkeypatch.setattr(query_router.StreamingResponse, "__call__", broken_parent_call)
    body = _body_whose_close_fails()
    await body.__anext__()  # started and paused at its yield, as on a client disconnect
    response._body = body
    with pytest.raises(RuntimeError):
        await response({}, _noop_receive, send)

    assert len(redis.released) == 2  # the stream slot and the answer slot both came back
