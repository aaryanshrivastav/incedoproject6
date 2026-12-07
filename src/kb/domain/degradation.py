"""Marks a request that was served by a fallback model or with a degraded stage (D-153).

The answer cache never stores such an answer: it was produced under reduced conditions and
must not be replayed once the primary path is healthy again. ``begin`` opens a mark for the
current request; ``mark`` records a reason from anywhere below it. The mark is a mutable set
held in a context variable, so tasks and threads that copied the context still write into the
same set. Without ``begin`` (CLI, tests) ``mark`` does nothing.
"""

import contextvars

_marks: contextvars.ContextVar[set[str] | None] = contextvars.ContextVar(
    "kb_degradation", default=None
)


def begin() -> set[str]:
    """Open a fresh, empty mark for the current request and return it."""
    marks: set[str] = set()
    _marks.set(marks)
    return marks


def mark(reason: str) -> None:
    """Record that this request used ``reason`` (for example ``fallback`` or ``rerank``)."""
    marks = _marks.get()
    if marks is not None:
        marks.add(reason)


def reasons() -> frozenset[str]:
    """The reasons recorded for the current request (empty when none or not begun)."""
    marks = _marks.get()
    return frozenset(marks) if marks is not None else frozenset()
