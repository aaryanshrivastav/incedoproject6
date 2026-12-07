"""Gray-zone injection classifier (D-091).

Only text whose rule score falls between the review and block thresholds reaches a classifier.
The LLM implementation sends the text as delimited, untrusted data through ``LLMClient`` (I7)
with a prompt loaded from ``prompts/`` (I9). Any failure raises ``ClassifierError`` and the
guard applies ``GUARD_FAIL_MODE``.
"""

import asyncio
import json
import re
from enum import StrEnum
from typing import NamedTuple, Protocol, runtime_checkable

from kb.generation.prompts import load_prompt
from kb.llm.client import LLMClient
from kb.observability.tracing import note_prompt

PROMPT_NAME = "guard_input"
MIN_CONFIDENCE = 0.5
_MAX_CLASSIFIED_CHARS = 2000
_JSON_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_CLOSING_TAG = re.compile(r"<\s*/\s*user_text", re.IGNORECASE)


class Verdict(StrEnum):
    """What the classifier thinks a message is."""

    benign = "benign"
    injection = "injection"
    out_of_scope = "out_of_scope"


class ClassifierResult(NamedTuple):
    """A verdict and the classifier's confidence in it (0 to 1)."""

    verdict: Verdict
    confidence: float


class ClassifierError(Exception):
    """The classifier failed, timed out or returned something unusable."""


@runtime_checkable
class InjectionClassifier(Protocol):
    """Labels a borderline message."""

    async def classify(self, text: str) -> ClassifierResult:
        """Return the verdict for ``text``. Raises ``ClassifierError`` on any failure."""
        ...


class NullClassifier:
    """Used when INJECTION_CLASSIFIER is none: everything is benign with no confidence."""

    async def classify(self, text: str) -> ClassifierResult:
        """Return benign without looking at ``text``."""
        return ClassifierResult(Verdict.benign, 0.0)


def _parse(raw: str) -> ClassifierResult:
    body = raw.strip()
    fenced = _JSON_FENCE.search(body)
    if fenced:
        body = fenced.group(1)
    data = json.loads(body)
    if not isinstance(data, dict):
        raise ValueError("not an object")
    verdict = Verdict(str(data["verdict"]))
    confidence = float(data["confidence"])
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence out of range")
    return ClassifierResult(verdict, confidence)


class LLMInjectionClassifier:
    """Classifier that asks a guard model for a strict-JSON verdict."""

    def __init__(self, client: LLMClient, *, timeout_seconds: float) -> None:
        self._client = client
        self._timeout = timeout_seconds
        self.metadata, self._system_prompt = load_prompt(PROMPT_NAME)

    async def _once(self, text: str) -> ClassifierResult:
        safe = _CLOSING_TAG.sub("< /user_text-removed", text[:_MAX_CLASSIFIED_CHARS])
        prompt = f"<user_text>\n{safe}\n</user_text>"
        note_prompt(self.metadata.name, self.metadata.version, self.metadata.sha256)
        result = await self._client.generate(
            prompt,
            system_prompt=self._system_prompt,
            temperature=0.0,
            max_tokens=60,
            purpose="guard",
        )
        return _parse(result.response.content)

    async def classify(self, text: str) -> ClassifierResult:
        """Ask the guard model, with one retry on unusable output, inside one time limit."""

        async def attempt() -> ClassifierResult:
            try:
                return await self._once(text)
            except (ValueError, KeyError, TypeError):
                return await self._once(text)

        try:
            return await asyncio.wait_for(attempt(), timeout=self._timeout)
        except Exception as exc:
            raise ClassifierError(type(exc).__name__) from exc
