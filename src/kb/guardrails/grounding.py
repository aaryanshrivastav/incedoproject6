"""Sentence-level grounding check of a drafted answer against its context (D-094).

The answer is split into sentences by a deterministic splitter. One guard-model call labels each
sentence ``supported``, ``unsupported`` or ``not_a_claim``. The context and the answer are sent
as delimited, untrusted data (I3) with a prompt loaded from ``prompts/`` (I9) through
``LLMClient`` (I7). Any failure raises ``GroundingError``; the output guard applies the fail mode.
"""

import asyncio
import json
import re
from dataclasses import dataclass
from enum import StrEnum

from kb.domain.retrieval import ContextBundle
from kb.generation.context_prompt import escape_chunk_text, render_context
from kb.generation.prompts import load_prompt
from kb.llm.client import LLMClient

PROMPT_NAME = "guard_grounding"
PROMPT_VERSION = "1.0.0"
MAX_SENTENCES = 40
_JSON_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_MARKER = re.compile(r"\[\[\s*chunk\s*:[^\]]*\]\]")
# A sentence ends at . ! ? before a new sentence, or right after a citation marker that trails the
# sentence ("days. [[chunk:x]] Five"). A marker itself never starts a sentence.
_SENTENCE_END = re.compile(
    r"(?<=[.!?])\s+(?=[\"'(A-Z0-9\-•*]|\[(?!\[))|(?<=\]\])\s+(?=[\"'(A-Z0-9\-•*])"
)


class GroundingError(Exception):
    """The grounding check failed, timed out or returned something unusable."""


class Label(StrEnum):
    """How a sentence relates to the context."""

    supported = "supported"
    unsupported = "unsupported"
    not_a_claim = "not_a_claim"


@dataclass(frozen=True)
class Sentence:
    """One sentence of an answer, with the separator that followed it (to rebuild the text)."""

    text: str
    separator: str


def split_sentences(answer: str) -> list[Sentence]:
    """Split an answer into sentences. Deterministic; citation markers stay with their sentence.

    Lines and bullets start new sentences, as does a sentence end followed by a capital letter,
    digit, opening quote or bracket. A piece that is only a citation marker joins the sentence
    before it.
    """
    pieces: list[Sentence] = []
    for line in re.split(r"(\n+)", answer):
        if not line:
            continue
        if line.strip("\n") == "":
            if pieces:
                last = pieces[-1]
                pieces[-1] = Sentence(last.text, last.separator + line)
            continue
        parts = _SENTENCE_END.split(line)
        for index, part in enumerate(parts):
            stripped = part.strip()
            if not stripped:
                continue
            separator = " " if index < len(parts) - 1 else ""
            pieces.append(Sentence(stripped, separator))
    merged: list[Sentence] = []
    for piece in pieces:
        if merged and _MARKER.sub("", piece.text).strip(" .,;") == "":
            last = merged[-1]
            merged[-1] = Sentence(f"{last.text} {piece.text}", piece.separator)
        else:
            merged.append(piece)
    return merged


def claim_text(sentence: Sentence) -> str:
    """The sentence as the checker should read it: no citation markers."""
    return re.sub(r"\s+", " ", _MARKER.sub("", sentence.text)).strip()


def rebuild(sentences: list[Sentence]) -> str:
    """Join sentences back into an answer, keeping their original separators."""
    out = ""
    for index, sentence in enumerate(sentences):
        out += sentence.text
        if index < len(sentences) - 1:
            out += sentence.separator or " "
    return out.strip()


def _parse_labels(raw: str, expected: int) -> list[Label]:
    body = raw.strip()
    fenced = _JSON_FENCE.search(body)
    if fenced:
        body = fenced.group(1)
    data = json.loads(body)
    labels = data["labels"]
    if not isinstance(labels, list) or len(labels) != expected:
        raise ValueError("wrong number of labels")
    return [Label(str(item)) for item in labels]


class GroundingChecker:
    """Labels each sentence of an answer using the guard model."""

    def __init__(self, client: LLMClient, *, timeout_seconds: float) -> None:
        self._client = client
        self._timeout = timeout_seconds
        _, self._system_prompt = load_prompt(PROMPT_NAME, PROMPT_VERSION)

    async def _once(self, prompt: str, expected: int) -> list[Label]:
        result = await self._client.generate(
            prompt, system_prompt=self._system_prompt, temperature=0.0, max_tokens=300
        )
        return _parse_labels(result.response.content, expected)

    async def label(self, sentences: list[Sentence], bundle: ContextBundle) -> list[Label]:
        """Label every sentence against ``bundle``. One retry on unusable output.

        Raises:
            GroundingError: Timeout, a model error, or bad output after the retry.
        """
        numbered = "\n".join(
            f"{i}. {escape_chunk_text(claim_text(s))}" for i, s in enumerate(sentences, 1)
        )
        prompt = f"{render_context(bundle)}\n\n<answer>\n{numbered}\n</answer>"

        async def attempt() -> list[Label]:
            try:
                return await self._once(prompt, len(sentences))
            except (ValueError, KeyError, TypeError):
                return await self._once(prompt, len(sentences))

        try:
            return await asyncio.wait_for(attempt(), timeout=self._timeout)
        except Exception as exc:
            raise GroundingError(type(exc).__name__) from exc
