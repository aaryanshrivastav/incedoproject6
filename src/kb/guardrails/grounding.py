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
from typing import Protocol

from kb.domain.retrieval import ContextBundle
from kb.generation.context_prompt import escape_chunk_text, render_context
from kb.generation.prompts import load_prompt
from kb.llm.client import LLMClient
from kb.observability.tracing import note_prompt

PROMPT_NAME = "guard_grounding"
# 1.1.0 (keyed labels under a JSON schema) gave 0% unusable output where 1.0.0 gave 71% with
# qwen2.5:3b on the grounding set (D-113).
# Prompt versions that ask for labels keyed by sentence number, sent with a JSON schema that
# constrains the output to exactly those keys (audit phase 5, F10).
KEYED_VERSIONS = frozenset({"1.1.0"})
MAX_SENTENCES = 40
_JSON_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_MARKER = re.compile(r"\[\[\s*chunk\s*:[^\]]*\]\]")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,;:!?])")
# Candidate sentence ends (audit phase 5, F16: lowercase starts, semicolons and a missing space
# used to hide a claim inside the previous sentence):
#  - . ! ? or ; then whitespace, before any letter, digit, quote, bracket or bullet;
#  - after a citation marker that trails the sentence ("days. [[chunk:x]] five");
#  - . ! ? directly before a capitalised word ("days.The"), after a lowercase letter or digit.
# A marker itself never starts a sentence; abbreviations are checked in ``_is_abbreviation``.
_SENTENCE_END = re.compile(
    r"(?<=[.!?;])\s+(?=[\"'(\w\-•*]|\[(?!\[))"
    r"|(?<=\]\])\s+(?=[\"'(\w\-•*])"
    r"|(?<=[a-z0-9][.!?])(?=[A-Z][a-z])"
)
# Titles always come before a name, so they never end a sentence.
_TITLES = frozenset({"dr.", "mr.", "mrs.", "ms.", "prof.", "st."})
# Other abbreviations and initials hold a sentence together only before a lowercase word or a
# digit ("e.g. a receipt", "approx. 5"); before a capital they may end it ("Appendix B. The"),
# and splitting too often is the safe direction.
_ABBREVIATIONS = frozenset(
    {
        "e.g.", "i.e.", "etc.", "vs.", "approx.", "no.", "nos.", "dr.", "mr.", "mrs.", "ms.",
        "st.", "inc.", "ltd.", "co.", "corp.", "fig.", "sec.", "art.", "para.", "p.", "pp.",
        "ref.", "dept.", "est.", "min.", "max.", "cf.", "al.", "jan.", "feb.", "mar.", "apr.",
        "jun.", "jul.", "aug.", "sep.", "sept.", "oct.", "nov.", "dec.",
    }
)  # fmt: skip
_INITIALS = re.compile(r"^(?:[a-z]\.)+$")  # "u.s.", "a."
_LAST_TOKEN = re.compile(r"(\S+)$")


def _is_abbreviation(before: str, after: str) -> bool:
    """True when ``before`` ends with an abbreviation that does not end the sentence."""
    match = _LAST_TOKEN.search(before)
    if not match:
        return False
    token = match.group(1).lstrip("(\"'").casefold()
    if token in _TITLES:
        return True
    if token in _ABBREVIATIONS or _INITIALS.match(token):
        return not after[:1].isupper()
    return False


def _split_line(line: str) -> list[tuple[str, str]]:
    """Split one line into (sentence, separator) pairs at the boundaries above."""
    out: list[tuple[str, str]] = []
    start = 0
    for match in _SENTENCE_END.finditer(line):
        before = line[start : match.start()]
        if before.endswith(".") and _is_abbreviation(before, line[match.end() :]):
            continue
        out.append((before, match.group(0)))
        start = match.end()
    out.append((line[start:], ""))
    return out


class GroundingError(Exception):
    """The grounding check failed, timed out or returned something unusable."""


class GroundingLabeller(Protocol):
    """Anything that labels answer sentences against a context (LLM or NLI checker)."""

    async def label(self, sentences: list["Sentence"], bundle: ContextBundle) -> list["Label"]:
        """One label per sentence, in order. Raises ``GroundingError`` on failure."""
        ...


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

    Lines and bullets start new sentences, as does ``.``, ``!``, ``?`` or ``;`` followed by
    whitespace, or ``.``, ``!``, ``?`` directly followed by a capitalised word. Abbreviations
    (``e.g.``, ``approx.``, initials such as ``U.S.``), decimals and file names do not end a
    sentence. A piece that is only a citation marker joins the sentence before it.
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
        for part, separator in _split_line(line):
            stripped = part.strip()
            if not stripped:
                continue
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
    """The sentence as the checker should read it: no citation markers.

    A marker before the punctuation ("per year [[chunk:…]].") would leave "per year ."; the space
    is removed too, because the NLI model scores that form far lower (0.05 against 0.996, D-113).
    """
    text = re.sub(r"\s+", " ", _MARKER.sub("", sentence.text))
    return _SPACE_BEFORE_PUNCT.sub(r"\1", text).strip()


def rebuild(sentences: list[Sentence]) -> str:
    """Join sentences back into an answer, keeping their original separators."""
    out = ""
    for index, sentence in enumerate(sentences):
        out += sentence.text
        if index < len(sentences) - 1:
            out += sentence.separator or " "
    return out.strip()


class Outcome(StrEnum):
    """What the output guard does with an answer once its sentences are labelled."""

    keep = "keep"
    remove = "remove"
    refuse = "refuse"


def grounding_outcome(labels: list[Label], min_supported: float) -> Outcome:
    """Keep, remove unsupported sentences, or refuse, from the labels (D-094).

    Kept unchanged when no sentence is unsupported. Unsupported sentences are removed when at
    least one claim is supported and supported claims are at least ``min_supported`` of all
    claims; otherwise the answer is refused as ungrounded. The output guard and the grounding
    evaluation both use this, so the evaluation measures what users get.
    """
    unsupported = sum(1 for label in labels if label is Label.unsupported)
    if not unsupported:
        return Outcome.keep
    supported = sum(1 for label in labels if label is Label.supported)
    if supported >= 1 and supported / (supported + unsupported) >= min_supported:
        return Outcome.remove
    return Outcome.refuse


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


def label_schema(expected: int) -> dict[str, object]:
    """JSON schema for keyed labels: one required key per sentence, values from ``Label``."""
    keys = [str(i) for i in range(1, expected + 1)]
    value = {"type": "string", "enum": [label.value for label in Label]}
    return {
        "type": "object",
        "properties": {
            "labels": {
                "type": "object",
                "properties": dict.fromkeys(keys, value),
                "required": keys,
                "additionalProperties": False,
            }
        },
        "required": ["labels"],
    }


def _parse_keyed_labels(raw: str, expected: int) -> list[Label]:
    """Read ``{"labels": {"1": ..., ...}}`` (or a list of the right length).

    A sentence number that is missing is labelled ``unsupported``: the answer may then be
    refused, but an unchecked sentence never passes. Extra keys are ignored; an unknown label
    makes the output unusable.
    """
    body = raw.strip()
    fenced = _JSON_FENCE.search(body)
    if fenced:
        body = fenced.group(1)
    labels = json.loads(body)["labels"]
    if isinstance(labels, list):
        if len(labels) != expected:
            raise ValueError("wrong number of labels")
        return [Label(str(item)) for item in labels]
    if not isinstance(labels, dict):
        raise ValueError("labels is neither an object nor a list")
    return [Label(str(labels.get(str(i), Label.unsupported))) for i in range(1, expected + 1)]


class GroundingChecker:
    """Labels each sentence of an answer using the guard model."""

    def __init__(
        self, client: LLMClient, *, timeout_seconds: float, prompt_version: str | None = None
    ) -> None:
        self._client = client
        self._timeout = timeout_seconds
        self.metadata, self._system_prompt = load_prompt(PROMPT_NAME, prompt_version)
        self._keyed = self.metadata.version in KEYED_VERSIONS

    async def _once(self, prompt: str, expected: int) -> list[Label]:
        note_prompt(self.metadata.name, self.metadata.version, self.metadata.sha256)
        if not self._keyed:
            result = await self._client.generate(
                prompt,
                system_prompt=self._system_prompt,
                temperature=0.0,
                max_tokens=300,
                purpose="guard",
            )
            return _parse_labels(result.response.content, expected)
        result = await self._client.generate(
            prompt,
            system_prompt=self._system_prompt,
            temperature=0.0,
            max_tokens=40 + 16 * expected,
            json_schema=label_schema(expected),
            purpose="guard",
        )
        return _parse_keyed_labels(result.response.content, expected)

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
