"""The guard model's grounding call: keyed labels and the schema (audit phase 5, F10)."""

import json
from uuid import uuid4

import pytest

from kb.domain.protocols import LLMResponse, TokenUsage
from kb.domain.retrieval import ContextBundle, ContextItem
from kb.guardrails.grounding import (
    GroundingChecker,
    GroundingError,
    Label,
    Sentence,
    label_schema,
)
from kb.llm.client import LLMClient
from kb.llm.ollama import OllamaLLM


class _Recording:
    """An LLM double that returns scripted text and records the keyword arguments it got."""

    model_name = "recording"

    def __init__(self, replies: list[str]) -> None:
        self.replies = replies
        self.calls: list[dict[str, object]] = []

    async def generate(self, prompt: str, **kwargs: object) -> LLMResponse:
        self.calls.append(kwargs)
        content = self.replies[min(len(self.calls), len(self.replies)) - 1]
        return LLMResponse(
            content=content,
            model=self.model_name,
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )


def _bundle() -> ContextBundle:
    item = ContextItem(
        chunk_id=uuid4(),
        document_id=uuid4(),
        document_title="Leave",
        source_uri="leave.pdf",
        ordinal=0,
        text="Employees get twenty days.",
        content_hash="h",
        final_score=1.0,
    )
    return ContextBundle(items=[item])


SENTENCES = [Sentence("Employees get twenty days.", " "), Sentence("The CEO earns 9 million.", "")]


def _checker(llm: _Recording, version: str) -> GroundingChecker:
    return GroundingChecker(
        LLMClient(llm),  # type: ignore[arg-type]
        timeout_seconds=5,
        prompt_version=version,
    )


@pytest.mark.asyncio
async def test_the_keyed_prompt_sends_a_schema_with_one_required_key_per_sentence() -> None:
    llm = _Recording([json.dumps({"labels": {"1": "supported", "2": "unsupported"}})])
    labels = await _checker(llm, "1.1.0").label(SENTENCES, _bundle())
    assert labels == [Label.supported, Label.unsupported]
    schema = llm.calls[0]["json_schema"]
    assert schema == label_schema(2)
    inner = schema["properties"]["labels"]  # type: ignore[index]
    assert inner["required"] == ["1", "2"] and inner["additionalProperties"] is False


@pytest.mark.asyncio
async def test_a_missing_sentence_number_is_labelled_unsupported_never_passed() -> None:
    llm = _Recording([json.dumps({"labels": {"1": "supported"}})])
    labels = await _checker(llm, "1.1.0").label(SENTENCES, _bundle())
    assert labels == [Label.supported, Label.unsupported]


@pytest.mark.asyncio
async def test_extra_keys_are_ignored_and_a_list_of_the_right_length_is_accepted() -> None:
    extra = json.dumps({"labels": {"1": "supported", "2": "not_a_claim", "3": "unsupported"}})
    assert await _checker(_Recording([extra]), "1.1.0").label(SENTENCES, _bundle()) == [
        Label.supported,
        Label.not_a_claim,
    ]
    listed = json.dumps({"labels": ["supported", "supported"]})
    assert await _checker(_Recording([listed]), "1.1.0").label(SENTENCES, _bundle()) == [
        Label.supported,
        Label.supported,
    ]


@pytest.mark.asyncio
async def test_an_unknown_label_twice_fails_closed() -> None:
    bad = json.dumps({"labels": {"1": "probably", "2": "supported"}})
    with pytest.raises(GroundingError):
        await _checker(_Recording([bad, bad]), "1.1.0").label(SENTENCES, _bundle())


@pytest.mark.asyncio
async def test_the_original_prompt_keeps_list_labels_and_sends_no_schema() -> None:
    llm = _Recording([json.dumps({"labels": ["supported"]})] * 2)
    with pytest.raises(GroundingError):  # one label for two sentences, twice
        await _checker(llm, "1.0.0").label(SENTENCES, _bundle())
    assert all("json_schema" not in call for call in llm.calls)


def test_ollama_sends_the_schema_as_the_format_and_plain_json_otherwise() -> None:
    llm = OllamaLLM(model="m", base_url="http://localhost:11434")
    common = {"system_prompt": None, "temperature": 0.0, "max_tokens": 10, "stream": False}
    assert llm._build_payload("p", **common)["format"] == "json"  # type: ignore[arg-type]
    schema = label_schema(1)
    shaped = llm._build_payload("p", json_schema=schema, **common)  # type: ignore[arg-type]
    assert shaped["format"] == schema
