"""Tests for deterministic context_chunk_ids ordering and real streamed token usage (audit L7)."""

import json
import random
from uuid import UUID

import pytest

from kb.domain.answers import AnswerResult, RefusalReason, Usage
from kb.domain.protocols import TokenUsage
from kb.domain.retrieval import ContextBundle, ContextItem
from kb.generation.generator import Generator
from kb.llm.client import LLMClient
from kb.llm.fakes import FakeLLM


def _bundle(n: int = 8) -> ContextBundle:
    """A bundle of n chunks with reproducible random UUIDs (so set order differs from list)."""
    rng = random.Random(20261203)
    items = [
        ContextItem(
            chunk_id=UUID(int=rng.getrandbits(128), version=4),
            document_id=UUID(int=rng.getrandbits(128), version=4),
            document_title=f"Doc {i}",
            source_uri=f"file:///doc{i}.txt",
            ordinal=i,
            text=f"Chunk {i} describes topic {i}.",
            content_hash=f"h{i}",
            final_score=0.9 - i * 0.01,
        )
        for i in range(n)
    ]
    return ContextBundle(items=items, total_tokens=n * 10, top_score=0.9, reranked=True)


def _cited_json(bundle: ContextBundle) -> str:
    cid = bundle.items[3].chunk_id
    return json.dumps(
        {
            "answer": f"Topic 3 is described. [[chunk:{cid}]]",
            "citations": [str(cid)],
            "refusal": False,
            "refusal_reason": None,
        }
    )


def _refusal_json() -> str:
    return json.dumps(
        {"answer": "No.", "citations": [], "refusal": True, "refusal_reason": "insufficient"}
    )


def _uncited_json() -> str:
    return json.dumps(
        {"answer": "Something.", "citations": [], "refusal": False, "refusal_reason": None}
    )


async def _run(responses: list[str], bundle: ContextBundle, *, stream: bool) -> AnswerResult:
    generator = Generator(LLMClient(FakeLLM(responses=responses)), on_uncited="retry")
    if not stream:
        return await generator.generate("Q?", bundle)
    results = [p async for k, p in generator.generate_stream("Q?", bundle) if k == "result"]
    assert isinstance(results[0], AnswerResult)
    return results[0]


# ------------------------------------------------------------------ context_chunk_ids order


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("label", "make_responses"),
    [
        ("cited answer", lambda b: [_cited_json(b)]),
        ("model declined", lambda b: [_refusal_json()]),
        ("invalid json twice", lambda b: ["not json", "still not json"]),
        ("uncited twice", lambda b: [_uncited_json(), _uncited_json()]),
        ("declined on uncited retry", lambda b: [_uncited_json(), _refusal_json()]),
    ],
)
async def test_context_chunk_ids_follow_the_bundle_order(
    label: str, make_responses: object, stream: bool
) -> None:
    """context_chunk_ids lists the chunks in context order, not in set-iteration order."""
    bundle = _bundle()
    expected = [item.chunk_id for item in bundle.items]
    assert callable(make_responses)

    result = await _run(make_responses(bundle), bundle, stream=stream)

    assert result.context_chunk_ids == expected, label


async def test_context_chunk_ids_are_identical_across_repeated_runs() -> None:
    """The same bundle always yields the same context_chunk_ids list."""
    bundle = _bundle()
    runs = [await _run([_refusal_json()], bundle, stream=False) for _ in range(5)]

    assert len({tuple(r.context_chunk_ids) for r in runs}) == 1


# -------------------------------------------------------------------------- streamed usage


def _words(text: str) -> int:
    return len(text.split())


async def test_stream_reports_the_streamed_call_usage_on_a_cited_answer() -> None:
    """A streamed answer's usage is the streamed call's prompt and completion tokens."""
    bundle = _bundle()
    fake = FakeLLM(responses=[_cited_json(bundle)])
    generator = Generator(LLMClient(fake), on_uncited="retry")

    results = [p async for k, p in generator.generate_stream("Q?", bundle) if k == "result"]
    result = results[0]
    assert isinstance(result, AnswerResult)

    call = fake.history[0]
    prompt_tokens = _words(call["prompt"]) + _words(call["system_prompt"] or "")
    completion_tokens = _words(call["response"])
    assert result.refusal is False
    assert result.usage == Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    assert result.usage.total_tokens > 0


async def test_fake_stream_ends_with_a_usage_item_matching_generate() -> None:
    """FakeLLM.stream reports the same usage generate() would, as a final TokenUsage item."""
    streamed = FakeLLM(default_response="four words here now")
    items = [x async for x in streamed.stream("What is 2+2?", system_prompt="Be brief")]

    *texts, usage = items
    assert all(isinstance(t, str) for t in texts)
    assert "".join(str(t) for t in texts) == "four words here now"
    assert usage == TokenUsage(prompt_tokens=5, completion_tokens=4, total_tokens=9)

    generated = await FakeLLM(default_response="four words here now").generate(
        "What is 2+2?", system_prompt="Be brief"
    )
    assert generated.usage == usage


async def test_streaming_usage_item_never_leaks_into_the_streamed_text() -> None:
    """Token events carry only text; the usage item is consumed, not emitted as a token."""
    bundle = _bundle()
    generator = Generator(LLMClient(FakeLLM(responses=[_cited_json(bundle)])))

    tokens = [p async for k, p in generator.generate_stream("Q?", bundle) if k == "token"]

    assert tokens and all(isinstance(t, str) for t in tokens)


async def test_refusal_reason_is_unchanged_by_usage_tracking() -> None:
    """Sanity check: refusals still carry their typed reason once usage is counted."""
    bundle = _bundle()
    result = await _run(["not json", "still not json"], bundle, stream=True)

    assert result.refusal_reason == RefusalReason.invalid_model_output
