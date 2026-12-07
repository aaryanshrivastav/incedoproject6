"""Characterization tests pinning every refusal result shape (audit E6, node C-5).

These assert the *complete* AnswerResult for each refusal path in Generator and RagService,
for both the JSON and the streaming flows, so the refusal builders can be consolidated
without changing a single field. A streamed call's token usage is counted like a JSON call's
(node C-7), so streaming and JSON totals follow the same rule.
"""

import json
from typing import Any
from uuid import UUID, uuid4

import pytest

from kb.domain.answers import AnswerResult, RefusalReason, Usage
from kb.domain.retrieval import AccessContext, ContextBundle, ContextItem
from kb.generation.generator import Generator
from kb.generation.prompts import get_registry
from kb.generation.refusal_messages import MODEL_DECLINED_MESSAGE
from kb.llm.client import LLMClient
from kb.llm.fakes import FakeLLM
from kb.rag.service import RagService

NO_CONTEXT_MSG = (
    "I cannot answer this question because no relevant documents "
    "were found in your accessible knowledge base."
)
LOW_RELEVANCE_MSG = (
    "I cannot answer this question because the retrieved evidence "
    "is below the required relevance confidence threshold."
)
INVALID_JSON_MSG = "Failed to generate a valid structured response."
UNCITED_MSG = "Refused: insufficient citation grounding in reference documents."


def _item(score: float = 0.8) -> ContextItem:
    return ContextItem(
        chunk_id=uuid4(),
        document_id=uuid4(),
        document_title="Doc",
        source_uri="file:///doc.txt",
        ordinal=0,
        text="Kubernetes cluster manages distributed container workloads.",
        content_hash="h",
        final_score=score,
    )


def _bundle(items: list[ContextItem], top_score: float | None) -> ContextBundle:
    return ContextBundle(
        items=items, total_tokens=10, dropped=[], top_score=top_score, reranked=True
    )


def _generate_usage(fake: FakeLLM, *indexes: int) -> Usage:
    """Token usage the fake reports for the calls (streamed or not) at the given indexes."""
    prompt = completion = 0
    for i in indexes:
        entry = fake.history[i]
        prompt += len(entry["prompt"].split()) + len((entry["system_prompt"] or "").split())
        completion += len(entry["response"].split())
    return Usage(
        prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion
    )


def _refusal_json(answer: str = "") -> str:
    return json.dumps(
        {"answer": answer, "citations": [], "refusal": True, "refusal_reason": "insufficient"}
    )


def _uncited_json(invented: UUID | None = None) -> str:
    cites = [str(invented)] if invented else []
    answer = "Kubernetes manages containers." + (f" [[chunk:{invented}]]" if invented else "")
    return json.dumps(
        {"answer": answer, "citations": cites, "refusal": False, "refusal_reason": None}
    )


def _expect(
    reason: RefusalReason,
    answer: str,
    *,
    chunk_ids: list[UUID],
    usage: Usage | None = None,
    invalid: list[str] | None = None,
) -> AnswerResult:
    return AnswerResult(
        answer=answer,
        citations=[],
        refusal=True,
        refusal_reason=reason,
        invalid_citations=invalid or [],
        prompt_version=get_registry().active("answer"),
        model="fake-model",
        usage=usage or Usage(),
        context_chunk_ids=chunk_ids,
    )


def _generator(fake: FakeLLM) -> Generator:
    return Generator(LLMClient(fake), on_uncited="retry")


# ---------------------------------------------------------------- Generator.generate (JSON)


async def test_generate_invalid_json_twice_full_result() -> None:
    item = _item()
    fake = FakeLLM(responses=["Not valid json 1", "Still not json 2"])
    result = await _generator(fake).generate("Q?", _bundle([item], 0.8))

    assert result == _expect(
        RefusalReason.invalid_model_output,
        INVALID_JSON_MSG,
        chunk_ids=[item.chunk_id],
        usage=_generate_usage(fake, 0, 1),
    )


async def test_generate_model_declined_full_result_uses_the_fixed_message() -> None:
    item = _item()
    fake = FakeLLM(responses=[_refusal_json("Not enough information.")])
    result = await _generator(fake).generate("Q?", _bundle([item], 0.8))

    assert result == _expect(
        RefusalReason.model_declined,
        MODEL_DECLINED_MESSAGE,
        chunk_ids=[item.chunk_id],
        usage=_generate_usage(fake, 0),
    )


async def test_generate_model_declined_with_empty_answer_uses_the_same_fixed_message() -> None:
    item = _item()
    fake = FakeLLM(responses=[_refusal_json("")])
    result = await _generator(fake).generate("Q?", _bundle([item], 0.8))

    assert result.refusal_reason == RefusalReason.model_declined
    assert result.answer == MODEL_DECLINED_MESSAGE


async def test_generate_refusal_on_uncited_retry_full_result() -> None:
    item = _item()
    fake = FakeLLM(responses=[_uncited_json(), _refusal_json("Cannot ground this.")])
    result = await _generator(fake).generate("Q?", _bundle([item], 0.8))

    assert result == _expect(
        RefusalReason.model_declined,
        MODEL_DECLINED_MESSAGE,
        chunk_ids=[item.chunk_id],
        usage=_generate_usage(fake, 0, 1),
    )


async def test_generate_refusal_on_uncited_retry_empty_answer_uses_the_same_fixed_message() -> None:
    item = _item()
    fake = FakeLLM(responses=[_uncited_json(), _refusal_json("")])
    result = await _generator(fake).generate("Q?", _bundle([item], 0.8))

    assert result.refusal_reason == RefusalReason.model_declined
    assert result.answer == MODEL_DECLINED_MESSAGE


async def test_generate_uncited_twice_full_result_reports_retry_invalid_ids() -> None:
    item = _item()
    invented_first, invented_retry = uuid4(), uuid4()
    fake = FakeLLM(responses=[_uncited_json(invented_first), _uncited_json(invented_retry)])
    result = await _generator(fake).generate("Q?", _bundle([item], 0.8))

    assert result == _expect(
        RefusalReason.uncited_answer,
        UNCITED_MSG,
        chunk_ids=[item.chunk_id],
        usage=_generate_usage(fake, 0, 1),
        invalid=[str(invented_retry)],
    )


async def test_generate_uncited_then_unparseable_retry_keeps_first_invalid_ids() -> None:
    item = _item()
    invented = uuid4()
    fake = FakeLLM(responses=[_uncited_json(invented), "not json at all"])
    result = await _generator(fake).generate("Q?", _bundle([item], 0.8))

    assert result == _expect(
        RefusalReason.uncited_answer,
        UNCITED_MSG,
        chunk_ids=[item.chunk_id],
        usage=_generate_usage(fake, 0, 1),
        invalid=[str(invented)],
    )


# ------------------------------------------------------- Generator.generate_stream (streaming)


async def _final_result(generator: Generator, bundle: ContextBundle) -> AnswerResult:
    results = [
        payload
        async for kind, payload in generator.generate_stream("Q?", bundle)
        if kind == "result"
    ]
    assert len(results) == 1
    assert isinstance(results[0], AnswerResult)
    return results[0]


async def test_stream_invalid_json_twice_counts_both_calls_usage() -> None:
    item = _item()
    fake = FakeLLM(responses=["Not valid json 1", "Still not json 2"])
    result = await _final_result(_generator(fake), _bundle([item], 0.8))

    # history[0] is the streamed call, history[1] the non-streamed retry: both are counted.
    assert result == _expect(
        RefusalReason.invalid_model_output,
        INVALID_JSON_MSG,
        chunk_ids=[item.chunk_id],
        usage=_generate_usage(fake, 0, 1),
    )


async def test_stream_model_declined_reports_the_streamed_call_usage() -> None:
    item = _item()
    fake = FakeLLM(responses=[_refusal_json("Not enough information.")])
    result = await _final_result(_generator(fake), _bundle([item], 0.8))

    assert result == _expect(
        RefusalReason.model_declined,
        MODEL_DECLINED_MESSAGE,
        chunk_ids=[item.chunk_id],
        usage=_generate_usage(fake, 0),
    )


# ------------------------------------------------------------------------ RagService pre-checks


class _StubRetriever:
    async def retrieve(self, query: str, access: AccessContext) -> list[Any]:
        return []

    async def retrieve_with_signal(
        self, query: str, access: AccessContext
    ) -> tuple[list[Any], float | None]:
        return [], None


class _StubAssembler:
    def __init__(self, bundle: ContextBundle) -> None:
        self.bundle = bundle

    async def assemble(self, chunks: list[Any], access: AccessContext | None = None) -> Any:
        return self.bundle


def _service(fake: FakeLLM, bundle: ContextBundle, min_score: float | None = None) -> RagService:
    return RagService(
        retriever=_StubRetriever(),  # type: ignore[arg-type]
        assembler=_StubAssembler(bundle),  # type: ignore[arg-type]
        generator=_generator(fake),
        refusal_min_score=min_score,
    )


def _access() -> AccessContext:
    return AccessContext(org_id=uuid4(), hub_id=uuid4(), user_tags=frozenset())


async def _stream_final(service: RagService) -> tuple[list[str], AnswerResult]:
    kinds: list[str] = []
    final: AnswerResult | None = None
    async for kind, payload in service.ask_stream("Q?", _access()):
        kinds.append(kind)
        if kind == "final":
            assert isinstance(payload, tuple)
            final = payload[0]
    assert final is not None
    return kinds, final


async def test_precheck_no_context_full_result_json_and_stream_agree() -> None:
    fake = FakeLLM()
    service = _service(fake, _bundle([], None))

    json_result, _ = await service.ask_detailed("Q?", _access())
    kinds, stream_result = await _stream_final(service)

    expected = _expect(RefusalReason.no_context, NO_CONTEXT_MSG, chunk_ids=[])
    assert json_result == expected
    assert stream_result == expected
    assert kinds == ["meta", "final"]
    assert fake.history == []  # the LLM is never called


async def test_precheck_low_relevance_full_result_json_and_stream_agree() -> None:
    item = _item(score=0.35)
    fake = FakeLLM()
    service = _service(fake, _bundle([item], 0.35), min_score=0.7)

    json_result, _ = await service.ask_detailed("Q?", _access())
    kinds, stream_result = await _stream_final(service)

    expected = _expect(RefusalReason.low_relevance, LOW_RELEVANCE_MSG, chunk_ids=[item.chunk_id])
    assert json_result == expected
    assert stream_result == expected
    assert kinds == ["meta", "final"]
    assert fake.history == []


async def test_precheck_missing_top_score_with_gating_on_is_low_relevance() -> None:
    item = _item()
    fake = FakeLLM()
    service = _service(fake, _bundle([item], None), min_score=0.5)

    result, _ = await service.ask_detailed("Q?", _access())

    assert result.refusal_reason == RefusalReason.low_relevance
    assert fake.history == []


async def test_precheck_score_exactly_at_threshold_passes_to_the_llm() -> None:
    item = _item(score=0.7)
    fake = FakeLLM()
    service = _service(fake, _bundle([item], 0.7), min_score=0.7)

    await service.ask_detailed("Q?", _access())

    assert len(fake.history) == 1


async def test_precheck_gating_disabled_ignores_a_missing_top_score() -> None:
    """With no threshold set (None) the gate is off: even a missing top score reaches the LLM."""
    item = _item()
    fake = FakeLLM()
    service = _service(fake, _bundle([item], None), min_score=None)

    await service.ask_detailed("Q?", _access())

    assert len(fake.history) == 1


@pytest.mark.parametrize("stream", [False, True])
async def test_threshold_zero_is_a_real_gate_not_off(stream: bool) -> None:
    """0.0 gates: a negative score (cross-encoder logit) or a missing one is refused (M1)."""
    for score in (-0.5, None):
        item = _item()
        fake = FakeLLM()
        service = _service(fake, _bundle([item], score), min_score=0.0)

        if stream:
            _, result = await _stream_final(service)
        else:
            result, _ = await service.ask_detailed("Q?", _access())

        assert result.refusal_reason == RefusalReason.low_relevance
        assert fake.history == []


async def test_threshold_zero_passes_a_score_at_or_above_it() -> None:
    fake = FakeLLM(responses=[_refusal_json("model says no")])
    service = _service(fake, _bundle([_item(score=0.0)], 0.0), min_score=0.0)

    await service.ask_detailed("Q?", _access())

    assert len(fake.history) == 1


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(("top_score", "reaches_llm"), [(-0.5, True), (-2.0, False)])
async def test_negative_threshold_gates_end_to_end(
    stream: bool, top_score: float, reaches_llm: bool
) -> None:
    """A negative threshold (cross-encoder logits) works in both flows instead of being ignored."""
    item = _item(score=top_score)
    fake = FakeLLM(responses=[_refusal_json("model says no")])
    service = _service(fake, _bundle([item], top_score), min_score=-1.0)

    if stream:
        _, result = await _stream_final(service)
    else:
        result, _ = await service.ask_detailed("Q?", _access())

    assert (len(fake.history) == 1) is reaches_llm
    if not reaches_llm:
        assert result.refusal_reason == RefusalReason.low_relevance


def test_startup_logs_gating_on_at_info(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("INFO", logger="kb.rag.service"):
        _service(FakeLLM(), _bundle([], None), min_score=-1.5)

    records = [r for r in caplog.records if r.name == "kb.rag.service"]
    assert [r.levelname for r in records] == ["INFO"]
    assert "-1.5" in records[0].getMessage()
    assert "ON" in records[0].getMessage()


def test_startup_logs_gating_off_as_warning(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("INFO", logger="kb.rag.service"):
        _service(FakeLLM(), _bundle([], None), min_score=None)

    records = [r for r in caplog.records if r.name == "kb.rag.service"]
    assert [r.levelname for r in records] == ["WARNING"]
    assert "OFF" in records[0].getMessage()


@pytest.mark.parametrize("stream", [False, True])
async def test_precheck_passes_through_to_generation_when_context_is_good(stream: bool) -> None:
    item = _item(score=0.9)
    fake = FakeLLM(responses=[_refusal_json("model says no")])
    service = _service(fake, _bundle([item], 0.9), min_score=0.5)

    if stream:
        _, result = await _stream_final(service)
    else:
        result, _ = await service.ask_detailed("Q?", _access())

    assert len(fake.history) == 1
    assert result.refusal_reason == RefusalReason.model_declined
