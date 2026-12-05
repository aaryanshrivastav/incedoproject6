"""Multi-part prompts: splitting, per-part routing and the composed answer (D-087)."""

import json
from pathlib import Path
from uuid import uuid4

import pytest

from kb.domain.answers import AnswerResult, RefusalReason, ResponseKind
from kb.domain.retrieval import AccessContext, ScoredChunk
from kb.generation.generator import Generator
from kb.llm.client import LLMClient
from kb.llm.fakes import FakeLLM
from kb.rag.intent import is_enumeration, split_parts
from kb.rag.multipart import (
    DEFERRED_MESSAGE,
    ENUMERATION_CAVEAT,
    UNSUPPORTED_MESSAGE,
    MultiPartRoute,
)

FOUR = (
    "What tables are there in this paper? What are the documents being utilised? "
    "Can you list out the documents? List all the prompts used in the process."
)


def test_the_four_part_prompt_splits_into_its_four_questions() -> None:
    split = split_parts(FOUR)
    assert split is not None
    assert split.parts == [
        "What tables are there in this paper?",
        "What are the documents being utilised?",
        "Can you list out the documents?",
        "List all the prompts used in the process.",
    ]
    assert split.overflow == 0


def test_numbered_lines_and_more_than_the_cap_are_handled() -> None:
    numbered = split_parts("1. What is X?\n2. List all Y\n3. Who owns Z")
    assert numbered is not None and numbered.parts == ["What is X?", "List all Y", "Who owns Z"]
    many = split_parts("What is A? What is B? What is C? What is D? What is E? What is F?")
    assert many is not None and len(many.parts) == 4 and many.overflow == 2
    capped = split_parts("What is A? What is B? What is C?", max_parts=2)
    assert capped is not None and len(capped.parts) == 2 and capped.overflow == 1


@pytest.mark.parametrize(
    "question",
    [
        "How do I request leave?",
        "What is the leave policy? And how many days?",  # continuation stays with its question
        "I'm new here. What is the leave policy?",  # scene-setting is not a request
        "What is the leave policy? Please be brief.",
        "",
    ],
)
def test_single_questions_are_not_multi_part(question: str) -> None:
    assert split_parts(question) is None


def test_enumerations_are_recognised() -> None:
    assert is_enumeration("List all the prompts used in the process.")
    assert is_enumeration("How many policies are there?")
    assert not is_enumeration("What are the documents being utilised?")


def test_no_golden_question_is_multi_part() -> None:
    golden = Path("eval/golden/golden.jsonl")
    questions = [json.loads(line)["question"] for line in golden.read_text("utf-8").splitlines()]
    assert [q for q in questions if split_parts(q) is not None] == []


def _chunk(text: str, doc: str = "Doc", sim: float | None = 0.9) -> ScoredChunk:
    return ScoredChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        document_title=doc,
        source_uri="u",
        text=text,
        ordinal=0,
        content_hash=text,
        vector_similarity=sim,
        fused_score=0.9,
        final_score=0.9,
    )


class _ScriptedRetriever:
    """Returns scripted chunks and similarity per question text; records every call."""

    def __init__(self, script: dict[str, tuple[list[ScoredChunk], float | None]]) -> None:
        self.script = script
        self.calls: list[str] = []

    async def retrieve_with_signal(
        self, query: str, access: AccessContext
    ) -> tuple[list[ScoredChunk], float | None]:
        self.calls.append(query)
        return self.script.get(query, ([], None))


class _Catalog:
    async def list_documents(self, access: AccessContext) -> AnswerResult:
        return AnswerResult(
            answer="This hub has 2 documents available to you:\n\n- Doc A\n- Doc B",
            kind=ResponseKind.catalog,
            prompt_version="catalog",
            model="database",
        )


def _route(
    script: dict[str, tuple[list[ScoredChunk], float | None]],
    llm: FakeLLM | None = None,
    gate: float | None = 0.55,
    chunks_per_part: int = 2,
) -> tuple[MultiPartRoute, _ScriptedRetriever]:
    retriever = _ScriptedRetriever(script)
    generator = Generator(
        LLMClient(llm or FakeLLM(mode="cite_first")),
        prompt_name="answer_multi",
        prompt_version="1.0.0",
    )
    route = MultiPartRoute(
        retriever,  # type: ignore[arg-type]
        _Catalog(),  # type: ignore[arg-type]
        generator,
        chunks_per_part=chunks_per_part,
        min_vector_similarity=gate,
    )
    return route, retriever


ACCESS = AccessContext(org_id=uuid4(), hub_id=uuid4(), user_tags=frozenset())


async def test_each_part_is_routed_on_its_own_with_its_own_small_retrieval() -> None:
    tables = [_chunk(f"table {i}") for i in range(4)]
    prompts = [_chunk("prompt text")]
    route, retriever = _route(
        {
            "What tables are there in this paper?": (tables, 0.8),
            "List all the prompts used in the process.": (prompts, 0.7),
            "What are the documents being utilised?": ([], None),
        }
    )
    split = split_parts(FOUR)
    assert split is not None
    plan = await route.plan(split, ACCESS)

    kinds = {p.number: p.kind for p in plan.parts}
    assert kinds == {1: "retrieve", 2: "catalog", 3: "catalog", 4: "retrieve"}
    assert "Can you list out the documents?" not in retriever.calls  # catalog part: no retrieval
    assert len(plan.parts[0].chunks) == 2  # capped per part, so no part crowds out the rest
    assert len(plan.bundle.items) == 3
    assert plan.model_question == (
        "1. What tables are there in this paper?\n4. List all the prompts used in the process."
    )


async def test_a_part_with_weak_vector_similarity_is_unsupported_without_a_model_call() -> None:
    route, _ = _route({"What is A?": ([_chunk("a")], 0.30), "What is B?": ([_chunk("b")], 0.20)})
    split = split_parts("What is A? What is B?")
    assert split is not None
    plan = await route.plan(split, ACCESS)
    assert plan.model_question is None
    result = route.compose(plan, None)
    assert result.refusal is True and result.refusal_reason == RefusalReason.low_relevance
    assert result.answer.count(UNSUPPORTED_MESSAGE) == 2


async def test_chunks_found_by_two_parts_are_sent_once() -> None:
    shared = _chunk("shared passage")
    route, _ = _route({"What is A?": ([shared], 0.9), "What is B?": ([shared], 0.9)})
    split = split_parts("What is A? What is B?")
    assert split is not None
    plan = await route.plan(split, ACCESS)
    assert len(plan.bundle.items) == 1


async def test_answer_is_written_in_the_original_order_with_server_blocks_between() -> None:
    llm = FakeLLM(
        responses=lambda _p: json.dumps(
            {
                "answer": "Q1: Three tables [[chunk:S1]].\nQ4: Prompt A and B [[chunk:S2]].",
                "citations": ["S1", "S2"],
                "refusal": False,
                "refusal_reason": None,
            }
        )
    )
    route, _ = _route(
        {
            "What tables are there in this paper?": ([_chunk("tables")], 0.8),
            "List all the prompts used in the process.": ([_chunk("prompts")], 0.7),
            "What are the documents being utilised?": ([], None),
        },
        llm,
    )
    split = split_parts(FOUR)
    assert split is not None
    plan = await route.plan(split, ACCESS)
    model_result = await route.generator.generate(plan.model_question or "", plan.bundle)
    final = route.compose(plan, model_result)

    text = final.answer
    order = [text.index(f"**{n}. ") for n in (1, 2, 3, 4)]
    assert order == sorted(order)
    assert "Three tables" in text
    assert text.count("- Doc A") == 2  # parts 2 and 3 both come from the database
    assert text.count(ENUMERATION_CAVEAT) == 1  # only the "list all" part
    assert text.index(ENUMERATION_CAVEAT) > text.index("**4. ")
    assert final.kind == ResponseKind.answer and final.refusal is False
    assert len(final.citations) == 2  # citations still come from the validated result


async def test_a_model_that_ignores_the_markers_still_returns_every_part() -> None:
    llm = FakeLLM(
        responses=lambda _p: json.dumps(
            {
                "answer": "Both are described [[chunk:S1]].",
                "citations": ["S1"],
                "refusal": False,
                "refusal_reason": None,
            }
        )
    )
    route, _ = _route(
        {"What is A?": ([_chunk("a")], 0.9), "Can you list out the documents?": ([], None)},
        llm,
    )
    split = split_parts("What is A? Can you list out the documents?")
    assert split is not None
    plan = await route.plan(split, ACCESS)
    final = route.compose(
        plan, await route.generator.generate(plan.model_question or "", plan.bundle)
    )
    assert "Both are described" in final.answer
    assert "- Doc A" in final.answer  # the database-made part is not lost


async def test_summary_part_is_deferred_and_overflow_is_reported() -> None:
    route, _ = _route({"What is A?": ([_chunk("a")], 0.9)})
    split = split_parts("What is A? Summarize the document. What is C? What is D? What is E?", 3)
    assert split is not None
    plan = await route.plan(split, ACCESS)
    assert [p.kind for p in plan.parts][1] == "deferred"
    result = route.compose(
        plan, await route.generator.generate(plan.model_question or "", plan.bundle)
    )
    assert DEFERRED_MESSAGE in result.answer
    assert "2 more were not handled" in result.answer


async def test_when_the_model_refuses_everything_a_catalog_part_still_gets_its_answer() -> None:
    llm = FakeLLM(
        responses=lambda _p: json.dumps(
            {"answer": "No.", "citations": [], "refusal": True, "refusal_reason": "none"}
        )
    )
    route, _ = _route(
        {"What is A?": ([_chunk("a")], 0.9), "Can you list out the documents?": ([], None)}, llm
    )
    split = split_parts("What is A? Can you list out the documents?")
    assert split is not None
    plan = await route.plan(split, ACCESS)
    final = route.compose(
        plan, await route.generator.generate(plan.model_question or "", plan.bundle)
    )
    assert final.refusal is False and final.kind == ResponseKind.catalog
    assert final.citations == []
    assert "- Doc A" in final.answer and UNSUPPORTED_MESSAGE in final.answer
