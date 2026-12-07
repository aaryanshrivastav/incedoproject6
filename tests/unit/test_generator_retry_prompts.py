"""Retry instructions are versioned prompt files, not inline strings (audit L1, X1; D-066).

The wording must stay byte-identical to what the code sent before it moved into files, and the
JSON and streaming generation paths must share one retry rule.
"""

import json
import re
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from kb.domain.answers import AnswerResult, RefusalReason
from kb.domain.protocols import LLMResponse
from kb.domain.retrieval import ContextBundle, ContextItem
from kb.evaluation.metrics.judge import NativeJudgeEvaluator
from kb.generation.generator import Generator
from kb.generation.prompts import PromptLoadError, get_prompts_dir, load_prompt, sha256_of
from kb.llm.client import LLMClient
from kb.llm.fakes import FakeLLM

# The text the code sent before these instructions moved into prompt files (appended to the
# user prompt after a blank line). Written out here so a drift in the files is caught.
LEGACY_JSON_RETRY = (
    "IMPORTANT: Your previous response was not valid JSON. "
    "You must output ONLY a valid JSON object matching the required schema."
)
LEGACY_UNCITED_RETRY = (
    "CRITICAL: Previous answer contained zero valid citations from <context>.\n"
    "Every claim must cite a source label such as [[chunk:S1]]. "
    "If context lacks evidence, "
    "declare a refusal."
)
LEGACY_JUDGE_RETRY = (
    "IMPORTANT: Your previous output was not valid JSON. "
    "Output ONLY a valid JSON object matching the schema."
)

_SRC = Path(__file__).resolve().parents[2] / "src" / "kb"


def _bundle() -> ContextBundle:
    item = ContextItem(
        chunk_id=UUID(int=7, version=4),
        document_id=uuid4(),
        document_title="Doc",
        source_uri="file:///doc.txt",
        ordinal=0,
        text="Leave is 16 weeks.",
        content_hash="h",
        final_score=0.9,
    )
    return ContextBundle(items=[item], total_tokens=10, top_score=0.9, reranked=True)


def _cited_json() -> str:
    return json.dumps(
        {
            "answer": "Leave is 16 weeks. [[chunk:S1]]",
            "citations": ["S1"],
            "refusal": False,
            "refusal_reason": None,
        }
    )


def _uncited_json() -> str:
    return json.dumps(
        {"answer": "Something.", "citations": [], "refusal": False, "refusal_reason": None}
    )


async def _run(fake: FakeLLM, *, stream: bool) -> AnswerResult:
    generator = Generator(LLMClient(fake), on_uncited="retry")
    bundle = _bundle()
    if not stream:
        return await generator.generate("Q?", bundle)
    results = [p async for k, p in generator.generate_stream("Q?", bundle) if k == "result"]
    assert isinstance(results[0], AnswerResult)
    return results[0]


# ------------------------------------------------------------------ the files and their wording


@pytest.mark.parametrize(
    ("name", "legacy"),
    [
        ("answer_retry_json", LEGACY_JSON_RETRY),
        ("answer_retry_uncited", LEGACY_UNCITED_RETRY),
        ("judge_retry_json", LEGACY_JUDGE_RETRY),
    ],
)
def test_retry_prompt_files_keep_the_exact_legacy_wording(name: str, legacy: str) -> None:
    """Each file's body equals the string the code used to send, and carries a version header."""
    meta, body = load_prompt(name, "1.0.0")

    assert body == legacy
    assert (meta.name, meta.version) == (name, "1.0.0")
    assert meta.purpose
    assert meta.changelog


def test_missing_retry_prompt_fails_when_the_generator_is_built(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Retry prompts are loaded up front, like the answer prompt, so a missing file fails fast."""
    answer_src = get_prompts_dir() / "answer.v2.0.0.md"
    (tmp_path / "answer.v2.0.0.md").write_text(answer_src.read_text(encoding="utf-8"), "utf-8")
    (tmp_path / "registry.json").write_text(
        '{"prompts": {"answer": {"active": "2.0.0", "history": []}}}', encoding="utf-8"
    )
    (tmp_path / "registry.lock").write_text(
        f"{sha256_of(tmp_path / 'answer.v2.0.0.md')}  answer.v2.0.0.md\n", encoding="utf-8"
    )
    monkeypatch.setattr("kb.generation.prompts.get_prompts_dir", lambda: tmp_path)

    with pytest.raises(PromptLoadError, match="answer_retry_json"):
        Generator(LLMClient(FakeLLM()))


# ------------------------------------------------------------------ one retry rule, both paths


@pytest.mark.parametrize("stream", [False, True])
async def test_json_retry_sends_the_prompt_file_text_after_the_user_prompt(stream: bool) -> None:
    """A malformed answer is retried once with the user prompt plus the file's instruction."""
    fake = FakeLLM(responses=["not json", _cited_json()])

    result = await _run(fake, stream=stream)

    assert result.refusal is False
    first, retry = fake.history[0]["prompt"], fake.history[1]["prompt"]
    assert retry == f"{first}\n\n{LEGACY_JSON_RETRY}"
    assert len(fake.history) == 2


@pytest.mark.parametrize("stream", [False, True])
async def test_failed_json_retry_refuses_and_counts_both_calls(stream: bool) -> None:
    """Two malformed replies refuse as invalid_model_output and sum the tokens of both calls."""
    fake = FakeLLM(responses=["not json", "still not json"])

    result = await _run(fake, stream=stream)

    assert result.refusal_reason == RefusalReason.invalid_model_output
    assert len(fake.history) == 2
    expected_prompt = sum(
        len(e["prompt"].split()) + len((e["system_prompt"] or "").split()) for e in fake.history
    )
    assert result.usage.prompt_tokens == expected_prompt


class _SwitchingModelLLM(FakeLLM):
    """Reports ``first-model`` for the first call and ``retry-model`` for any later generate()."""

    def __init__(self, responses: list[str]) -> None:
        super().__init__(responses=responses, model_name="first-model")

    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        later_call = bool(self.history)
        res = await super().generate(
            prompt, system_prompt=system_prompt, temperature=temperature, max_tokens=max_tokens
        )
        return res.model_copy(update={"model": "retry-model" if later_call else "first-model"})


@pytest.mark.parametrize("stream", [False, True])
async def test_retry_response_model_name_wins_in_both_paths(stream: bool) -> None:
    """After a JSON retry the result carries the retry response's model name in both paths."""
    fake = _SwitchingModelLLM(responses=["not json", _cited_json()])

    result = await _run(fake, stream=stream)

    assert result.model == "retry-model"


@pytest.mark.parametrize("stream", [False, True])
async def test_uncited_retry_sends_the_prompt_file_text(stream: bool) -> None:
    """An answer with no valid citation is retried once with the uncited-retry file text."""
    fake = FakeLLM(responses=[_uncited_json(), _cited_json()])

    result = await _run(fake, stream=stream)

    assert result.refusal is False
    first, retry = fake.history[0]["prompt"], fake.history[1]["prompt"]
    assert retry == f"{first}\n\n{LEGACY_UNCITED_RETRY}"


# ------------------------------------------------------------------ the judge's retry


async def test_judge_retry_sends_the_judge_prompt_file_text() -> None:
    """The judge retries a malformed reply with judge_retry_json appended to its prompt."""
    fake = FakeLLM(responses=["not json", '{"claims": []}'])
    judge = NativeJudgeEvaluator(LLMClient(fake))

    await judge._call_json_with_retry("system", "user prompt")

    assert fake.history[1]["prompt"] == f"user prompt\n\n{LEGACY_JUDGE_RETRY}"
    assert fake.history[1]["system_prompt"] == "system"


def test_judge_retry_prompt_is_not_part_of_the_eval_config_hash_inputs() -> None:
    """judge_retry_json is deliberately outside prompt_versions, so baseline hashes stay put."""
    judge = NativeJudgeEvaluator(LLMClient(FakeLLM()))

    assert "judge_retry_json" not in judge.prompt_versions


# ------------------------------------------------------------------ I9 guard


@pytest.mark.parametrize("relative", ["generation/generator.py", "evaluation/metrics/judge.py"])
def test_no_inline_retry_instruction_strings_remain(relative: str) -> None:
    """Invariant I9: retry instructions live in prompts/, not in string literals in the code."""
    source = (_SRC / relative).read_text(encoding="utf-8")

    assert not re.search(r'"(IMPORTANT|CRITICAL):', source)


@pytest.mark.parametrize("stream", [False, True])
async def test_each_retry_is_recorded_on_the_trace_before_it_runs(
    stream: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F4 (audit phase 6): a retry names its prompt, version and hash on the trace, in order."""
    import kb.generation.generator as gen_module

    events: list[str] = []
    real_generate = LLMClient.generate

    async def recording_generate(self: LLMClient, prompt: str, **kwargs: object) -> LLMResponse:
        events.append("call")
        return await real_generate(self, prompt, **kwargs)  # type: ignore[arg-type]

    def recording_note(name: str, version: str, sha256: str = "") -> None:
        events.append(f"note:{name}@{version}")

    monkeypatch.setattr(gen_module, "note_prompt", recording_note)
    monkeypatch.setattr(LLMClient, "generate", recording_generate)
    fake = FakeLLM(responses=["not json", _cited_json()])

    await _run(fake, stream=stream)

    retry_version = load_prompt("answer_retry_json")[0].version
    retry_note = events.index(f"note:answer_retry_json@{retry_version}")
    answer_version = load_prompt("answer")[0].version
    # The first attempt is noted before anything else. The streaming path opens its first call
    # with stream(), which this test does not wrap, so only the retry's own call is counted.
    assert events[0] == f"note:answer@{answer_version}"
    assert events[retry_note + 1] == "call"  # the retry runs straight after its note
    assert events.count(f"note:answer_retry_json@{retry_version}") == 1
