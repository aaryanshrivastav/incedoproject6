"""Chunk sizes are measured in the embedder's tokens, not characters / 4 (audit M7)."""

from typing import Any

import pytest

from kb.domain.documents import Block, BlockType, ParsedDocument
from kb.ingestion.chunkers.recursive import ChunkingConfig, chunk
from kb.ingestion.pipeline import IngestionPipeline
from kb.ingestion.tokens import ApproxTokenCounter, counter_for, embedder_input_limit
from kb.llm.fakes import FakeEmbedder
from kb.llm.sentence_transformers import TokenizerCounter


class _CountingEmbedder(FakeEmbedder):
    max_input_tokens = 100

    def count_tokens(self, text: str) -> int:
        return len(text.split())


def test_fakes_keep_the_cheap_estimate_and_have_no_input_limit() -> None:
    fake = FakeEmbedder()

    assert isinstance(counter_for(fake), ApproxTokenCounter)
    assert embedder_input_limit(fake) is None


def test_an_embedder_that_can_count_is_used_as_the_counter() -> None:
    embedder = _CountingEmbedder()

    assert counter_for(embedder) is embedder
    assert embedder_input_limit(embedder) == 100


def test_pipeline_uses_the_embedders_counter_and_never_exceeds_its_input_limit() -> None:
    embedder = _CountingEmbedder()
    pipeline = IngestionPipeline(embedder, session_factory=object())  # type: ignore[arg-type]

    assert pipeline.token_counter is embedder
    assert pipeline.chunk_config.max_tokens == 100
    assert pipeline.chunk_config.target_tokens <= 100
    assert pipeline.chunk_config.overlap_tokens < 100

    explicit = IngestionPipeline(
        embedder,
        session_factory=object(),  # type: ignore[arg-type]
        chunk_config=ChunkingConfig(max_tokens=60, target_tokens=50, overlap_tokens=5),
    )
    assert explicit.chunk_config.max_tokens == 60  # smaller than the limit: untouched


def test_tokenizer_counter_counts_without_special_tokens_and_handles_empty() -> None:
    seen: dict[str, Any] = {}

    def _tokenizer(text: str, **kwargs: Any) -> dict[str, list[int]]:
        seen.update(kwargs)
        return {"input_ids": list(range(len(text.split())))}

    counter = TokenizerCounter(_tokenizer)

    assert counter.count_tokens("") == 0
    assert counter.count_tokens("a b c") == 3
    assert seen["add_special_tokens"] is False and seen["truncation"] is False


def _real_bge_tokenizer() -> Any:
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained("BAAI/bge-base-en-v1.5", local_files_only=True)
    except Exception:
        pytest.skip("BAAI/bge-base-en-v1.5 tokenizer is not in the local Hugging Face cache")


def test_with_the_real_tokenizer_number_heavy_chunks_stay_within_the_embedder_limit() -> None:
    """The old estimate let such chunks run past 512 wordpieces and be cut off when embedded."""
    real = TokenizerCounter(_real_bge_tokenizer())
    approx = ApproxTokenCounter()
    rows = " ".join(f"{i * 7919 % 100000:05d}-{i * 104729 % 9973:04d}" for i in range(1500))
    doc = ParsedDocument(
        title="t",
        blocks=[Block(type=BlockType.PARAGRAPH, text=rows)],
        page_count=1,
        used_ocr=False,
        metadata={},
    )

    # the estimate really is wrong for this kind of text
    assert real.count_tokens(rows[:2000]) > 1.5 * approx.count_tokens(rows[:2000])

    config = ChunkingConfig(max_tokens=510, target_tokens=400, overlap_tokens=50)
    chunks = chunk(doc, config, real)
    assert len(chunks) > 1
    assert max(real.count_tokens(c.text) for c in chunks) <= 510

    estimated = chunk(doc, config, approx)
    assert max(real.count_tokens(c.text) for c in estimated) > 512  # the defect being fixed


def test_embedder_counts_with_its_own_tokenizer_and_reports_its_input_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    class _Tok:
        def __call__(self, text: str, **_: Any) -> dict[str, list[int]]:
            return {"input_ids": list(range(len(text)))}  # one token per character

    class _Model:
        tokenizer = _Tok()
        max_seq_length = 128

        def __init__(self, name: str) -> None:
            self.name = name

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = _Model  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    from kb.llm.sentence_transformers import SentenceTransformersEmbedder

    embedder = SentenceTransformersEmbedder("m", 2)

    assert embedder.count_tokens("abcd") == 4
    assert embedder.max_input_tokens == 126  # room for [CLS] and [SEP]
    assert counter_for(embedder) is embedder


def test_overlap_of_text_without_sentence_breaks_is_bounded_not_the_whole_previous_chunk() -> None:
    """Without this, each chunk's overlap grew to include the entire previous chunk."""
    doc = ParsedDocument(
        title="t",
        blocks=[Block(type=BlockType.PARAGRAPH, text=" ".join(f"w{i}" for i in range(2000)))],
        page_count=1,
        used_ocr=False,
        metadata={},
    )
    config = ChunkingConfig(max_tokens=100, target_tokens=80, overlap_tokens=10, min_tokens=0)
    counter = ApproxTokenCounter()

    chunks = chunk(doc, config, counter)

    assert len(chunks) > 5
    assert max(counter.count_tokens(c.text) for c in chunks) <= config.max_tokens
