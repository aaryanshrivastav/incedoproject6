"""Tests for query-side embeddings: the BGE instruction goes on queries only (audit M8)."""

import sys
import types
from typing import Any
from uuid import uuid4

import pytest

from kb.config import Settings
from kb.domain.protocols import EmbedderProtocol
from kb.domain.retrieval import AccessContext, RetrievalError
from kb.llm.factory import build_embedder
from kb.llm.fakes import FakeEmbedder
from kb.llm.sentence_transformers import SentenceTransformersEmbedder
from kb.retrieval.hybrid import HybridRetriever

PREFIX = "Represent this sentence for searching relevant passages: "


class _StubModel:
    """Stands in for SentenceTransformer: records what it was asked to encode."""

    encoded: list[list[str]] = []

    def __init__(self, name: str) -> None:
        self.name = name

    def encode(self, texts: list[str], **_: Any) -> list[list[float]]:
        type(self).encoded.append(list(texts))
        return [[1.0, 0.0] for _ in texts]


@pytest.fixture
def stub_sentence_transformers(monkeypatch: pytest.MonkeyPatch) -> type[_StubModel]:
    _StubModel.encoded = []
    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = _StubModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    return _StubModel


async def test_query_gets_the_prefix_and_passages_do_not(
    stub_sentence_transformers: type[_StubModel],
) -> None:
    embedder = SentenceTransformersEmbedder("m", 2, query_prefix=PREFIX)

    await embedder.embed(["a passage"])
    await embedder.embed_query("a question?")

    assert stub_sentence_transformers.encoded == [["a passage"], [PREFIX + "a question?"]]


async def test_empty_prefix_makes_query_and_passage_vectors_identical(
    stub_sentence_transformers: type[_StubModel],
) -> None:
    embedder = SentenceTransformersEmbedder("m", 2)

    assert await embedder.embed_query("same text") == (await embedder.embed(["same text"]))[0]
    assert stub_sentence_transformers.encoded == [["same text"], ["same text"]]


def test_settings_default_is_the_bge_query_instruction() -> None:
    assert Settings.model_fields["EMBEDDING_QUERY_PREFIX"].default == PREFIX


async def test_factory_passes_the_configured_prefix(
    stub_sentence_transformers: type[_StubModel],
) -> None:
    settings = Settings(
        EMBEDDING_PROVIDER="sentence-transformers",
        EMBEDDING_MODEL="m",
        EMBEDDING_DIM=2,
        EMBEDDING_QUERY_PREFIX="Q: ",
    )
    embedder = build_embedder(settings)

    await embedder.embed_query("hi")
    assert stub_sentence_transformers.encoded == [["Q: hi"]]


async def test_fake_embedder_query_path_matches_the_passage_path() -> None:
    fake = FakeEmbedder(dimension=8)

    assert isinstance(fake, EmbedderProtocol)
    assert await fake.embed_query("x") == (await fake.embed(["x"]))[0]


class _QuerySpyEmbedder(FakeEmbedder):
    def __init__(self, dimension: int) -> None:
        super().__init__(dimension=dimension)
        self.queries: list[str] = []
        self.passage_calls = 0

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.passage_calls += 1
        return await super().embed(texts)

    async def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return [0.0] * 3  # wrong size on purpose: stops retrieve() before it opens a session


async def test_hybrid_retrieval_embeds_the_question_with_embed_query() -> None:
    from kb.config import get_settings

    embedder = _QuerySpyEmbedder(dimension=get_settings().EMBEDDING_DIM)
    retriever = HybridRetriever(session_factory=None, embedder=embedder)  # type: ignore[arg-type]
    access = AccessContext(org_id=uuid4(), hub_id=uuid4(), user_tags=[])

    with pytest.raises(RetrievalError, match="Query vector dimension 3"):
        await retriever.retrieve("what is the leave policy?", access)

    assert embedder.queries == ["what is the leave policy?"]
    assert embedder.passage_calls == 0
