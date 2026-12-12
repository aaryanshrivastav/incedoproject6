"""Query-embedding cache: hit and miss, model change, size cap, Redis failure, no text (D-152)."""

import pytest

from kb.cache.embeddings import (
    EmbeddingCache,
    embedding_model_id,
    normalize_query,
    pack_vector,
    query_digest,
    unpack_vector,
)
from kb.llm.fakes import FakeEmbedder
from kb.llm.instrumented import InstrumentedEmbedder
from kb.observability import metrics as obs_metrics
from tests.fake_redis import FakeRedis

SECRET_QUERY = "What is Zebra-Plant-Text-48151623's salary?"


class CountingEmbedder(FakeEmbedder):
    def __init__(self, dimension: int = 8, model_name: str = "m1") -> None:
        super().__init__(dimension=dimension, model_name=model_name)
        self.query_calls = 0

    async def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        return await super().embed_query(text)


def cache_for(redis: FakeRedis, model: str = "m1", dim: int = 8, **kw: int) -> EmbeddingCache:
    return EmbeddingCache(
        redis,
        model_id=embedding_model_id("fake", model, dim),
        dimension=dim,
        ttl_seconds=kw.get("ttl_seconds", 60),
        max_keys=kw.get("max_keys", 100),
    )


def counter(result: str) -> float:
    metrics = obs_metrics.current()
    assert metrics is not None
    return (
        metrics.registry.get_sample_value(
            "kb_cache_requests_total", {"cache": "embedding", "result": result}
        )
        or 0.0
    )


@pytest.fixture(autouse=True)
def metrics() -> object:
    obs_metrics.install(obs_metrics.Metrics(routes=set(), models=set(), prompts=set()))
    yield None
    obs_metrics.install(None)


async def test_the_second_identical_query_is_a_hit_and_skips_the_model() -> None:
    inner = CountingEmbedder()
    wrapped = InstrumentedEmbedder(inner, cache=cache_for(FakeRedis()))

    first = await wrapped.embed_query("vacation days")
    second = await wrapped.embed_query("vacation days")

    assert first == second
    assert inner.query_calls == 1
    assert (counter("miss"), counter("hit")) == (1.0, 1.0)


async def test_whitespace_variants_share_one_entry_but_case_variants_do_not() -> None:
    inner = CountingEmbedder()
    wrapped = InstrumentedEmbedder(inner, cache=cache_for(FakeRedis()))

    await wrapped.embed_query("Vacation   Days ")
    await wrapped.embed_query("Vacation Days")
    assert inner.query_calls == 1
    await wrapped.embed_query("vacation days")  # a different question (audit phase 7, F8)
    assert inner.query_calls == 2


async def test_a_different_embedding_model_misses() -> None:
    redis = FakeRedis()
    one, two = CountingEmbedder(model_name="m1"), CountingEmbedder(model_name="m2")
    await InstrumentedEmbedder(one, cache=cache_for(redis, "m1")).embed_query("vacation days")
    await InstrumentedEmbedder(two, cache=cache_for(redis, "m2")).embed_query("vacation days")

    assert (one.query_calls, two.query_calls) == (1, 1)
    assert len({k for k in redis.kv if k.startswith("emb:")}) == 2


async def test_a_different_dimension_or_query_prefix_is_a_different_model_id() -> None:
    assert embedding_model_id("p", "m", 768) != embedding_model_id("p", "m", 384)
    assert embedding_model_id("p", "m", 768, "query: ") != embedding_model_id("p", "m", 768)


async def test_the_key_has_the_documented_shape() -> None:
    cache = cache_for(FakeRedis())
    assert cache.key("Hello") == f"emb:{cache.model_id}:{query_digest('Hello')}"
    assert len(query_digest("x")) == 64


async def test_no_query_text_is_stored_in_a_key_or_a_value() -> None:
    redis = FakeRedis()
    wrapped = InstrumentedEmbedder(CountingEmbedder(), cache=cache_for(redis))

    await wrapped.embed_query(SECRET_QUERY)

    everything = " ".join(
        [*redis.kv, *redis.kv.values(), *redis.zsets, *(k for z in redis.zsets.values() for k in z)]
    )
    assert redis.kv, "nothing was cached"
    for fragment in ("Zebra", "zebra", "48151623", "salary", normalize_query(SECRET_QUERY)):
        assert fragment not in everything


async def test_a_redis_failure_bypasses_the_cache_without_an_error() -> None:
    inner = CountingEmbedder()
    wrapped = InstrumentedEmbedder(inner, cache=cache_for(FakeRedis(fail=True)))

    vector = await wrapped.embed_query("vacation days")

    assert len(vector) == 8 and inner.query_calls == 1
    assert counter("bypass") >= 1.0


async def test_a_corrupt_cached_value_is_a_counted_miss_and_is_replaced() -> None:
    redis = FakeRedis()
    cache = cache_for(redis)
    inner = CountingEmbedder()
    wrapped = InstrumentedEmbedder(inner, cache=cache)
    await wrapped.embed_query("vacation days")
    redis.kv[cache.key("vacation days")] = "not-base64!!"

    vector = await wrapped.embed_query("vacation days")

    assert len(vector) == 8 and inner.query_calls == 2
    assert counter("invalid") == 1.0
    assert unpack_vector(redis.kv[cache.key("vacation days")], 8) == vector


async def test_a_vector_of_the_wrong_length_is_never_stored() -> None:
    redis = FakeRedis()
    cache = cache_for(redis, dim=8)
    await cache.put("q", [0.1] * 4)
    assert redis.kv == {}


async def test_the_cache_keeps_at_most_max_keys_and_drops_the_oldest() -> None:
    redis = FakeRedis()
    cache = cache_for(redis, max_keys=3)
    for i in range(6):
        await cache.put(f"query {i}", [float(i)] * 8)

    keys = [k for k in redis.kv if k.startswith("emb:")]
    assert len(keys) == 3
    assert cache.key("query 5") in keys and cache.key("query 0") not in keys


async def test_entries_expire_after_the_ttl() -> None:
    redis = FakeRedis()
    cache = cache_for(redis, ttl_seconds=123)
    await cache.put("q", [0.5] * 8)
    assert redis.ttls[cache.key("q")] == 123


def test_a_packed_vector_round_trips_exactly() -> None:
    vector = [0.1, -0.25, 1e-9, 3.141592653589793]
    assert unpack_vector(pack_vector(vector), 4) == vector
    assert unpack_vector(pack_vector(vector), 5) is None
