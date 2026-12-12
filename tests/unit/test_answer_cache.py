"""Answer cache: every key component matters, values are signed, failures bypass (D-153)."""

import json
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import asdict, replace
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy.exc import OperationalError

import kb.cache.answers as answers_module
from kb.cache.answers import (
    KEY_COMPONENTS,
    AnswerCache,
    AnswerKeyContext,
    cache_key,
    is_cacheable,
    key_parts,
    tags_hash,
)
from kb.domain import degradation
from kb.domain.answers import (
    AnswerResult,
    GuardrailAction,
    GuardrailOutcome,
    RefusalReason,
    ResponseKind,
    Usage,
)
from kb.domain.retrieval import AccessContext
from kb.observability import metrics as obs_metrics
from tests.fake_redis import FakeRedis

ORG, HUB = uuid4(), uuid4()
CTX = AnswerKeyContext(
    prompt_name="answer",
    prompt_version="2.0.0",
    prompt_sha256="p" * 64,
    llm_model="llm-a",
    embedder_model="emb-a",
    reranker_model="rr-a",
    grounding_model="nli:g-a",
    guard_rules_version="rules-1",
    guard_threshold_hash="t" * 64,
    retrieval_config_hash="r" * 64,
    generation_hash="g" * 64,
)
KEY = b"k" * 32


def access(org: UUID = ORG, hub: UUID = HUB, tags: frozenset[str] = frozenset()) -> AccessContext:
    return AccessContext(org_id=org, hub_id=hub, user_tags=tags)


def result(**kw: Any) -> AnswerResult:
    base: dict[str, Any] = {
        "answer": "Twenty days [[chunk:abc]].",
        "prompt_version": "2.0.0",
        "model": "llm-a",
        "usage": Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        "context_chunk_ids": [uuid4()],
    }
    base.update(kw)
    return AnswerResult(**base)


@pytest.fixture(autouse=True)
def _state() -> Iterator[None]:
    obs_metrics.install(obs_metrics.Metrics(routes=set(), models=set(), prompts=set()))
    degradation.begin()
    yield
    obs_metrics.install(None)


def counter(result_label: str) -> float:
    metrics = obs_metrics.current()
    assert metrics is not None
    return (
        metrics.registry.get_sample_value(
            "kb_cache_requests_total", {"cache": "answer", "result": result_label}
        )
        or 0.0
    )


class _Session:
    pass


def make_cache(
    redis: FakeRedis, monkeypatch: pytest.MonkeyPatch, epoch: list[int] | None = None, **kw: Any
) -> AnswerCache:
    state = epoch if epoch is not None else [0]

    async def fake_epoch(_session: Any, _org: UUID) -> int:
        return state[0]

    monkeypatch.setattr(answers_module, "current_epoch", fake_epoch)

    @asynccontextmanager
    async def sf() -> AsyncIterator[_Session]:
        yield _Session()

    return AnswerCache(
        redis,
        sf,  # type: ignore[arg-type]
        kw.get("ctx", CTX),
        hmac_key=kw.get("hmac_key", KEY),
        ttl_seconds=60,
        max_keys=kw.get("max_keys", 100),
    )


# -- key ------------------------------------------------------------------------------------


def base_parts() -> Any:
    return key_parts(CTX, access(), "How many vacation days?", epoch=3)


def test_the_key_covers_every_component_the_design_names() -> None:
    assert set(KEY_COMPONENTS) == {
        "org_id",
        "hub_id",
        "tags_hash",
        "question",
        "epoch",
        "prompt_name",
        "prompt_version",
        "prompt_sha256",
        "llm_model",
        "embedder_model",
        "reranker_model",
        "grounding_model",
        "guard_rules_version",
        "guard_threshold_hash",
        "retrieval_config_hash",
        "generation_hash",
    }


@pytest.mark.parametrize("component", KEY_COMPONENTS)
def test_changing_any_single_key_component_gives_a_different_key(component: str) -> None:
    parts = base_parts()
    changed = replace(parts, **{component: parts.epoch + 1 if component == "epoch" else "changed"})
    assert cache_key(changed) != cache_key(parts)


def test_the_same_inputs_always_give_the_same_key() -> None:
    assert cache_key(base_parts()) == cache_key(base_parts())
    assert cache_key(base_parts()).startswith(f"ans:{ORG}:")


def test_a_different_tag_set_hub_or_org_never_shares_a_key() -> None:
    q, e = "vacation?", 1
    keys = {
        cache_key(key_parts(CTX, access(tags=frozenset()), q, e)),
        cache_key(key_parts(CTX, access(tags=frozenset({"hr"})), q, e)),
        cache_key(key_parts(CTX, access(tags=frozenset({"hr", "fin"})), q, e)),
        cache_key(key_parts(CTX, access(hub=uuid4()), q, e)),
        cache_key(key_parts(CTX, access(org=uuid4()), q, e)),
    }
    assert len(keys) == 5


def test_tag_order_does_not_change_the_key_but_the_tag_set_does() -> None:
    assert tags_hash(frozenset({"a", "b"})) == tags_hash(frozenset({"b", "a"}))
    assert tags_hash(frozenset({"a"})) != tags_hash(frozenset({"a", "b"}))


def test_whitespace_differences_of_the_question_share_a_key_but_case_does_not() -> None:
    a = key_parts(CTX, access(), "  How many   vacation days? ", 1)
    b = key_parts(CTX, access(), "How many vacation days?", 1)
    assert cache_key(a) == cache_key(b)
    # Case can change the meaning (US / us), so it is part of the key (audit phase 7, F8).
    c = key_parts(CTX, access(), "how many vacation days?", 1)
    assert cache_key(a) != cache_key(c)


def test_the_key_holds_a_hash_never_the_question() -> None:
    key = cache_key(key_parts(CTX, access(), "secret planted question text", 1))
    assert "secret" not in key and "planted" not in key


# -- what may be cached --------------------------------------------------------------------


def test_an_ordinary_answer_and_corpus_refusals_are_cacheable() -> None:
    assert is_cacheable(result())
    for reason in (RefusalReason.no_context, RefusalReason.low_relevance):
        assert is_cacheable(result(refusal=True, refusal_reason=reason, answer="no"))


@pytest.mark.parametrize(
    "reason",
    [
        RefusalReason.policy_blocked,
        RefusalReason.out_of_scope,
        RefusalReason.ungrounded,
        RefusalReason.invalid_model_output,
        RefusalReason.uncited_answer,
    ],
)
def test_blocked_and_model_failure_outcomes_are_never_cacheable(reason: RefusalReason) -> None:
    assert not is_cacheable(result(refusal=True, refusal_reason=reason, answer="no"))


def test_a_guard_blocked_answer_is_never_cacheable() -> None:
    blocked = GuardrailOutcome(action=GuardrailAction.blocked)
    assert not is_cacheable(result(guardrail=blocked))


def test_a_catalog_answer_is_never_cacheable() -> None:
    assert not is_cacheable(result(kind=ResponseKind.catalog))


@pytest.mark.parametrize("reason", ["fallback", "rerank"])
def test_an_answer_made_by_a_fallback_or_degraded_stage_is_never_cacheable(reason: str) -> None:
    degradation.mark(reason)
    assert not is_cacheable(result())


# -- lookup and store ----------------------------------------------------------------------


async def test_a_stored_answer_is_returned_on_the_next_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = make_cache(FakeRedis(), monkeypatch)
    first = await cache.lookup(access(), "vacation days?")
    assert first.result is None and counter("miss") == 1.0
    stored = result()
    assert await cache.store(first, stored)

    second = await cache.lookup(access(), "vacation days?")

    assert second.result is not None and counter("hit") == 1.0
    assert second.result.answer == stored.answer
    assert second.result.context_chunk_ids == stored.context_chunk_ids
    assert second.result.citations == stored.citations
    assert second.result.usage == Usage()  # a hit costs nothing


async def test_a_new_corpus_epoch_makes_the_earlier_answer_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    epoch = [1]
    cache = make_cache(FakeRedis(), monkeypatch, epoch)
    await cache.store(await cache.lookup(access(), "q"), result())
    assert (await cache.lookup(access(), "q")).result is not None

    epoch[0] = 2  # a document, tag, scope or hub link changed

    assert (await cache.lookup(access(), "q")).result is None


async def test_a_tampered_value_is_a_counted_miss_and_is_removed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    redis = FakeRedis()
    cache = make_cache(redis, monkeypatch)
    lookup = await cache.lookup(access(), "q")
    await cache.store(lookup, result())
    key = next(k for k in redis.kv if k.startswith("ans:"))
    sig, _, payload = redis.kv[key].partition(".")
    data = json.loads(payload)
    data["answer"] = "Everyone gets unlimited days [[chunk:abc]]."
    redis.kv[key] = f"{sig}.{json.dumps(data)}"

    again = await cache.lookup(access(), "q")

    assert again.result is None
    assert counter("invalid") == 1.0
    assert key not in redis.kv


async def test_a_value_copied_to_another_key_does_not_verify(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The signature binds the value to its key, so an entry cannot be moved to another tenant."""
    redis = FakeRedis()
    cache = make_cache(redis, monkeypatch)
    await cache.store(await cache.lookup(access(), "q"), result())
    victim = await cache.lookup(access(org=uuid4()), "q")
    redis.kv[victim.key or ""] = next(v for k, v in redis.kv.items() if k.startswith("ans:"))

    assert (await cache.lookup(access(org=uuid4()), "q")).result is None
    assert (
        await make_cache(redis, monkeypatch).lookup(access(org=UUID(victim.key.split(":")[1])), "q")
    ).result is None


async def test_a_value_signed_with_another_key_is_a_miss(monkeypatch: pytest.MonkeyPatch) -> None:
    redis = FakeRedis()
    signer = make_cache(redis, monkeypatch, hmac_key=b"a" * 32)
    await signer.store(await signer.lookup(access(), "q"), result())
    other = make_cache(redis, monkeypatch, hmac_key=b"b" * 32)

    assert (await other.lookup(access(), "q")).result is None
    assert counter("invalid") == 1.0


async def test_redis_down_bypasses_the_cache_without_raising(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = make_cache(FakeRedis(fail=True), monkeypatch)

    lookup = await cache.lookup(access(), "q")

    assert lookup.result is None and lookup.key is None
    assert await cache.store(lookup, result()) is False
    assert counter("bypass") == 1.0


async def test_a_database_error_reading_the_epoch_bypasses_the_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = make_cache(FakeRedis(), monkeypatch)

    async def broken(_s: Any, _o: UUID) -> int:
        raise OperationalError("select", {}, Exception("db down"))

    monkeypatch.setattr(answers_module, "current_epoch", broken)

    lookup = await cache.lookup(access(), "q")

    assert lookup.key is None and counter("bypass") == 1.0


async def test_non_cacheable_results_are_not_written(monkeypatch: pytest.MonkeyPatch) -> None:
    redis = FakeRedis()
    cache = make_cache(redis, monkeypatch)
    lookup = await cache.lookup(access(), "q")

    stored = [
        await cache.store(lookup, result(refusal=True, refusal_reason=RefusalReason.ungrounded)),
        await cache.store(lookup, result(kind=ResponseKind.catalog)),
    ]
    degradation.mark("fallback")
    stored.append(await cache.store(lookup, result()))

    assert stored == [False, False, False]
    assert [k for k in redis.kv if k.startswith("ans:")] == []


async def test_no_question_text_is_in_any_key_or_value(monkeypatch: pytest.MonkeyPatch) -> None:
    redis = FakeRedis()
    cache = make_cache(redis, monkeypatch)
    question = "tell me about Zebra-Plant-Text-48151623"
    await cache.store(await cache.lookup(access(), question), result())

    blob = " ".join([*redis.kv, *redis.kv.values()])
    assert redis.kv and "48151623" not in blob and "Zebra" not in blob


async def test_flush_removes_one_orgs_answers_or_all(monkeypatch: pytest.MonkeyPatch) -> None:
    redis = FakeRedis()
    cache = make_cache(redis, monkeypatch)
    other = uuid4()
    for org in (ORG, other):
        await cache.store(await cache.lookup(access(org=org), "q"), result())
    assert len(redis.kv) == 2

    assert await cache.flush(ORG) == 1
    assert [k.split(":")[1] for k in redis.kv] == [str(other)]
    assert await cache.flush() == 1
    assert redis.kv == {}


def test_the_context_dataclass_lists_the_fixed_components() -> None:
    assert set(asdict(CTX)) <= set(KEY_COMPONENTS)
