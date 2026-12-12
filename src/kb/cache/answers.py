"""Answer cache (D-153): the final, guarded response of a question, signed and keyed on everything
that decides it.

Position: after the input guard and the rewrite, before retrieval. A hit skips retrieval,
reranking, generation and the output guard, because the stored value already passed them.

The key hashes, in one JSON document: the org, the hub, the sha256 of the sorted user ACL tags,
the normalized standalone redacted question, the answer prompt name, version and sha256, the
LLM, embedder, reranker and grounding model ids, the guard rules version and threshold hash, a
hash of the retrieval, context, rerank and refusal settings, a hash of the retry prompts and the
generation limits (``OLLAMA_MAX_TOKENS``, ``OLLAMA_NUM_CTX``), and **the org's current corpus
epoch, read from the database on every request**. Any change to one of them is a different key.
The epoch (bumped in the same transaction as every change that can alter what a user may see)
is what makes a stale or newly unauthorized answer unreachable, so Redis holds no
authorization state.

The value is signed with HMAC-SHA256 over the key and the payload; an entry that fails
verification is a miss, is deleted and is counted. Errors, blocked outcomes, model failures and
answers produced by a fallback model or a degraded stage are never stored.
"""

import hashlib
import hmac
import json
import logging
from dataclasses import asdict, dataclass, fields
from typing import Any
from uuid import UUID

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.cache.embeddings import normalize_query
from kb.cache.store import RedisStore
from kb.db.epoch import current_epoch
from kb.domain import degradation
from kb.domain.answers import AnswerResult, GuardrailAction, RefusalReason, ResponseKind, Usage
from kb.domain.retrieval import AccessContext
from kb.observability import metrics as obs_metrics

logger = logging.getLogger(__name__)

# Outcomes worth replaying. A model failure (invalid JSON, uncited text) or a guard block is
# not: the first is noise, the second must be decided again every time.
_CACHEABLE_REFUSALS = frozenset(
    {RefusalReason.no_context, RefusalReason.low_relevance, RefusalReason.model_declined}
)
_SIG_LEN = 64  # hex sha256


def hash_json(value: Any) -> str:
    """sha256 of the canonical JSON of ``value`` (sorted keys, no spaces, default=str)."""
    blob = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def tags_hash(tags: frozenset[str]) -> str:
    """sha256 of the sorted ACL tags (the empty set hashes too, so untagged users share a key)."""
    return hashlib.sha256("\n".join(sorted(tags)).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AnswerKeyContext:
    """The parts of the key that are fixed while the service runs (changed by a deploy)."""

    prompt_name: str
    prompt_version: str
    prompt_sha256: str
    llm_model: str
    embedder_model: str
    reranker_model: str
    grounding_model: str
    guard_rules_version: str
    guard_threshold_hash: str
    retrieval_config_hash: str
    generation_hash: str


@dataclass(frozen=True)
class AnswerKeyParts:
    """Every component of one answer cache key; a change to any of them is a different key."""

    org_id: str
    hub_id: str
    tags_hash: str
    question: str
    epoch: int
    prompt_name: str
    prompt_version: str
    prompt_sha256: str
    llm_model: str
    embedder_model: str
    reranker_model: str
    grounding_model: str
    guard_rules_version: str
    guard_threshold_hash: str
    retrieval_config_hash: str
    generation_hash: str


KEY_COMPONENTS: tuple[str, ...] = tuple(f.name for f in fields(AnswerKeyParts))


def key_parts(
    ctx: AnswerKeyContext, access: AccessContext, question: str, epoch: int
) -> AnswerKeyParts:
    """The key components for one request."""
    return AnswerKeyParts(
        org_id=str(access.org_id),
        hub_id=str(access.hub_id),
        tags_hash=tags_hash(access.user_tags),
        question=normalize_query(question),
        epoch=epoch,
        **asdict(ctx),
    )


def cache_key(parts: AnswerKeyParts) -> str:
    """``ans:{org_id}:{digest}``; the org prefix lets ``kb cache flush --org`` find its keys."""
    return f"ans:{parts.org_id}:{hash_json(asdict(parts))}"


def is_cacheable(result: AnswerResult) -> bool:
    """True for an answer, or a refusal that depends only on the corpus, produced normally.

    False for catalog answers, guard-blocked or policy refusals, model failures, and anything
    produced while a fallback model or a degraded stage was in use (D-153).
    """
    if result.kind is not ResponseKind.answer:
        return False
    if result.guardrail.action is GuardrailAction.blocked:
        return False
    if degradation.reasons():
        return False
    if result.refusal:
        return result.refusal_reason in _CACHEABLE_REFUSALS
    return True


@dataclass(frozen=True)
class CacheLookup:
    """The outcome of a lookup: the key to store under, and the cached result on a hit."""

    key: str | None
    result: AnswerResult | None = None


class AnswerCache:
    """Signed answer cache over Redis, keyed on the full request context and the corpus epoch."""

    def __init__(
        self,
        redis_client: Any,
        session_factory: async_sessionmaker[AsyncSession],
        ctx: AnswerKeyContext,
        *,
        hmac_key: bytes,
        ttl_seconds: int,
        max_keys: int,
    ) -> None:
        self._sf = session_factory
        self._ctx = ctx
        self._hmac_key = hmac_key
        self._store = RedisStore(
            redis_client, prefix="ans:", ttl_seconds=ttl_seconds, max_keys=max_keys
        )

    def _sign(self, key: str, payload: str) -> str:
        return hmac.new(self._hmac_key, f"{key}\n{payload}".encode(), hashlib.sha256).hexdigest()

    async def _epoch(self, org_id: UUID) -> int | None:
        try:
            async with self._sf() as session:
                return await current_epoch(session, org_id)
        except SQLAlchemyError as exc:
            logger.warning("answer cache: epoch read failed (%s); bypassing", type(exc).__name__)
            return None

    async def lookup(self, access: AccessContext, question: str) -> CacheLookup:
        """Read the epoch, build the key and fetch the entry; a bad entry is a counted miss."""
        epoch = await self._epoch(access.org_id)
        if epoch is None:
            obs_metrics.cache_request("answer", "bypass")
            return CacheLookup(key=None)
        key = cache_key(key_parts(self._ctx, access, question, epoch))
        raw = await self._store.get(key)
        if self._store.failed:
            obs_metrics.cache_request("answer", "bypass")
            return CacheLookup(key=None)
        if raw is None:
            obs_metrics.cache_request("answer", "miss")
            return CacheLookup(key=key)
        result = self._verify(key, raw)
        if result is None:
            obs_metrics.cache_request("answer", "invalid")
            logger.warning("answer cache: an entry failed verification and was removed")
            await self._store.delete(key)
            return CacheLookup(key=key)
        obs_metrics.cache_request("answer", "hit")
        return CacheLookup(key=key, result=result)

    def _verify(self, key: str, raw: str) -> AnswerResult | None:
        sig, _, payload = raw.partition(".")
        if len(sig) != _SIG_LEN or not hmac.compare_digest(sig, self._sign(key, payload)):
            return None
        try:
            return AnswerResult.model_validate_json(payload)
        except ValueError:
            return None

    async def store(self, lookup: CacheLookup, result: AnswerResult) -> bool:
        """Store ``result`` under ``lookup.key`` if it may be cached; True when it was written."""
        if lookup.key is None or not is_cacheable(result):
            return False
        # The token usage of the original call is not replayed: a hit costs nothing.
        payload = result.model_copy(update={"usage": Usage()}).model_dump_json()
        return await self._store.set(lookup.key, f"{self._sign(lookup.key, payload)}.{payload}")

    async def flush(self, org_id: UUID | None = None) -> int:
        """Delete every cached answer, or only ``org_id``'s; return the count."""
        return await self._store.flush(f"{org_id}:*" if org_id is not None else "*")
