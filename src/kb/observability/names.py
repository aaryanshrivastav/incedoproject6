"""Fixed vocabularies shared by tracing and metrics: every metric label comes from one of these."""

STAGES: tuple[str, ...] = (
    "guard_input",
    "rewrite",
    "embed_query",
    "retrieve",
    "rerank",
    "context_guard",
    "assemble",
    "generate",
    "citations",
    "guard_output",
    "persist",
)
INGEST_STAGES: tuple[str, ...] = ("ingest_parse", "ingest_chunk", "ingest_embed", "ingest_write")
PURPOSES: tuple[str, ...] = ("answer", "rewrite", "guard", "judge", "embed", "rerank")
# Purposes whose cost counts towards a request (judge calls run in evaluation, not on a request).
REQUEST_PURPOSES: frozenset[str] = frozenset(("answer", "rewrite", "guard", "embed"))
OUTCOMES: tuple[str, ...] = ("answered", "refused", "blocked", "error", "cancelled", "completed")
CALL_OUTCOMES: tuple[str, ...] = ("ok", "error", "cancelled")
GUARD_STAGES: tuple[str, ...] = (
    "input",
    "context",
    "output",
    "grounding",
    "classifier",
    "refusal",
    "dictated",
    "leak",
    "pii",
    "topic",
    "links",
    "snippets",
    "moderation",
)
GUARD_ACTIONS: tuple[str, ...] = (
    "allow",
    "flag",
    "block",
    "redact",
    "refuse",
    "none",
    "blocked",
    "redacted",
)
RATE_BUCKETS: tuple[str, ...] = (
    "default",
    "query",
    "upload",
    "ip",
    "guest_signin",
    "guest_query",
)
STREAM_MODES: tuple[str, ...] = ("provisional", "validated", "none")
# Resilience (7.2, D-148 to D-151). Why a model call was retried, why the gate refused one, and
# which optional stage ran without its normal result.
RETRY_REASONS: tuple[str, ...] = ("timeout", "overloaded", "unavailable")
QUEUE_REJECTIONS: tuple[str, ...] = ("full", "timeout")
DEGRADED_COMPONENTS: tuple[str, ...] = ("rerank",)
# Caches and quotas (7.3, D-152 to D-154). ``bypass`` is a Redis failure, ``invalid`` a cached
# value whose signature did not verify.
CACHE_NAMES: tuple[str, ...] = ("embedding", "answer")
CACHE_RESULTS: tuple[str, ...] = ("hit", "miss", "bypass", "invalid")
QUOTA_NAMES: tuple[str, ...] = (
    "guest_signups",
    "documents",
    "upload_bytes",
    "conversations",
    "messages",
    "queries_daily",
)
CIRCUIT_STATES: dict[str, int] = {"closed": 0, "half_open": 1, "open": 2}
OTHER = "other"
