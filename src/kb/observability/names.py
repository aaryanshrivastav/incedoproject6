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
OTHER = "other"
