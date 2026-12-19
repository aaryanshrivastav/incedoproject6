"""Generate docs/CONFIGURATION.md from kb.config.Settings.

Usage:
    uv run python scripts/export_config_docs.py          # rewrite docs/CONFIGURATION.md
    uv run python scripts/export_config_docs.py --check  # exit 1 if the file is out of date

Every setting must appear in exactly one group below, so a new variable cannot be
added to Settings without also being documented. The unit test
tests/unit/test_config_docs.py runs --check.
"""

import argparse
import sys
from pathlib import Path
from uuid import UUID

from kb.config import Settings

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "CONFIGURATION.md"

# Settings that must be set; they have no usable default.
REQUIRED = {"DATABASE_URL", "REDIS_URL", "JWT_SECRET", "EMBEDDING_DIM"}

GROUPS: list[tuple[str, str, list[str]]] = [
    ("Core", "Application-wide behaviour.", ["APP_ENV", "LOG_LEVEL", "DEFAULT_ORG_ID"]),
    (
        "Datastores",
        "Where documents, chunks and conversations live, and the rate-limit store.",
        ["DATABASE_URL", "TEST_DATABASE_URL", "REDIS_URL"],
    ),
    (
        "Authentication and sessions",
        "JWT validation, Google sign-in and guest sessions.",
        [
            "JWT_SECRET",
            "JWT_ISSUER",
            "JWT_AUDIENCE",
            "JWT_LEEWAY_SECONDS",
            "AUTH_SESSION_TTL_SECONDS",
            "GOOGLE_CLIENT_ID",
            "SHARED_ORG_ID",
            "ADMIN_EMAILS",
            "GUEST_AUTH_ENABLED",
            "GUEST_CAN_UPLOAD",
            "GUEST_SAMPLE_DIR",
            "GUEST_RETENTION_HOURS",
        ],
    ),
    (
        "API security and limits",
        "CORS, request and upload size limits, and rate limits.",
        [
            "CORS_ALLOW_ORIGINS",
            "MAX_REQUEST_BYTES",
            "MAX_UPLOAD_BYTES",
            "INGEST_TIMEOUT_SECONDS",
            "ALLOWED_UPLOAD_EXTENSIONS",
            "TRUSTED_PROXY_COUNT",
            "RATE_LIMIT_WINDOW_SECONDS",
            "RATE_LIMIT_DEFAULT",
            "RATE_LIMIT_QUERY",
            "RATE_LIMIT_UPLOAD",
            "RATE_LIMIT_IP",
            "RATE_LIMIT_GUEST_SIGNIN",
            "RATE_LIMIT_GUEST_QUERY",
            "MAX_INFLIGHT_ANSWERS",
            "MAX_INFLIGHT_ANSWERS_PER_USER",
            "RATE_LIMIT_ON_ERROR",
        ],
    ),
    (
        "Observability",
        "Traces (spans in memory, optional OTLP export to Langfuse Cloud), Prometheus metrics "
        "and the pricing file (D-130 to D-133).",
        [
            "TRACING_ENABLED",
            "TRACE_EXPORT",
            "TRACE_HASH_SALT",
            "TRACE_QUEUE_MAX",
            "TRACE_EXPORT_TIMEOUT_SECONDS",
            "TRACE_CAPTURE_CONTEXT_TEXT",
            "OTEL_EXPORTER_OTLP_ENDPOINT",
            "OTEL_EXPORTER_OTLP_HEADERS",
            "OTEL_SERVICE_NAME",
            "METRICS_ENABLED",
            "METRICS_TOKEN",
            "PRICING_FILE",
        ],
    ),
    (
        "Online quality sampling",
        "Scoring a sample of live answers for faithfulness off the request path (D-136).",
        [
            "ONLINE_EVAL_SAMPLE_RATE",
            "ONLINE_EVAL_QUEUE_MAX",
            "ONLINE_EVAL_TIMEOUT_SECONDS",
            "ONLINE_EVAL_MIN_SAMPLES",
        ],
    ),
    (
        "Query and streaming",
        "Timeouts, streaming and conversation limits.",
        [
            "QUERY_TIMEOUT_SECONDS",
            "SSE_KEEPALIVE_SECONDS",
            "MAX_CONCURRENT_STREAMS_PER_USER",
            "REWRITE_HISTORY_TURNS",
            "MAX_MESSAGES_PER_CONVERSATION",
        ],
    ),
    (
        "Answer generation",
        "Model choice, citation policy and refusal gating.",
        [
            "LLM_BACKEND",
            "LOCAL_LLM_PROVIDER",
            "LOCAL_LLM_MODEL",
            "LLM_PROVIDER",
            "LLM_MODEL",
            "FAKE_LLM_MODE",
            "ON_UNCITED",
            "REFUSAL_MIN_SCORE",
            "REFUSAL_MIN_VECTOR_SIMILARITY",
            "ANSWER_PROMPT_VERSION",
            "PROMPTS_DIR",
            "SUMMARY_BUDGET_TOKENS",
            "MULTIPART_MAX_PARTS",
            "MULTIPART_CHUNKS_PER_PART",
            "SNIPPET_MAX_CHARS",
        ],
    ),
    (
        "Guardrails",
        "Input, context and output guards, and how answers are streamed (Phases 5.1 and 5.2).",
        [
            "GUARD_ENABLED",
            "GUARD_FAIL_MODE",
            "GUARD_LLM_PROVIDER",
            "GUARD_LLM_MODEL",
            "GUARD_LLM_API_KEY",
            "GUARD_LLM_TIMEOUT_SECONDS",
            "PII_ENTITIES_INPUT",
            "PII_SCORE_THRESHOLD",
            "PII_ALLOWLIST",
            "PII_SPACY_MODEL",
            "INJECTION_BLOCK_THRESHOLD",
            "INJECTION_REVIEW_THRESHOLD",
            "TOPIC_BLOCK_THRESHOLD",
            "INJECTION_CLASSIFIER",
            "INJECTION_GRAY_POLICY",
            "CONTEXT_INJECTION_DROP_THRESHOLD",
            "CONTEXT_INJECTION_FLAG_THRESHOLD",
            "OUTPUT_PII_ENTITIES",
            "OUTPUT_PII_ALWAYS_REDACT",
            "GROUNDING_CHECK",
            "GROUNDING_NLI_MODEL",
            "GROUNDING_NLI_THRESHOLD",
            "GROUNDING_MIN_SUPPORTED",
            "GROUNDING_TIMEOUT_SECONDS",
            "PROMPT_OVERLAP_MAX",
            "STREAM_MODE",
        ],
    ),
    (
        "Ollama",
        "Settings for the Ollama adapter (used when LLM_PROVIDER is ollama).",
        [
            "OLLAMA_BASE_URL",
            "OLLAMA_NUM_CTX",
            "OLLAMA_KEEP_ALIVE",
            "OLLAMA_TIMEOUT_SECONDS",
            "OLLAMA_MAX_TOKENS",
        ],
    ),
    (
        "OpenRouter",
        "Settings for the hosted OpenRouter adapter (used when a provider is openrouter, D-169).",
        [
            "OPENROUTER_API_KEY",
            "OPENROUTER_LLM_MODEL",
            "OPENROUTER_BASE_URL",
            "OPENROUTER_TIMEOUT_SECONDS",
            "OPENROUTER_MAX_TOKENS",
            "OPENROUTER_MIN_OUTPUT_TOKENS",
            "OPENROUTER_DAILY_CALL_CAP",
        ],
    ),
    (
        "Gemini embeddings",
        "Settings for the hosted Gemini embedder (used when EMBEDDING_PROVIDER is gemini, D-178).",
        [
            "GEMINI_API_KEY",
            "GEMINI_BASE_URL",
            "GEMINI_EMBED_BATCH_SIZE",
            "GEMINI_TIMEOUT_SECONDS",
            "GEMINI_MAX_RETRIES",
        ],
    ),
    (
        "Resilience",
        "Time limits, retries, circuit breaker, fallback model, backpressure, warm-up and "
        "shutdown (Phase 7.2; see RESILIENCE.md).",
        [
            "LLM_ANSWER_TIMEOUT_SECONDS",
            "LLM_REWRITE_TIMEOUT_SECONDS",
            "EMBED_TIMEOUT_SECONDS",
            "RERANK_TIMEOUT_SECONDS",
            "LLM_RETRY_ATTEMPTS",
            "LLM_BACKOFF_BASE_SECONDS",
            "LLM_BACKOFF_CAP_SECONDS",
            "LLM_BREAKER_FAILURE_THRESHOLD",
            "LLM_BREAKER_WINDOW_SECONDS",
            "LLM_BREAKER_COOLDOWN_SECONDS",
            "LLM_BREAKER_HALF_OPEN_PROBES",
            "LLM_FALLBACK_PROVIDER",
            "LLM_FALLBACK_MODEL",
            "LLM_MAX_CONCURRENCY",
            "LLM_QUEUE_MAX_DEPTH",
            "LLM_QUEUE_MAX_WAIT_SECONDS",
            "WARMUP_TIMEOUT_SECONDS",
            "SHUTDOWN_GRACE_SECONDS",
            "SERVE_WEB",
            "WEB_DIST_DIR",
            "FAULT_INJECTION",
        ],
    ),
    (
        "Caches",
        "Query-embedding and answer caches in Redis "
        "(Phase 7.3; see D-152, D-153 and scripts/loadtest.py).",
        [
            "EMBED_CACHE_ENABLED",
            "EMBED_CACHE_TTL_SECONDS",
            "EMBED_CACHE_MAX_KEYS",
            "ANSWER_CACHE_ENABLED",
            "ANSWER_CACHE_TTL_SECONDS",
            "ANSWER_CACHE_MAX_KEYS",
            "CACHE_HMAC_KEY",
        ],
    ),
    (
        "Abuse controls",
        "Limits on open sign-up and per-org and per-user use (Phase 7.3; see D-154).",
        [
            "GUEST_SIGNUPS_PER_HOUR",
            "GUEST_SESSION_TTL_SECONDS",
            "QUOTA_MAX_DOCUMENTS_PER_ORG",
            "QUOTA_MAX_UPLOAD_BYTES_PER_ORG",
            "QUOTA_MAX_CONVERSATIONS_PER_ORG",
            "QUOTA_MAX_MESSAGES_PER_ORG",
            "QUOTA_MAX_QUERIES_PER_USER_PER_DAY",
        ],
    ),
    (
        "Evaluation judge",
        "The model that scores answers in `kb eval`.",
        ["JUDGE_PROVIDER", "JUDGE_MODEL", "JUDGE_BASE_URL"],
    ),
    (
        "Embeddings",
        "The embedding model. EMBEDDING_DIM must match the model and the database column.",
        ["EMBEDDING_PROVIDER", "EMBEDDING_MODEL", "EMBEDDING_DIM", "EMBEDDING_QUERY_PREFIX"],
    ),
    (
        "Retrieval and reranking",
        "Candidate counts, fusion and the context budget.",
        [
            "RERANKER_PROVIDER",
            "RERANKER_MODEL",
            "RERANK_ENABLED",
            "RERANK_TOP_N",
            "CONTEXT_BUDGET_TOKENS",
            "RETRIEVAL_VECTOR_K",
            "RETRIEVAL_FTS_K",
            "RETRIEVAL_FUSED_K",
            "RETRIEVAL_RRF_K",
            "RETRIEVAL_HNSW_EF_SEARCH",
        ],
    ),
    (
        "Ingestion and OCR",
        "Scanned-page detection, OCR resolution and page caps.",
        [
            "OCR_LANG",
            "OCR_CHAR_THRESHOLD",
            "OCR_DPI",
            "OCR_MAX_PAGES",
            "OCR_MIN_IMAGE_COVERAGE",
            "PDF_MAX_PAGES",
        ],
    ),
]


def _default(name: str, value: object) -> str:
    if name in REQUIRED:
        return "_required_"
    if value is None:
        return "unset"
    if isinstance(value, bool):
        return "`true`" if value else "`false`"
    if isinstance(value, UUID):
        return f"`{value}`"
    if isinstance(value, str) and value == "":
        return "_(empty)_"
    return f"`{value}`"


def check_grouping() -> None:
    """Fail if a setting is missing from the groups, listed twice, or does not exist."""
    fields = set(Settings.model_fields)
    grouped = [name for _, _, names in GROUPS for name in names]
    missing = sorted(fields - set(grouped))
    unknown = sorted(set(grouped) - fields)
    duplicated = sorted({n for n in grouped if grouped.count(n) > 1})
    if missing or unknown or duplicated:
        raise SystemExit(
            f"docs grouping mismatch: missing={missing} unknown={unknown} duplicated={duplicated}"
        )


def render() -> str:
    """Return the full CONFIGURATION.md text."""
    check_grouping()
    fields = Settings.model_fields
    lines: list[str] = [
        "# Configuration reference",
        "",
        "> Generated by `scripts/export_config_docs.py` from `kb.config.Settings`."
        " Do not edit by hand.",
        "",
        "Every setting is read from environment variables or `.env` through `kb.config.Settings`"
        " (pydantic-settings). Nothing else reads the environment.",
        "",
        "- Copy `.env.example` to `.env` to start. Every variable in `Settings` is listed there.",
        "- Defaults below are the code defaults. `.env.example` sets the values used for local"
        " development.",
        "- Variables marked _required_ have no usable default; the app will not start"
        " without them.",
        "- Tests never read `DATABASE_URL`; they use `TEST_DATABASE_URL`.",
        "",
    ]
    for title, blurb, names in GROUPS:
        lines += [
            f"## {title}",
            "",
            blurb,
            "",
            "| Variable | Default | Description |",
            "|---|---|---|",
        ]
        for name in names:
            field = fields[name]
            desc = (field.description or "").replace("|", "\\|").replace("\n", " ").strip()
            lines.append(f"| `{name}` | {_default(name, field.default)} | {desc} |")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="fail if the file is out of date")
    args = parser.parse_args()

    text = render()
    current = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
    if args.check:
        if current != text:
            print(f"{OUT} is out of date. Run: uv run python scripts/export_config_docs.py")
            return 1
        print(f"{OUT} is up to date")
        return 0
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT} ({len(Settings.model_fields)} settings)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
