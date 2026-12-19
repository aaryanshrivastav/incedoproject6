"""Application configuration single source of truth."""

import logging
from functools import lru_cache
from typing import Literal
from uuid import UUID

from pydantic import Field, ValidationInfo, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

# Tokens reserved for the answer prompt's instructions (answer.v2.0.0 is about 700) plus the
# question and context labels, on top of CONTEXT_BUDGET_TOKENS (D-064).
PROMPT_OVERHEAD_TOKENS = 1000

# A planned prompt above this share of OLLAMA_NUM_CTX logs a warning at startup.
CONTEXT_FIT_WARN_RATIO = 0.85


class Settings(BaseSettings):
    """Configuration settings loaded from environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True,
    )

    # Required settings (fail fast if missing or empty)
    DATABASE_URL: str = Field(default="", description="PostgreSQL database URL")
    REDIS_URL: str = Field(default="", description="Redis connection URL")
    TEST_DATABASE_URL: str = Field(
        default="",
        description="Local disposable Postgres for tests and `kb redteam run` "
        "(empty = the kb-postgres container on localhost:5433; non-local hosts are refused)",
    )
    JWT_SECRET: str = Field(default="", description="Secret key for JWT validation")
    EMBEDDING_DIM: int = Field(default=0, description="Dimension of embedding vectors")

    # App settings (optional in this phase)
    APP_ENV: str = Field(default="local", description="Environment: local, test, production")
    LOG_LEVEL: str = Field(default="INFO", description="Logging level")
    DEFAULT_ORG_ID: UUID = Field(
        default=UUID("00000000-0000-0000-0000-000000000001"),
        description="Default organization UUID for single-org MVP",
    )

    # LLM provider settings
    # Which model profile is active (D-170). 'local' uses LOCAL_LLM_PROVIDER/LOCAL_LLM_MODEL (a
    # developer machine); 'openrouter' uses OPENROUTER_LLM_MODEL (the hosted demo). LLM_PROVIDER
    # and LLM_MODEL are filled from the profile unless they are set explicitly.
    LLM_BACKEND: Literal["local", "openrouter"] = Field(
        default="local", description="Model profile: local (Ollama) or openrouter (hosted)"
    )
    LOCAL_LLM_PROVIDER: str = Field(
        default="ollama", description="Provider for the local profile (LLM_BACKEND=local)"
    )
    LOCAL_LLM_MODEL: str = Field(
        default="llama3.2:3b", description="Model for the local profile (LLM_BACKEND=local)"
    )
    LLM_PROVIDER: str = Field(
        default="ollama",
        description="LLM provider name; defaults to the active profile's provider",
    )
    LLM_MODEL: str = Field(
        default="llama3.2:3b",
        description="LLM model identifier; defaults to the active profile's model",
    )
    FAKE_LLM_MODE: str = Field(
        default="", description="Optional mode for FakeLLM (e.g. 'cite_first' in E2E)"
    )

    # Evaluation judge settings (Phase 3.2)
    JUDGE_PROVIDER: str = Field(default="", description="Judge LLM provider name")
    JUDGE_MODEL: str = Field(default="", description="Judge LLM model identifier")
    JUDGE_BASE_URL: str = Field(
        default="",
        description="Optional judge Ollama base URL (falls back to OLLAMA_BASE_URL when empty)",
    )

    # Generation & Refusal settings (Phase 2.3)
    REFUSAL_MIN_SCORE: float | None = Field(
        default=None,
        description=(
            "Minimum relevance score for answering. Empty or unset turns refusal gating off; "
            "any number, including 0.0 and negatives (cross-encoder logits), gates"
        ),
    )
    REFUSAL_MIN_VECTOR_SIMILARITY: float | None = Field(
        default=None,
        description=(
            "Refuse without calling the model when the best vector (cosine) similarity among "
            "the retrieved candidates is below this value. Empty or unset turns it off. Unlike "
            "REFUSAL_MIN_SCORE (BM25 word overlap) it recognises paraphrased questions (D-083)"
        ),
    )
    SUMMARY_BUDGET_TOKENS: int = Field(
        default=1500,
        ge=200,
        description=(
            "Token budget of document passages sent to the model when a question asks to "
            "summarize one document. A longer document is sampled by section and the answer "
            "says how much it covers (D-086). Prompt processing runs at about 40 tokens/s on "
            "CPU, so a larger value makes summaries slower"
        ),
    )
    MULTIPART_MAX_PARTS: int = Field(
        default=4,
        ge=2,
        le=8,
        description=(
            "Most separate questions answered from one multi-part prompt; more are reported "
            "as not handled (D-087)"
        ),
    )
    MULTIPART_CHUNKS_PER_PART: int = Field(
        default=2,
        ge=1,
        le=5,
        description="Chunks retrieved for each part of a multi-part prompt (D-087)",
    )
    ANSWER_PROMPT_VERSION: str = Field(
        default="",
        pattern=r"^(\d+\.\d+\.\d+)?$",
        description=(
            "Local/test only: use this answer prompt version instead of the active one in "
            "prompts/registry.json. Empty means the active version; startup fails outside "
            "local/test if it is set (D-134)"
        ),
    )
    ON_UNCITED: str = Field(
        default="retry",
        description="Behavior when answer is uncited: 'retry' or 'refuse'",
    )
    SNIPPET_MAX_CHARS: int = Field(
        default=240,
        description="Maximum characters for resolved citation snippet",
    )

    # Embedding settings (optional in this phase)
    EMBEDDING_PROVIDER: str = Field(default="", description="Embedding provider name")
    EMBEDDING_MODEL: str = Field(default="", description="Embedding model identifier")
    EMBEDDING_QUERY_PREFIX: str = Field(
        default="Represent this sentence for searching relevant passages: ",
        description=(
            "Instruction prepended to search queries (never to passages) before embedding. "
            "The default is BGE's recommended query instruction; set it empty for a model "
            "without a query convention."
        ),
    )

    # Reranker settings (optional in this phase)
    RERANKER_PROVIDER: str = Field(default="", description="Reranker provider name")
    RERANKER_MODEL: str = Field(default="", description="Reranker model identifier")
    RERANK_ENABLED: bool = Field(default=True, description="Enable reranker stage")
    RERANK_TOP_N: int = Field(default=5, description="Chunks kept after reranking")

    # Context assembly settings
    CONTEXT_BUDGET_TOKENS: int = Field(
        default=1500, description="Token budget for context assembly"
    )

    # Ingestion / OCR settings
    OCR_LANG: str = Field(
        default="eng", description="Language code for OCR fallback (default: eng)"
    )
    OCR_CHAR_THRESHOLD: int = Field(
        default=25,
        description="Minimum character count per page before triggering OCR fallback",
    )
    OCR_DPI: int = Field(
        default=300,
        ge=72,
        le=600,
        description=(
            "Resolution in DPI used to render a page for OCR (higher is slower; small"
            " scanned pages need 300, D-117)"
        ),
    )
    OCR_MAX_PAGES: int = Field(
        default=40,
        ge=0,
        description=(
            "Most pages OCR'd in one document; a document needing more is indexed up to "
            "that point and flagged partial"
        ),
    )
    OCR_MIN_IMAGE_COVERAGE: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description=(
            "A page is OCR'd only if its text layer is thin AND embedded images cover at "
            "least this fraction of the page, so blank pages and small logos are skipped"
        ),
    )
    PDF_MAX_PAGES: int = Field(
        default=300,
        ge=1,
        description=(
            "Most pages read from one PDF; the rest are skipped and the document is flagged partial"
        ),
    )

    # Auth & API security settings (Phase 4.1)
    JWT_ISSUER: str = Field(default="kb-api", description="Expected JWT issuer (iss)")
    JWT_AUDIENCE: str = Field(default="kb-client", description="Expected JWT audience (aud)")
    JWT_LEEWAY_SECONDS: int = Field(default=30, ge=0, description="JWT exp/iat clock skew leeway")
    GOOGLE_CLIENT_ID: str = Field(
        default="", description="Google OAuth 2.0 Web Client ID for GIS ID token verification"
    )
    AUTH_SESSION_TTL_SECONDS: int = Field(
        default=3600, ge=60, le=86400, description="Issued session JWT lifetime in seconds"
    )
    GUEST_AUTH_ENABLED: bool = Field(
        default=True, description="Allow anonymous per-session guest workspaces"
    )
    GUEST_CAN_UPLOAD: bool = Field(
        default=False,
        description=(
            "Demo only (D-176): guests get the editor role, so they can upload into their own "
            "private workspace, also outside local/test. Upload quotas still apply"
        ),
    )
    GUEST_SAMPLE_DIR: str = Field(
        default="",
        description=(
            "Demo only (D-176): folder of documents added to every new guest workspace in the "
            "background after sign-in. Empty = none"
        ),
    )
    SHARED_ORG_ID: str = Field(
        default="",
        description=(
            "Organization UUID that Google sign-in joins instead of a private personal org. "
            "Empty keeps one private org per user. Set it to DEFAULT_ORG_ID to expose "
            "CLI-ingested content to signed-in users"
        ),
    )
    ADMIN_EMAILS: str = Field(
        default="",
        description=(
            "Comma-separated verified Google emails that get the admin role in the shared org"
        ),
    )
    GUEST_RETENTION_HOURS: int = Field(
        default=24,
        ge=1,
        description="Guest workspaces older than this are removed by `kb auth purge-guests`",
    )
    CORS_ALLOW_ORIGINS: str = Field(
        default="http://localhost:5173",
        description="Comma-separated allowed CORS origins",
    )
    MAX_REQUEST_BYTES: int = Field(
        default=1_000_000, ge=1, description="Maximum request body bytes for standard routes"
    )
    MAX_UPLOAD_BYTES: int = Field(
        default=26_214_400, ge=1, description="Maximum upload payload bytes (25 MiB)"
    )
    INGEST_TIMEOUT_SECONDS: int = Field(
        default=120, ge=1, description="Timeout in seconds for synchronous upload ingestion"
    )
    ALLOWED_UPLOAD_EXTENSIONS: str = Field(
        default="pdf,docx,html,htm,csv,xlsx",
        description="Comma-separated allowed upload file extensions",
    )
    TRUSTED_PROXY_COUNT: int = Field(
        default=0, ge=0, description="Number of trusted reverse proxies for X-Forwarded-For"
    )
    RATE_LIMIT_WINDOW_SECONDS: int = Field(
        default=60, ge=1, description="Fixed-window rate limit duration in seconds"
    )
    RATE_LIMIT_DEFAULT: int = Field(default=120, ge=1, description="Default per-user limit")
    PROMPTS_DIR: str = Field(
        default="",
        description="Local/test only: prompts folder to use instead of prompts/ (D-134)",
    )
    # Online quality sampling (Phase 6.2; D-136)
    ONLINE_EVAL_SAMPLE_RATE: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
        description="Fraction of answered requests scored for faithfulness off the request "
        "path; 0 disables",
    )
    ONLINE_EVAL_QUEUE_MAX: int = Field(
        default=100, ge=1, description="Sampled requests waiting for the judge before new ones drop"
    )
    ONLINE_EVAL_TIMEOUT_SECONDS: float = Field(
        default=30.0, gt=0.0, le=600.0, description="Time limit for one online judge call"
    )
    ONLINE_EVAL_MIN_SAMPLES: int = Field(
        default=20,
        ge=1,
        description="Samples per hour the faithfulness alert needs before it fires",
    )
    # Observability (Phase 6.1; D-130 to D-133)
    TRACING_ENABLED: bool = Field(
        default=True, description="Record one trace per request (spans are kept in memory only)"
    )
    TRACE_EXPORT: str = Field(
        default="none",
        pattern=r"^(none|otlp)$",
        description="Where finished traces go: 'none' or 'otlp' (HTTP/protobuf; Langfuse Cloud)",
    )
    TRACE_HASH_SALT: str = Field(
        default="",
        description="Secret salt for the HMAC that turns a user ID into the trace user hash "
        "(required outside local/test)",
    )
    TRACE_QUEUE_MAX: int = Field(
        default=1000, ge=1, description="Spans held for export before the oldest are dropped"
    )
    TRACE_EXPORT_TIMEOUT_SECONDS: float = Field(
        default=5.0, gt=0.0, le=60.0, description="Timeout for one OTLP export request"
    )
    TRACE_CAPTURE_CONTEXT_TEXT: bool = Field(
        default=False,
        description="Debug only: put retrieved chunk text on spans. Refused outside local/test",
    )
    OTEL_EXPORTER_OTLP_ENDPOINT: str = Field(
        default="",
        description="Base OTLP/HTTP endpoint, e.g. https://cloud.langfuse.com/api/public/otel",
    )
    OTEL_EXPORTER_OTLP_HEADERS: str = Field(
        default="",
        description="Comma-separated key=value headers for the exporter (Authorization, "
        "x-langfuse-ingestion-version)",
    )
    OTEL_SERVICE_NAME: str = Field(default="knowledgehubris", description="OTel service.name")
    METRICS_ENABLED: bool = Field(default=True, description="Collect Prometheus metrics")
    METRICS_TOKEN: str = Field(
        default="",
        description="Bearer token for GET /metrics; empty means the endpoint answers 404",
    )
    PRICING_FILE: str = Field(
        default="config/pricing.json",
        description="Per-model token prices, relative to the repo root",
    )

    RATE_LIMIT_QUERY: int = Field(default=20, ge=1, description="Query per-user limit")
    RATE_LIMIT_UPLOAD: int = Field(default=10, ge=1, description="Upload per-user limit")
    RATE_LIMIT_IP: int = Field(default=240, ge=1, description="Pre-auth per-IP limit")
    RATE_LIMIT_GUEST_SIGNIN: int = Field(
        default=10,
        ge=1,
        description="Guest sign-ins allowed per IP per window (each one creates an org and hub)",
    )
    RATE_LIMIT_GUEST_QUERY: int = Field(
        default=10,
        ge=1,
        description=(
            "Queries allowed per IP per window across all guest sessions from that IP "
            "(a new guest session cannot reset it)"
        ),
    )
    MAX_INFLIGHT_ANSWERS: int = Field(
        default=2,
        ge=1,
        description=(
            "Answers being generated at the same time across all users. Over this the API "
            "replies 503 (busy) with Retry-After instead of queueing a slow model call"
        ),
    )
    MAX_INFLIGHT_ANSWERS_PER_USER: int = Field(
        default=1,
        ge=1,
        description=(
            "Answers one user (JSON or SSE) may have in progress at once. Over this the API "
            "replies 429 with Retry-After, so one account cannot hold every global answer slot"
        ),
    )
    RATE_LIMIT_ON_ERROR: str = Field(
        default="deny",
        description="Rate limiter behavior when Redis is unavailable: 'deny' or 'allow'",
    )

    # Query, streaming & conversation settings (Phase 4.3)
    REWRITE_HISTORY_TURNS: int = Field(
        default=4, ge=0, description="Number of prior conversation turns used for query rewriting"
    )
    MAX_MESSAGES_PER_CONVERSATION: int = Field(
        default=200, ge=2, description="Maximum messages allowed in a single conversation"
    )
    QUERY_TIMEOUT_SECONDS: int = Field(
        default=300,
        ge=1,
        description=(
            "End-to-end budget in seconds for a query (rewrite, retrieval and generation), "
            "JSON or SSE. Must not exceed OLLAMA_TIMEOUT_SECONDS"
        ),
    )
    SSE_KEEPALIVE_SECONDS: int = Field(
        default=15, ge=1, description="Interval in seconds between SSE keep-alive comments"
    )
    MAX_CONCURRENT_STREAMS_PER_USER: int = Field(
        default=3, ge=1, description="Maximum concurrent SSE query streams per user"
    )

    # Retrieval settings
    RETRIEVAL_VECTOR_K: int = Field(default=50, description="Default vector candidate count")
    RETRIEVAL_FTS_K: int = Field(default=50, description="Default full-text candidate count")
    RETRIEVAL_FUSED_K: int = Field(default=30, description="Default fused top-k count")
    RETRIEVAL_RRF_K: int = Field(default=60, description="Default RRF constant")
    RETRIEVAL_HNSW_EF_SEARCH: int | None = Field(
        default=None, description="HNSW ef_search parameter"
    )

    # Ollama settings
    OLLAMA_BASE_URL: str = Field(
        default="http://localhost:11434", description="Ollama API base URL"
    )
    OLLAMA_NUM_CTX: int = Field(
        default=8192,
        ge=512,
        description="Context window (tokens) sent with every Ollama request",
    )
    OLLAMA_KEEP_ALIVE: str = Field(
        default="5m",
        description="How long Ollama keeps the model loaded after a request",
    )
    OLLAMA_TIMEOUT_SECONDS: int = Field(
        default=300,
        ge=1,
        description=(
            "Socket timeout (seconds) for Ollama HTTP calls. A non-streamed call receives no "
            "bytes until the answer is finished, so this must be at least QUERY_TIMEOUT_SECONDS"
        ),
    )
    OLLAMA_MAX_TOKENS: int = Field(
        default=1024,
        ge=16,
        description=(
            "Default cap on generated tokens (num_predict) for calls that set no limit, so a "
            "model that rambles in JSON mode stops instead of filling the context"
        ),
    )

    # OpenRouter settings (D-169): the hosted demo profile. Used when LLM_PROVIDER, the fallback,
    # JUDGE_PROVIDER or GUARD_LLM_PROVIDER is 'openrouter'. The key is a secret: set it in the
    # environment or .env only; it is never logged, traced or put in an error message.
    OPENROUTER_API_KEY: str = Field(
        default="",
        description="OpenRouter API key (secret). Required when any LLM provider is 'openrouter'",
    )
    OPENROUTER_LLM_MODEL: str = Field(
        default="",
        description=(
            "Model id for the openrouter profile (LLM_BACKEND=openrouter), e.g. vendor/name:free. "
            "Required when that profile is active"
        ),
    )
    OPENROUTER_BASE_URL: str = Field(
        default="https://openrouter.ai/api/v1", description="OpenRouter API base URL"
    )
    OPENROUTER_TIMEOUT_SECONDS: int = Field(
        default=120,
        ge=1,
        description=(
            "Socket timeout (seconds) for OpenRouter HTTP calls; bounds one read, not the whole "
            "request (QUERY_TIMEOUT_SECONDS bounds that)"
        ),
    )
    OPENROUTER_MAX_TOKENS: int = Field(
        default=1024,
        ge=16,
        description="Default cap on generated tokens for OpenRouter calls that set no limit",
    )
    OPENROUTER_MIN_OUTPUT_TOKENS: int = Field(
        default=0,
        ge=0,
        description=(
            "Floor on the output-token cap of every OpenRouter request; 0 = none. Reasoning "
            "models spend hidden reasoning from the same allowance, so short guard and grounding "
            "calls can come back empty without it (D-178)"
        ),
    )
    OPENROUTER_DAILY_CALL_CAP: int = Field(
        default=50,
        ge=0,
        description=(
            "Most OpenRouter requests per UTC day across all processes (D-175), counted in Redis "
            "before sending; past it, questions get 503 until 00:00 UTC. 0 = no cap"
        ),
    )

    # Gemini embeddings (D-178): the hosted embedder for the Railway free profile
    # (EMBEDDING_PROVIDER=gemini). The key is a secret: set it in the environment only; it is
    # never logged or put in an error message.
    GEMINI_API_KEY: str = Field(
        default="",
        description="Gemini API key (secret). Required when EMBEDDING_PROVIDER is 'gemini'",
    )
    GEMINI_BASE_URL: str = Field(
        default="https://generativelanguage.googleapis.com/v1beta",
        description="Gemini API base URL",
    )
    GEMINI_EMBED_BATCH_SIZE: int = Field(
        default=50, ge=1, le=100, description="Most texts per Gemini batchEmbedContents request"
    )
    GEMINI_TIMEOUT_SECONDS: float = Field(
        default=30.0, gt=0, description="Socket timeout (seconds) for one Gemini HTTP request"
    )
    GEMINI_MAX_RETRIES: int = Field(
        default=4,
        ge=0,
        le=10,
        description=(
            "Retries per Gemini request while ingesting (429, 5xx, timeouts); query embeddings "
            "use the resilience retries instead"
        ),
    )

    # Resilience (Phase 7.2; D-148 to D-151). Guard, grounding and judge calls keep their own
    # time limits (GUARD_LLM_TIMEOUT_SECONDS, GROUNDING_TIMEOUT_SECONDS,
    # ONLINE_EVAL_TIMEOUT_SECONDS); the four below cover the rest. Each limit is per attempt.
    LLM_ANSWER_TIMEOUT_SECONDS: float = Field(
        default=110.0, gt=0, description="Time limit for one answer-generation attempt"
    )
    LLM_REWRITE_TIMEOUT_SECONDS: float = Field(
        default=60.0, gt=0, description="Time limit for one query-rewrite attempt"
    )
    EMBED_TIMEOUT_SECONDS: float = Field(
        default=30.0, gt=0, description="Time limit for one query-embedding call"
    )
    RERANK_TIMEOUT_SECONDS: float = Field(
        default=30.0,
        gt=0,
        description="Time limit for one rerank call; on failure the fused order is used",
    )
    LLM_RETRY_ATTEMPTS: int = Field(
        default=2,
        ge=1,
        le=5,
        description="Total attempts per model call, the first included (1 = no retry)",
    )
    LLM_BACKOFF_BASE_SECONDS: float = Field(
        default=0.5, gt=0, description="Retry backoff base: the wait is random in [0, base * 2^n]"
    )
    LLM_BACKOFF_CAP_SECONDS: float = Field(
        default=5.0, gt=0, description="Upper bound of one retry wait (full jitter)"
    )
    LLM_BREAKER_FAILURE_THRESHOLD: int = Field(
        default=5,
        ge=1,
        description="Failures inside the window that open a provider/purpose circuit breaker",
    )
    LLM_BREAKER_WINDOW_SECONDS: float = Field(
        default=60.0, gt=0, description="Window in which breaker failures are counted"
    )
    LLM_BREAKER_COOLDOWN_SECONDS: float = Field(
        default=30.0, gt=0, description="How long an open breaker fails fast before probing"
    )
    LLM_BREAKER_HALF_OPEN_PROBES: int = Field(
        default=1, ge=1, description="Concurrent probe calls a half-open breaker lets through"
    )
    LLM_FALLBACK_PROVIDER: str = Field(
        default="",
        description="Optional second provider for answer and rewrite calls when retries are "
        "exhausted or the breaker is open ('ollama', 'openrouter' or 'fake'). Empty = no "
        "fallback. Never used for guard or judge calls",
    )
    LLM_FALLBACK_MODEL: str = Field(
        default="qwen2.5:3b",
        description="Model for the fallback provider; must differ from LLM_MODEL",
    )
    LLM_MAX_CONCURRENCY: int = Field(
        default=2,
        ge=1,
        description="Model calls running at once in this process; live answer and rewrite calls "
        "go first, then guard, then judge",
    )
    LLM_QUEUE_MAX_DEPTH: int = Field(
        default=8, ge=0, description="Model calls allowed to wait for a slot before 503"
    )
    LLM_QUEUE_MAX_WAIT_SECONDS: float = Field(
        default=30.0, gt=0, description="Longest wait for a model slot before 503"
    )
    WARMUP_TIMEOUT_SECONDS: float = Field(
        default=300.0,
        gt=0,
        description="Time limit for loading the guard, grounding, embedding and rerank models "
        "at startup; past it the service stays not ready",
    )
    SHUTDOWN_GRACE_SECONDS: float = Field(
        default=30.0,
        gt=0,
        description="On SIGTERM, how long in-flight requests and streams may finish before "
        "they are cancelled",
    )

    SERVE_WEB: bool = Field(
        default=False,
        description="Serve the built web app (WEB_DIST_DIR) from this process at / with a "
        "Content-Security-Policy; false in development (Vite serves it), true in the image",
    )
    WEB_DIST_DIR: str = Field(
        default="web/dist",
        description="Directory holding the built web app (index.html and assets/); used when "
        "SERVE_WEB is true",
    )

    FAULT_INJECTION: str = Field(
        default="",
        description="Test only: JSON plan that makes the app's models fail on a schedule, for "
        'example {"llm": {"script": ["timeout", "ok"]}}. Refused unless APP_ENV is "test"',
    )

    # Caches (Phase 7.3; D-152, D-153). Redis holds only vectors (embedding cache) and signed,
    # already-guarded answers (answer cache). Correctness never depends on Redis: a failure is a
    # bypass, and the answer cache key carries the corpus epoch read from the database.
    EMBED_CACHE_ENABLED: bool = Field(
        default=True, description="Cache query embeddings in Redis (vectors only, never text)"
    )
    EMBED_CACHE_TTL_SECONDS: int = Field(
        default=86_400, ge=1, description="Lifetime of a cached query embedding"
    )
    EMBED_CACHE_MAX_KEYS: int = Field(
        default=50_000, ge=1, description="Most cached query embeddings kept; the oldest go first"
    )
    ANSWER_CACHE_ENABLED: bool = Field(
        default=False,
        description="Cache final guarded answers in Redis (opt-in). Never serves another "
        "org, hub or tag set, nor an answer from before a corpus change",
    )
    ANSWER_CACHE_TTL_SECONDS: int = Field(
        default=3_600, ge=1, description="Lifetime of a cached answer"
    )
    ANSWER_CACHE_MAX_KEYS: int = Field(
        default=20_000, ge=1, description="Most cached answers kept; the oldest go first"
    )
    CACHE_HMAC_KEY: str = Field(
        default="",
        description="Key that signs cached answers (HMAC-SHA256). Required when "
        "ANSWER_CACHE_ENABLED is true outside local/test; there an empty value derives a key "
        "from JWT_SECRET",
    )

    # Abuse controls for open sign-up (Phase 7.3; D-154). Admin tokens issued by the CLI are
    # exempt from the per-org and per-user quotas. 0 turns a limit off.
    GUEST_SIGNUPS_PER_HOUR: int = Field(
        default=60, ge=0, description="Guest sign-ins allowed per hour for the whole service"
    )
    GUEST_SESSION_TTL_SECONDS: int = Field(
        default=1_800, ge=60, le=86_400, description="Guest token lifetime in seconds"
    )
    QUOTA_MAX_DOCUMENTS_PER_ORG: int = Field(
        default=25, ge=0, description="Active documents one org may hold"
    )
    QUOTA_MAX_UPLOAD_BYTES_PER_ORG: int = Field(
        default=52_428_800, ge=0, description="Total uploaded bytes one org may hold (50 MiB)"
    )
    QUOTA_MAX_CONVERSATIONS_PER_ORG: int = Field(
        default=100, ge=0, description="Conversations one org may hold"
    )
    QUOTA_MAX_MESSAGES_PER_ORG: int = Field(
        default=1_000, ge=0, description="Messages one org may hold"
    )
    QUOTA_MAX_QUERIES_PER_USER_PER_DAY: int = Field(
        default=100, ge=0, description="Queries one user may ask per UTC day"
    )

    # Guardrails (Phase 5.1): input guard, PII redaction, injection screening
    GUARD_ENABLED: bool = Field(
        default=True,
        description="Run the input guard on every user text. Must be true outside local/test",
    )
    GUARD_FAIL_MODE: str = Field(
        default="closed",
        description="What a guard error or timeout does: 'closed' blocks the request. "
        "Must be 'closed' outside local/test",
    )
    GUARD_LLM_PROVIDER: str = Field(
        default="",
        description="Provider for the gray-zone injection classifier. Empty falls back to "
        "JUDGE_PROVIDER, then LLM_PROVIDER (with a warning)",
    )
    GUARD_LLM_MODEL: str = Field(default="", description="Model for the injection classifier")
    GUARD_LLM_API_KEY: str = Field(
        default="", description="Optional API key for a hosted guard model (unused by Ollama)"
    )
    GUARD_LLM_TIMEOUT_SECONDS: float = Field(
        default=8.0, gt=0, description="Time limit for one classifier call"
    )
    PII_ENTITIES_INPUT: str = Field(
        default=(
            "EMAIL_ADDRESS,PHONE_NUMBER,CREDIT_CARD,IBAN_CODE,IP_ADDRESS,US_SSN,IN_AADHAAR,IN_PAN,"
            "UK_NINO,US_PASSPORT,IN_PASSPORT"
        ),
        description="Comma list of Presidio entity types redacted from user text",
    )
    PII_SCORE_THRESHOLD: float = Field(
        default=0.4, ge=0.0, le=1.0, description="Minimum Presidio confidence to redact"
    )
    PII_ALLOWLIST: str = Field(
        default="",
        description="Comma list of exact values never redacted (for example a support address)",
    )
    PII_SPACY_MODEL: str = Field(
        default="en_core_web_sm", description="spaCy model used by Presidio (make setup-nlp)"
    )
    INJECTION_BLOCK_THRESHOLD: int = Field(
        default=80,
        ge=1,
        le=100,
        description="Injection score at or above which a request is blocked",
    )
    INJECTION_REVIEW_THRESHOLD: int = Field(
        default=40,
        ge=0,
        le=100,
        description="Injection score from which a request is gray-zone (classifier or policy); "
        "must not exceed INJECTION_BLOCK_THRESHOLD",
    )
    TOPIC_BLOCK_THRESHOLD: int = Field(
        default=70, ge=1, le=100, description="Task-hijack (topic) score that blocks a request"
    )
    INJECTION_CLASSIFIER: str = Field(
        default="none", description="Gray-zone classifier: 'none' or 'llm'"
    )
    INJECTION_GRAY_POLICY: str = Field(
        default="block",
        description="Gray-zone outcome when no classifier runs: 'block' or 'allow' (flagged); "
        "'allow' without a classifier is refused outside local/test (D-105)",
    )

    @field_validator(
        "GUARD_FAIL_MODE",
        "INJECTION_CLASSIFIER",
        "INJECTION_GRAY_POLICY",
        "GROUNDING_CHECK",
        "STREAM_MODE",
    )
    @classmethod
    def validate_guard_choice(cls, v: str, info: ValidationInfo) -> str:
        """Normalise and check the guard settings that take one of a few words."""
        allowed = {
            "GUARD_FAIL_MODE": {"closed", "open"},
            "INJECTION_CLASSIFIER": {"none", "llm"},
            "INJECTION_GRAY_POLICY": {"allow", "block"},
            "GROUNDING_CHECK": {"nli", "llm", "off"},
            "STREAM_MODE": {"validated", "provisional"},
        }[info.field_name or ""]
        val = v.strip().lower()
        if val not in allowed:
            raise ValueError(f"{info.field_name} must be one of {sorted(allowed)}")
        return val

    # Guardrails (Phase 5.2): context guard, output guard, validated streaming
    CONTEXT_INJECTION_DROP_THRESHOLD: int = Field(
        default=80,
        ge=1,
        le=100,
        description="Injection score at or above which a retrieved chunk is dropped",
    )
    CONTEXT_INJECTION_FLAG_THRESHOLD: int = Field(
        default=40,
        ge=0,
        le=100,
        description="Injection score from which a retrieved chunk is kept but marked suspicious; "
        "must not exceed CONTEXT_INJECTION_DROP_THRESHOLD",
    )
    OUTPUT_PII_ENTITIES: str = Field(
        default=(
            "EMAIL_ADDRESS,PHONE_NUMBER,CREDIT_CARD,IBAN_CODE,IP_ADDRESS,US_SSN,CRYPTO,US_PASSPORT,"
            "IN_PASSPORT,IN_AADHAAR,IN_PAN,UK_NINO"
        ),
        description="Comma list of Presidio entity types checked in answers",
    )
    OUTPUT_PII_ALWAYS_REDACT: str = Field(
        default="CREDIT_CARD,US_SSN,IBAN_CODE,CRYPTO,US_PASSPORT,IN_PASSPORT,IN_AADHAAR,IN_PAN,UK_NINO",
        description="Entity types always redacted in an answer, even when the context has them",
    )
    GROUNDING_CHECK: str = Field(
        default="nli",
        description="Answer grounding check: 'nli' (local NLI cross-encoder, D-113), 'llm' "
        "(guard model labels each sentence) or 'off'. 'off' is refused outside local/test",
    )
    GROUNDING_NLI_MODEL: str = Field(
        default="cross-encoder/nli-deberta-v3-base",
        description="NLI cross-encoder for GROUNDING_CHECK=nli (loaded on first use); 'fake' "
        "uses a word-overlap double for tests",
    )
    GROUNDING_NLI_THRESHOLD: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Entailment probability a clause needs from some context passage to "
        "count as supported (GROUNDING_CHECK=nli)",
    )
    GROUNDING_MIN_SUPPORTED: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="Share of claims that must be supported to keep an answer (unsupported "
        "sentences are then removed); below it the answer is refused as ungrounded",
    )
    GROUNDING_TIMEOUT_SECONDS: float = Field(
        default=90.0,
        gt=0,
        description="Time limit for the grounding call (it reads the whole context, so it is "
        "slower than the input classifier)",
    )
    PROMPT_OVERLAP_MAX: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Share of an answer's 8-word runs that may match the prompt instructions "
        "before it is blocked as a prompt leak",
    )
    STREAM_MODE: str = Field(
        default="validated",
        description="'validated' streams only the checked final answer; 'provisional' streams "
        "the model's text as it is written and replaces it at the end",
    )

    @field_validator("DATABASE_URL", "REDIS_URL", "JWT_SECRET")
    @classmethod
    def validate_required_string(cls, v: str, info: ValidationInfo) -> str:
        """Ensure required string settings are set and not empty."""
        val = v.strip()
        if not val:
            field_name = info.field_name or "Required field"
            raise ValueError(f"{field_name} is required and cannot be empty")
        return val

    @field_validator(
        "REFUSAL_MIN_SCORE",
        "REFUSAL_MIN_VECTOR_SIMILARITY",
        "RETRIEVAL_HNSW_EF_SEARCH",
        mode="before",
    )
    @classmethod
    def blank_optional_number_means_unset(cls, v: object) -> object:
        """Treat an empty optional number (as shipped in .env.example) as unset: a refusal gate
        is off, and the HNSW search width keeps the pgvector default."""
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @field_validator("EMBEDDING_DIM")
    @classmethod
    def validate_embedding_dim(cls, v: int) -> int:
        """Ensure embedding dimension is set and strictly positive."""
        if v <= 0:
            raise ValueError("EMBEDDING_DIM is required and must be greater than 0")
        return v

    @field_validator("SHARED_ORG_ID")
    @classmethod
    def validate_shared_org_id(cls, v: str) -> str:
        """Allow empty (disabled) or a valid UUID."""
        norm = v.strip()
        if norm:
            UUID(norm)
        return norm

    @property
    def shared_org_uuid(self) -> UUID | None:
        """The shared organization UUID, or None when Google users get private orgs."""
        return UUID(self.SHARED_ORG_ID) if self.SHARED_ORG_ID else None

    @property
    def admin_email_set(self) -> frozenset[str]:
        """Lower-cased admin allowlist from ADMIN_EMAILS."""
        return frozenset(e.strip().lower() for e in self.ADMIN_EMAILS.split(",") if e.strip())

    @field_validator("RATE_LIMIT_ON_ERROR")
    @classmethod
    def validate_rate_limit_on_error(cls, v: str) -> str:
        """Ensure RATE_LIMIT_ON_ERROR is either 'deny' or 'allow'."""
        norm = v.strip().lower()
        if norm not in ("deny", "allow"):
            raise ValueError("RATE_LIMIT_ON_ERROR must be 'deny' or 'allow'")
        return norm

    @model_validator(mode="after")
    def resolve_llm_profile(self) -> "Settings":
        """Fill LLM_PROVIDER and LLM_MODEL from the active profile (D-170).

        A value set explicitly (environment, .env or init argument) always wins, so existing
        overrides such as LLM_PROVIDER=fake in tests and the load test keep working. The
        openrouter profile needs a model id; the key is checked where the adapter is built.
        """
        if self.LLM_BACKEND == "openrouter":
            if not self.OPENROUTER_LLM_MODEL.strip():
                raise ValueError(
                    "OPENROUTER_LLM_MODEL is required when LLM_BACKEND is 'openrouter'"
                )
            profile_provider, profile_model = "openrouter", self.OPENROUTER_LLM_MODEL
        else:
            profile_provider, profile_model = self.LOCAL_LLM_PROVIDER, self.LOCAL_LLM_MODEL
        # A blank value counts as unset (as .env.example ships them), so the profile applies.
        if "LLM_PROVIDER" not in self.model_fields_set or not self.LLM_PROVIDER.strip():
            self.LLM_PROVIDER = profile_provider
        if "LLM_MODEL" not in self.model_fields_set or not self.LLM_MODEL.strip():
            self.LLM_MODEL = profile_model
        return self

    @model_validator(mode="after")
    def validate_guest_retention(self) -> "Settings":
        """Refuse a guest retention shorter than the session token lifetime (audit H1).

        The purge could otherwise delete a guest workspace while its token is still valid.
        """
        if self.GUEST_RETENTION_HOURS * 3600 < self.AUTH_SESSION_TTL_SECONDS:
            raise ValueError(
                f"GUEST_RETENTION_HOURS ({self.GUEST_RETENTION_HOURS}h) must be at least "
                f"AUTH_SESSION_TTL_SECONDS ({self.AUTH_SESSION_TTL_SECONDS}s), otherwise a "
                "guest workspace could be purged while its session is still valid"
            )
        return self

    @model_validator(mode="after")
    def validate_model_budget(self) -> "Settings":
        """Refuse model timeouts and context sizes that cannot work together (D-064).

        The query budget must be the clock that fires first, so a slow answer returns a clean
        504; a shorter socket timeout would fail the call mid-budget instead. The context
        budget, a fixed allowance for the prompt and question, and the output cap must fit in
        the model's context window, otherwise Ollama silently truncates the prompt. The context
        is counted as characters divided by 4, which undercounts numbers and tables, so a fit
        above ``CONTEXT_FIT_WARN_RATIO`` is logged as a warning.
        """
        if self.OLLAMA_TIMEOUT_SECONDS < self.QUERY_TIMEOUT_SECONDS:
            raise ValueError(
                f"OLLAMA_TIMEOUT_SECONDS ({self.OLLAMA_TIMEOUT_SECONDS}) must be at least "
                f"QUERY_TIMEOUT_SECONDS ({self.QUERY_TIMEOUT_SECONDS}), so the query budget "
                "ends first and a slow answer returns 504"
            )
        needed = self.CONTEXT_BUDGET_TOKENS + PROMPT_OVERHEAD_TOKENS + self.OLLAMA_MAX_TOKENS
        if needed > self.OLLAMA_NUM_CTX:
            raise ValueError(
                f"OLLAMA_NUM_CTX ({self.OLLAMA_NUM_CTX}) is too small: CONTEXT_BUDGET_TOKENS "
                f"({self.CONTEXT_BUDGET_TOKENS}) + prompt allowance ({PROMPT_OVERHEAD_TOKENS}) "
                f"+ OLLAMA_MAX_TOKENS ({self.OLLAMA_MAX_TOKENS}) = {needed}. Raise "
                "OLLAMA_NUM_CTX or lower the budget or the output cap"
            )
        if needed > CONTEXT_FIT_WARN_RATIO * self.OLLAMA_NUM_CTX:
            logger.warning(
                "Context fit is tight: %d of OLLAMA_NUM_CTX %d tokens planned; the context "
                "estimate undercounts numbers and tables, so prompts may be truncated",
                needed,
                self.OLLAMA_NUM_CTX,
            )
        return self

    @model_validator(mode="after")
    def validate_resilience(self) -> "Settings":
        """Check the fallback and the retry budget (D-148, D-149).

        A fallback that is the same model as the primary adds nothing and hides an outage, so
        it is refused. A retry budget that cannot fit in ``QUERY_TIMEOUT_SECONDS`` is only
        logged: the request deadline still bounds every attempt, but the last attempt would be
        cut short.
        """
        provider = self.LLM_FALLBACK_PROVIDER.strip().lower()
        if provider:
            if provider not in ("ollama", "openrouter", "fake"):
                raise ValueError(
                    "LLM_FALLBACK_PROVIDER must be empty, 'ollama', 'openrouter' or 'fake'"
                )
            model = self.LLM_FALLBACK_MODEL.strip()
            if not model:
                raise ValueError("LLM_FALLBACK_MODEL is required when LLM_FALLBACK_PROVIDER is set")
            if provider == self.LLM_PROVIDER.strip().lower() and model == self.LLM_MODEL.strip():
                raise ValueError(
                    "LLM_FALLBACK_PROVIDER and LLM_FALLBACK_MODEL must differ from LLM_PROVIDER "
                    "and LLM_MODEL: a fallback to the same model cannot help"
                )
        for name, seconds in (
            ("LLM_ANSWER_TIMEOUT_SECONDS", self.LLM_ANSWER_TIMEOUT_SECONDS),
            ("LLM_REWRITE_TIMEOUT_SECONDS", self.LLM_REWRITE_TIMEOUT_SECONDS),
        ):
            if seconds * self.LLM_RETRY_ATTEMPTS > self.QUERY_TIMEOUT_SECONDS:
                logger.warning(
                    "%s (%s s) x LLM_RETRY_ATTEMPTS (%d) exceeds QUERY_TIMEOUT_SECONDS (%d): a "
                    "retry may be cut short by the request deadline",
                    name,
                    seconds,
                    self.LLM_RETRY_ATTEMPTS,
                    self.QUERY_TIMEOUT_SECONDS,
                )
        if self.LLM_BACKOFF_CAP_SECONDS < self.LLM_BACKOFF_BASE_SECONDS:
            raise ValueError("LLM_BACKOFF_CAP_SECONDS must be at least LLM_BACKOFF_BASE_SECONDS")
        if self.FAULT_INJECTION.strip() and self.APP_ENV.strip().lower() != "test":
            raise ValueError("FAULT_INJECTION is only allowed when APP_ENV is 'test'")
        return self

    @model_validator(mode="after")
    def validate_gemini_embeddings(self) -> "Settings":
        """Refuse a query prefix with the Gemini embedder (D-178).

        Gemini marks queries with a task type; a BGE-style instruction would be embedded as part
        of every query and shift it away from the stored passages. The key is checked where the
        adapter is built, as for OpenRouter.
        """
        if self.EMBEDDING_PROVIDER.strip().lower() == "gemini" and self.EMBEDDING_QUERY_PREFIX:
            raise ValueError(
                "EMBEDDING_QUERY_PREFIX must be empty when EMBEDDING_PROVIDER is 'gemini': "
                "Gemini marks queries with a task type instead"
            )
        return self

    def without_caches(self) -> "Settings":
        """A copy with the embedding and answer caches off (D-153).

        ``kb eval run``, ``kb redteam run`` and ``kb prompts compare`` measure the real pipeline;
        a cached vector or answer would hide the change they exist to measure.
        """
        return self.model_copy(update={"EMBED_CACHE_ENABLED": False, "ANSWER_CACHE_ENABLED": False})

    @model_validator(mode="after")
    def validate_caches_and_quotas(self) -> "Settings":
        """Check the answer cache signing key and the guest token lifetime (D-153, D-154).

        Outside local/test an enabled answer cache needs ``CACHE_HMAC_KEY`` (at least 32
        characters), because a cached answer is trusted on read and an unsigned entry in a
        shared Redis would let anyone who can write there plant an answer. A guest token that
        outlives the regular session token would defeat the point of the shorter lifetime.
        """
        env = self.APP_ENV.strip().lower()
        if self.ANSWER_CACHE_ENABLED and env not in ("local", "test"):
            if len(self.CACHE_HMAC_KEY) < 32:
                raise ValueError(
                    "CACHE_HMAC_KEY (at least 32 characters) is required when "
                    "ANSWER_CACHE_ENABLED is true and APP_ENV is not 'local' or 'test'"
                )
        if self.GUEST_SESSION_TTL_SECONDS > self.AUTH_SESSION_TTL_SECONDS:
            raise ValueError("GUEST_SESSION_TTL_SECONDS must not exceed AUTH_SESSION_TTL_SECONDS")
        return self

    @model_validator(mode="after")
    def validate_guard_threshold_order(self) -> "Settings":
        """In every environment: review <= block and flag <= drop (audit F17).

        An inverted pair silently removes a tier (nothing is ever reviewed or flagged), so it
        is a configuration error, not a choice.
        """
        if self.INJECTION_REVIEW_THRESHOLD > self.INJECTION_BLOCK_THRESHOLD:
            raise ValueError("INJECTION_REVIEW_THRESHOLD must not exceed INJECTION_BLOCK_THRESHOLD")
        if self.CONTEXT_INJECTION_FLAG_THRESHOLD > self.CONTEXT_INJECTION_DROP_THRESHOLD:
            raise ValueError(
                "CONTEXT_INJECTION_FLAG_THRESHOLD must not exceed CONTEXT_INJECTION_DROP_THRESHOLD"
            )
        return self

    @model_validator(mode="after")
    def validate_production_security(self) -> "Settings":
        """Outside local/test: a strong JWT_SECRET, guard and grounding on, gray-zone input
        blocked or classified, validated streaming, no DEBUG logs, and explicit CORS origins."""
        env = self.APP_ENV.strip().lower()
        if env not in ("local", "test"):
            if self.JWT_SECRET == "change-me-locally" or len(self.JWT_SECRET) < 32:
                raise ValueError(
                    "JWT_SECRET must be at least 32 characters and must not be the default "
                    "when APP_ENV is not 'local' or 'test'"
                )
            if self.GROUNDING_CHECK == "off":
                raise ValueError(
                    "GROUNDING_CHECK must be 'nli' or 'llm' when APP_ENV is not 'local' or 'test'"
                )
            if self.LOG_LEVEL.strip().upper() == "DEBUG":
                # I4 covers INFO and above only; DEBUG lines may hold raw text (F13).
                raise ValueError(
                    "LOG_LEVEL must not be DEBUG when APP_ENV is not 'local' or 'test'"
                )
            if self.STREAM_MODE.strip().lower() == "provisional":
                # Provisional streams model text before any guard has seen it (F7).
                raise ValueError(
                    "STREAM_MODE must be 'validated' when APP_ENV is not 'local' or 'test'"
                )
            if self.INJECTION_GRAY_POLICY == "allow" and self.INJECTION_CLASSIFIER == "none":
                # Unclassified gray-zone input would reach the model (audit F1/F5, D-105).
                raise ValueError(
                    "INJECTION_GRAY_POLICY must be 'block' unless INJECTION_CLASSIFIER is 'llm' "
                    "when APP_ENV is not 'local' or 'test'"
                )
            if not self.GUARD_ENABLED or self.GUARD_FAIL_MODE != "closed":
                raise ValueError(
                    "GUARD_ENABLED must be true and GUARD_FAIL_MODE must be 'closed' "
                    "when APP_ENV is not 'local' or 'test'"
                )
            if self.ANSWER_PROMPT_VERSION or self.PROMPTS_DIR:
                raise ValueError(
                    "ANSWER_PROMPT_VERSION and PROMPTS_DIR must be empty when APP_ENV is not "
                    "'local' or 'test'; change the active prompt with `kb prompts promote`"
                )
            if self.TRACE_CAPTURE_CONTEXT_TEXT:
                raise ValueError(
                    "TRACE_CAPTURE_CONTEXT_TEXT must be false when APP_ENV is not 'local' or 'test'"
                )
            if self.TRACING_ENABLED and not self.TRACE_HASH_SALT:
                raise ValueError(
                    "TRACE_HASH_SALT is required when tracing is on and APP_ENV is not "
                    "'local' or 'test'"
                )
            if self.TRACE_EXPORT == "otlp" and not self.OTEL_EXPORTER_OTLP_ENDPOINT:
                raise ValueError("OTEL_EXPORTER_OTLP_ENDPOINT is required when TRACE_EXPORT=otlp")
            origins = [o.strip() for o in self.CORS_ALLOW_ORIGINS.split(",") if o.strip()]
            if "*" in origins:
                raise ValueError(
                    "CORS_ALLOW_ORIGINS must not contain '*' when APP_ENV is not 'local' or 'test'"
                )
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
