"""Application configuration single source of truth."""

from functools import lru_cache
from uuid import UUID

from pydantic import Field, ValidationInfo, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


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
    LLM_PROVIDER: str = Field(default="ollama", description="LLM provider name")
    LLM_MODEL: str = Field(default="llama3.2:3b", description="LLM model identifier")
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
    REFUSAL_MIN_SCORE: float = Field(
        default=0.0,
        description="Minimum relevance score for answering (0.0 disables refusal gating)",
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
    RERANK_TOP_N: int = Field(default=8, description="Chunks kept after reranking")

    # Context assembly settings
    CONTEXT_BUDGET_TOKENS: int = Field(
        default=3000, description="Token budget for context assembly"
    )

    # Ingestion / OCR settings
    OCR_LANG: str = Field(
        default="eng", description="Language code for OCR fallback (default: eng)"
    )
    OCR_CHAR_THRESHOLD: int = Field(
        default=25,
        description="Minimum character count per page before triggering OCR fallback",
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
    RATE_LIMIT_QUERY: int = Field(default=20, ge=1, description="Query per-user limit")
    RATE_LIMIT_UPLOAD: int = Field(default=10, ge=1, description="Upload per-user limit")
    RATE_LIMIT_IP: int = Field(default=240, ge=1, description="Pre-auth per-IP limit")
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
        default=60, ge=1, description="Timeout in seconds for query/SSE generation"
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
        default=4096,
        ge=512,
        description="Context window (tokens) sent with every Ollama request",
    )
    OLLAMA_KEEP_ALIVE: str = Field(
        default="5m",
        description="How long Ollama keeps the model loaded after a request",
    )
    OLLAMA_TIMEOUT_SECONDS: int = Field(
        default=120,
        ge=1,
        description="Socket timeout (seconds) for Ollama HTTP calls",
    )
    OLLAMA_MAX_TOKENS: int = Field(
        default=1024,
        ge=16,
        description=(
            "Default cap on generated tokens (num_predict) for calls that set no limit, so a "
            "model that rambles in JSON mode stops instead of filling the context"
        ),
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
    def validate_production_security(self) -> "Settings":
        """Enforce non-default JWT_SECRET and explicit CORS origins outside local/test."""
        env = self.APP_ENV.strip().lower()
        if env not in ("local", "test"):
            if self.JWT_SECRET == "change-me-locally" or len(self.JWT_SECRET) < 32:
                raise ValueError(
                    "JWT_SECRET must be at least 32 characters and must not be the default "
                    "when APP_ENV is not 'local' or 'test'"
                )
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
