"""Factory for building embedder instances based on application settings."""

from kb.config import Settings, get_settings
from kb.domain.protocols import EmbedderProtocol, LLMProtocol, RerankerProtocol
from kb.llm.bm25_reranker import BM25Reranker
from kb.llm.fakes import FakeEmbedder, FakeLLM, FakeReranker
from kb.llm.ollama import OllamaLLM


class ConfigError(Exception):
    """Exception raised when configuration is invalid or missing required provider."""


def build_embedder(settings: Settings | None = None) -> EmbedderProtocol:
    """Select and instantiate an EmbedderProtocol implementation from configuration.

    'fake' is always available for deterministic local testing.
    'sentence-transformers' uses local models.
    """
    if settings is None:
        settings = get_settings()

    provider = settings.EMBEDDING_PROVIDER.strip().lower()
    if not provider:
        raise ConfigError(
            "EMBEDDING_PROVIDER is unset. Set EMBEDDING_PROVIDER='fake' for testing "
            "or 'sentence-transformers' for local model embeddings."
        )

    if provider == "fake":
        return FakeEmbedder(
            dimension=settings.EMBEDDING_DIM,
            model_name=settings.EMBEDDING_MODEL or "fake-embedder",
        )

    if provider == "sentence-transformers":
        from kb.llm.sentence_transformers import SentenceTransformersEmbedder

        return SentenceTransformersEmbedder(
            model_name=settings.EMBEDDING_MODEL,
            dimension=settings.EMBEDDING_DIM,
            query_prefix=settings.EMBEDDING_QUERY_PREFIX,
        )

    raise ConfigError(
        f"Unsupported EMBEDDING_PROVIDER '{provider}'. "
        "Supported providers: 'fake', 'sentence-transformers'."
    )


def build_reranker(settings: Settings | None = None) -> RerankerProtocol:
    """Select and instantiate a RerankerProtocol implementation from configuration.

    'fake' is always available for deterministic local testing.
    'sentence-transformers' uses a local CrossEncoder model.
    """
    if settings is None:
        settings = get_settings()

    provider = settings.RERANKER_PROVIDER.strip().lower()
    if not provider:
        raise ConfigError(
            "RERANKER_PROVIDER is unset. Set RERANKER_PROVIDER='fake' for testing "
            "or 'sentence-transformers' for local cross-encoder reranking."
        )

    if provider == "fake":
        return FakeReranker()

    if provider == "bm25":
        return BM25Reranker(model_name=settings.RERANKER_MODEL or "okapi-bm25")

    if provider == "sentence-transformers":
        from kb.llm.sentence_transformers import SentenceTransformersReranker

        return SentenceTransformersReranker(
            model_name=settings.RERANKER_MODEL or "cross-encoder/ms-marco-MiniLM-L-6-v2",
        )

    raise ConfigError(
        f"Unsupported RERANKER_PROVIDER '{provider}'. "
        "Supported providers: 'fake', 'bm25', 'sentence-transformers'."
    )


def build_llm(settings: Settings | None = None) -> LLMProtocol:
    """Select and instantiate an LLMProtocol implementation from configuration.

    'fake' is always available for deterministic local testing.
    'ollama' connects to local Ollama daemon using configured model.
    """
    if settings is None:
        settings = get_settings()

    provider = settings.LLM_PROVIDER.strip().lower()
    if not provider:
        raise ConfigError(
            "LLM_PROVIDER is unset. Set LLM_PROVIDER='fake' for testing "
            "or 'ollama' for local inference."
        )

    if provider == "fake":
        return FakeLLM(
            model_name=settings.LLM_MODEL or "fake-model",
            mode=settings.FAKE_LLM_MODE,
        )

    if provider == "ollama":
        return OllamaLLM(
            base_url=settings.OLLAMA_BASE_URL,
            model=settings.LLM_MODEL or "llama3.2:3b",
            num_ctx=settings.OLLAMA_NUM_CTX,
            keep_alive=settings.OLLAMA_KEEP_ALIVE,
            timeout_seconds=settings.OLLAMA_TIMEOUT_SECONDS,
            default_max_tokens=settings.OLLAMA_MAX_TOKENS,
        )

    raise ConfigError(
        f"Unsupported LLM_PROVIDER '{provider}'. Supported providers: 'fake', 'ollama'."
    )


def build_judge(settings: Settings | None = None) -> LLMProtocol:
    """Select and instantiate an LLMProtocol judge implementation from configuration.

    'fake' is always available for deterministic testing.
    'ollama' connects to the configured Ollama daemon (JUDGE_BASE_URL or OLLAMA_BASE_URL).
    """
    if settings is None:
        settings = get_settings()

    provider = settings.JUDGE_PROVIDER.strip().lower()
    if not provider:
        raise ConfigError(
            "JUDGE_PROVIDER is unset. Set JUDGE_PROVIDER='fake' for testing "
            "or 'ollama' with JUDGE_MODEL for evaluation."
        )

    if provider == "fake":
        return FakeLLM(model_name=settings.JUDGE_MODEL or "fake-judge")

    if provider == "ollama":
        if not settings.JUDGE_MODEL.strip():
            raise ConfigError("JUDGE_MODEL is required when JUDGE_PROVIDER='ollama'.")
        base_url = settings.JUDGE_BASE_URL.strip() or settings.OLLAMA_BASE_URL
        return OllamaLLM(
            base_url=base_url,
            model=settings.JUDGE_MODEL.strip(),
            num_ctx=settings.OLLAMA_NUM_CTX,
            keep_alive=settings.OLLAMA_KEEP_ALIVE,
            timeout_seconds=settings.OLLAMA_TIMEOUT_SECONDS,
            default_max_tokens=settings.OLLAMA_MAX_TOKENS,
        )

    raise ConfigError(
        f"Unsupported JUDGE_PROVIDER '{provider}'. Supported providers: 'fake', 'ollama'."
    )
