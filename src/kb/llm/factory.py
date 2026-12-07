"""Factory for building embedder instances based on application settings."""

import logging

from kb.config import Settings, get_settings
from kb.domain.protocols import (
    EmbedderProtocol,
    LLMProtocol,
    NLIScorerProtocol,
    RerankerProtocol,
)
from kb.llm.bm25_reranker import BM25Reranker
from kb.llm.fakes import FakeEmbedder, FakeLLM, FakeNLI, FakeReranker
from kb.llm.ollama import OllamaLLM

logger = logging.getLogger(__name__)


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


def build_fallback_llm(settings: Settings | None = None) -> LLMProtocol | None:
    """The fallback model for answer and rewrite calls, or None when none is configured (D-149).

    ``LLM_FALLBACK_PROVIDER`` empty means no fallback. It runs on the same Ollama daemon as the
    primary (``OLLAMA_BASE_URL``), so it protects against a model that fails or is overloaded,
    not against the daemon being down.
    """
    if settings is None:
        settings = get_settings()
    provider = settings.LLM_FALLBACK_PROVIDER.strip().lower()
    if not provider:
        return None
    model = settings.LLM_FALLBACK_MODEL.strip()
    if provider == "fake":
        return FakeLLM(model_name=model)
    if provider == "ollama":
        return OllamaLLM(
            base_url=settings.OLLAMA_BASE_URL,
            model=model,
            num_ctx=settings.OLLAMA_NUM_CTX,
            keep_alive=settings.OLLAMA_KEEP_ALIVE,
            timeout_seconds=settings.OLLAMA_TIMEOUT_SECONDS,
            default_max_tokens=settings.OLLAMA_MAX_TOKENS,
        )
    raise ConfigError(
        f"Unsupported LLM_FALLBACK_PROVIDER '{provider}'. Supported providers: 'fake', 'ollama'."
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


def build_guard_llm(settings: Settings | None = None) -> LLMProtocol:
    """Select the model for the gray-zone injection classifier.

    Uses GUARD_LLM_PROVIDER / GUARD_LLM_MODEL when set, else the judge settings, else the main
    LLM (logged as a warning: the same model that answers also screens its own input).
    """
    if settings is None:
        settings = get_settings()

    provider = settings.GUARD_LLM_PROVIDER.strip().lower()
    model = settings.GUARD_LLM_MODEL.strip()
    base_url = settings.OLLAMA_BASE_URL
    if not provider:
        if settings.JUDGE_PROVIDER.strip():
            provider = settings.JUDGE_PROVIDER.strip().lower()
            model = model or settings.JUDGE_MODEL.strip()
            base_url = settings.JUDGE_BASE_URL.strip() or base_url
        else:
            logger.warning(
                "GUARD_LLM_PROVIDER and JUDGE_PROVIDER are unset; the injection classifier "
                "uses the main LLM"
            )
            provider = settings.LLM_PROVIDER.strip().lower()
            model = model or settings.LLM_MODEL.strip()

    if provider == "fake":
        return FakeLLM(model_name=model or "fake-guard")
    if provider == "ollama":
        if not model:
            raise ConfigError("GUARD_LLM_MODEL is required for the ollama guard model.")
        return OllamaLLM(
            base_url=base_url,
            model=model,
            num_ctx=settings.OLLAMA_NUM_CTX,
            keep_alive=settings.OLLAMA_KEEP_ALIVE,
            timeout_seconds=settings.OLLAMA_TIMEOUT_SECONDS,
            default_max_tokens=settings.OLLAMA_MAX_TOKENS,
        )
    raise ConfigError(
        f"Unsupported guard LLM provider '{provider}'. Supported providers: 'fake', 'ollama'."
    )


def build_nli_scorer(settings: Settings | None = None) -> NLIScorerProtocol:
    """The NLI model for ``GROUNDING_CHECK=nli`` (D-113); ``fake`` gives a word-overlap double.

    The real model is loaded on its first use, not here.
    """
    if settings is None:
        settings = get_settings()
    model = settings.GROUNDING_NLI_MODEL.strip()
    if not model:
        raise ConfigError("GROUNDING_NLI_MODEL is required when GROUNDING_CHECK=nli.")
    if model.lower() == "fake":
        return FakeNLI()
    from kb.llm.nli import SentenceTransformersNLI

    return SentenceTransformersNLI(model)
