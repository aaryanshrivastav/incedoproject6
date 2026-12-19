"""Factory for building embedder instances based on application settings."""

import importlib.util
import logging

import redis.asyncio as aioredis

from kb.config import Settings, get_settings
from kb.domain.protocols import (
    EmbedderProtocol,
    LLMProtocol,
    NLIScorerProtocol,
    RerankerProtocol,
)
from kb.llm.bm25_reranker import BM25Reranker
from kb.llm.daily_cap import DailyCallCap
from kb.llm.fakes import FakeEmbedder, FakeLLM, FakeNLI, FakeReranker
from kb.llm.gemini import GeminiEmbedder
from kb.llm.ollama import OllamaLLM
from kb.llm.openrouter import OpenRouterLLM

logger = logging.getLogger(__name__)


class ConfigError(Exception):
    """Exception raised when configuration is invalid or missing required provider."""


def _require_local_models(setting: str) -> None:
    """Fail at start-up when a setting needs sentence-transformers and the image lacks it.

    An image built with ``LOCAL_MODELS=false`` (the Railway free profile, D-178) has no
    PyTorch, transformers or sentence-transformers. Without this check the app would start and
    fail on the first upload or question instead.
    """
    try:
        installed = importlib.util.find_spec("sentence_transformers") is not None
    except ValueError:
        # Raised only for a module already in sys.modules without a spec (a test stub): loaded.
        installed = True
    if not installed:
        raise ConfigError(
            f"{setting} needs the local models (sentence-transformers), which this installation "
            "does not have (an image built with LOCAL_MODELS=false). Use a hosted provider "
            "(EMBEDDING_PROVIDER=gemini, RERANKER_PROVIDER=bm25, GROUNDING_CHECK=llm) or "
            "rebuild with LOCAL_MODELS=true."
        )


def build_embedder(settings: Settings | None = None) -> EmbedderProtocol:
    """Select and instantiate an EmbedderProtocol implementation from configuration.

    'fake' is always available for deterministic local testing.
    'sentence-transformers' uses local models; 'gemini' the hosted Gemini API (D-178).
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
        _require_local_models("EMBEDDING_PROVIDER=sentence-transformers")
        from kb.llm.sentence_transformers import SentenceTransformersEmbedder

        return SentenceTransformersEmbedder(
            model_name=settings.EMBEDDING_MODEL,
            dimension=settings.EMBEDDING_DIM,
            query_prefix=settings.EMBEDDING_QUERY_PREFIX,
        )

    if provider == "gemini":
        if not settings.GEMINI_API_KEY.strip():
            raise ConfigError("GEMINI_API_KEY is required when EMBEDDING_PROVIDER is 'gemini'.")
        if not settings.EMBEDDING_MODEL.strip():
            raise ConfigError("EMBEDDING_MODEL is required when EMBEDDING_PROVIDER is 'gemini'.")
        return GeminiEmbedder(
            api_key=settings.GEMINI_API_KEY,
            model_name=settings.EMBEDDING_MODEL,
            dimension=settings.EMBEDDING_DIM,
            base_url=settings.GEMINI_BASE_URL,
            batch_size=settings.GEMINI_EMBED_BATCH_SIZE,
            timeout_seconds=settings.GEMINI_TIMEOUT_SECONDS,
            max_retries=settings.GEMINI_MAX_RETRIES,
        )

    raise ConfigError(
        f"Unsupported EMBEDDING_PROVIDER '{provider}'. "
        "Supported providers: 'fake', 'sentence-transformers', 'gemini'."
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
        _require_local_models("RERANKER_PROVIDER=sentence-transformers")
        from kb.llm.sentence_transformers import SentenceTransformersReranker

        return SentenceTransformersReranker(
            model_name=settings.RERANKER_MODEL or "cross-encoder/ms-marco-MiniLM-L-6-v2",
        )

    raise ConfigError(
        f"Unsupported RERANKER_PROVIDER '{provider}'. "
        "Supported providers: 'fake', 'bm25', 'sentence-transformers'."
    )


def _openrouter(settings: Settings, model: str, setting_name: str) -> OpenRouterLLM:
    """An OpenRouter client for ``model``, or ConfigError when it cannot work (D-169).

    Both mistakes are caught at start-up instead of on the first request, which on the free
    tier would also spend part of a small daily quota: a missing key, and a model name that is
    not an OpenRouter id (those are ``vendor/name``, so a leftover Ollama tag such as
    ``llama3.2:3b`` is refused). The key is never part of the message.
    """
    if not settings.OPENROUTER_API_KEY.strip():
        raise ConfigError(
            f"OPENROUTER_API_KEY is required when {setting_name} is 'openrouter'. "
            "Set it in the environment or .env."
        )
    cleaned = model.strip()
    if "/" not in cleaned:
        raise ConfigError(
            f"The model for {setting_name}='openrouter' must be an OpenRouter model id "
            f"such as 'vendor/name:free', got '{cleaned}'."
        )
    return OpenRouterLLM(
        settings.OPENROUTER_API_KEY,
        cleaned,
        base_url=settings.OPENROUTER_BASE_URL,
        timeout_seconds=settings.OPENROUTER_TIMEOUT_SECONDS,
        default_max_tokens=settings.OPENROUTER_MAX_TOKENS,
        min_output_tokens=settings.OPENROUTER_MIN_OUTPUT_TOKENS,
        call_cap=_daily_call_cap(settings),
    )


_CALL_CAPS: dict[tuple[str, int], DailyCallCap] = {}


def _daily_call_cap(settings: Settings) -> DailyCallCap | None:
    """The one daily budget every OpenRouter client of this process shares (D-175).

    The answer, fallback, judge and guard clients all count against the same Redis key, as
    the provider counts every request against the same account. None when the cap is 0 (off).
    The Redis client connects on first use, so building it costs nothing at start-up.
    """
    limit = settings.OPENROUTER_DAILY_CALL_CAP
    if limit <= 0:
        return None
    key = (settings.REDIS_URL, limit)
    cap = _CALL_CAPS.get(key)
    if cap is None:
        cap = DailyCallCap(aioredis.from_url(settings.REDIS_URL), limit)
        _CALL_CAPS[key] = cap
    return cap


def build_llm(settings: Settings | None = None) -> LLMProtocol:
    """Select and instantiate an LLMProtocol implementation from configuration.

    'fake' is always available for deterministic local testing.
    'ollama' connects to local Ollama daemon using configured model.
    'openrouter' calls OpenRouter's hosted API with LLM_MODEL as the model id (D-169).
    """
    if settings is None:
        settings = get_settings()

    provider = settings.LLM_PROVIDER.strip().lower()
    if not provider:
        raise ConfigError(
            "LLM_PROVIDER is unset. Set LLM_PROVIDER='fake' for testing "
            "'ollama' for local inference or 'openrouter' for the hosted demo."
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

    if provider == "openrouter":
        return _openrouter(settings, settings.LLM_MODEL, "LLM_PROVIDER")

    raise ConfigError(
        f"Unsupported LLM_PROVIDER '{provider}'. Supported providers: 'fake', 'ollama', "
        "'openrouter'."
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
    if provider == "openrouter":
        return _openrouter(settings, model, "LLM_FALLBACK_PROVIDER")
    raise ConfigError(
        f"Unsupported LLM_FALLBACK_PROVIDER '{provider}'. Supported providers: 'fake', 'ollama', "
        "'openrouter'."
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
            "'ollama' or 'openrouter' with JUDGE_MODEL for evaluation."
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

    if provider == "openrouter":
        return _openrouter(settings, settings.JUDGE_MODEL, "JUDGE_PROVIDER")

    raise ConfigError(
        f"Unsupported JUDGE_PROVIDER '{provider}'. Supported providers: 'fake', 'ollama', "
        "'openrouter'."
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
    if provider == "openrouter":
        return _openrouter(settings, model, "GUARD_LLM_PROVIDER")
    raise ConfigError(
        f"Unsupported guard LLM provider '{provider}'. Supported providers: 'fake', 'ollama', "
        "'openrouter'."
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
    _require_local_models("GROUNDING_CHECK=nli")
    from kb.llm.nli import SentenceTransformersNLI

    return SentenceTransformersNLI(model)
