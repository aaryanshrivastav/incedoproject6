"""Domain protocols and pydantic models for LLM, Embedder, and Reranker interfaces."""

from collections.abc import AsyncIterator, Sequence
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


class LLMError(RuntimeError):
    """A model call failed. Adapters raise a subclass so the API can pick a status code.

    It subclasses RuntimeError so existing ``except RuntimeError`` handlers keep working.
    The message may contain transport detail (host, error type); it is for logs only and must
    never be put into an API response.
    """


class LLMTimeoutError(LLMError):
    """The model did not answer before the socket timeout. The API returns 504."""


class LLMUnavailableError(LLMError):
    """The model service refused, failed, or sent an unusable reply. The API returns 502."""


class TokenUsage(BaseModel):
    """Token usage details for LLM execution."""

    model_config = ConfigDict(frozen=True)

    prompt_tokens: int = Field(default=0, ge=0, description="Tokens in the prompt")
    completion_tokens: int = Field(default=0, ge=0, description="Tokens in the completion")
    total_tokens: int = Field(default=0, ge=0, description="Total tokens consumed")


class LLMResponse(BaseModel):
    """Standardized response from an LLM generation call."""

    model_config = ConfigDict(frozen=True)

    content: str = Field(description="Generated text content")
    usage: TokenUsage = Field(default_factory=TokenUsage, description="Token usage details")
    model: str = Field(default="", description="Model identifier used for generation")


class ScoredCandidate(BaseModel):
    """Ranked and scored text candidate returned by a reranker."""

    model_config = ConfigDict(frozen=True)

    index: int = Field(ge=0, description="Original index of candidate in input list")
    text: str = Field(description="Candidate text content")
    score: float = Field(description="Relevance score assigned by reranker")


@runtime_checkable
class LLMProtocol(Protocol):
    """Protocol for language model text generation and streaming."""

    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        json_schema: dict[str, object] | None = None,
    ) -> LLMResponse:
        """Generate a complete text response from the given prompt.

        ``json_schema``, when given, asks the provider to constrain the output to that JSON
        schema; an adapter that cannot do so falls back to plain JSON output.
        """
        ...

    def stream(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str | TokenUsage]:
        """Stream chunks of generated text from the given prompt.

        Yields ``str`` text chunks. An adapter that learns the token counts when
        generation ends yields one final ``TokenUsage`` item; adapters that cannot
        report usage simply never yield one. Consumers must accept both types and
        must not treat the usage item as text.
        """
        ...


@runtime_checkable
class EmbedderProtocol(Protocol):
    """Protocol for generating dense vector embeddings."""

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed passages (document chunks) into float vectors."""
        ...

    async def embed_query(self, text: str) -> list[float]:
        """Embed one search query.

        Asymmetric models (such as BGE) expect a short instruction in front of a query but
        not in front of a passage, so queries and passages take different paths. Models
        without that convention return the same vector ``embed([text])`` would.
        """
        ...

    @property
    def dimension(self) -> int:
        """Return the vector dimensionality produced by this embedder."""
        ...

    @property
    def model_name(self) -> str:
        """Return the name or identifier of the underlying embedding model."""
        ...


@runtime_checkable
class RerankerProtocol(Protocol):
    """Protocol for reranking candidate texts against a query."""

    async def rerank(self, query: str, candidates: list[str]) -> list[ScoredCandidate]:
        """Rerank candidates based on relevance to query, returned in sorted order."""
        ...


@runtime_checkable
class NLIScorerProtocol(Protocol):
    """Protocol for a natural-language-inference model used by the grounding check (F10)."""

    @property
    def model_name(self) -> str:
        """The model identifier."""
        ...

    def entailment(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Probability that each (premise, hypothesis) premise entails the hypothesis (blocking)."""
        ...
