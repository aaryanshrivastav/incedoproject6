"""Single LLM call wrapper enforcing Invariant I7."""

import time
from collections.abc import AsyncIterator

from pydantic import BaseModel, ConfigDict, Field

from kb.domain.protocols import LLMProtocol, LLMResponse, TokenUsage
from kb.observability.tracing import model_call


class LLMClientResult(BaseModel):
    """Result of an LLM generation call wrapped with telemetry."""

    model_config = ConfigDict(frozen=True)

    response: LLMResponse = Field(description="Underlying response from the LLM")
    latency_ms: float = Field(ge=0.0, description="Call duration in milliseconds")


class LLMClient:
    """Unified wrapper around LLMProtocol implementations.

    Enforces Invariant I7: All LLM calls pass through this single client,
    exposing hook points for guardrails, tracing, retries, and metrics.
    """

    def __init__(self, llm: LLMProtocol) -> None:
        """Initialize client with a concrete LLMProtocol implementation."""
        self._llm = llm

    @property
    def model_name(self) -> str:
        """Return the underlying model identifier, or "unknown" if the adapter has none."""
        return str(getattr(self._llm, "model_name", "unknown"))

    async def health_check(self) -> bool:
        """Return whether the backing model service is reachable.

        Adapters that expose an async ``health_check()`` are probed; adapters without one
        (fakes, in-process models) count as ready. Never raises.
        """
        probe = getattr(self._llm, "health_check", None)
        if probe is None:
            return True
        try:
            return bool(await probe())
        except Exception:
            return False

    async def _before_call(self, prompt: str, system_prompt: str | None) -> None:
        """Hook point for input guardrails, request redaction, and trace creation."""
        # Future phases attach input guardrails and trace initialization here.

    async def _after_call(self, result: LLMResponse, latency_ms: float) -> None:
        """Hook point for output guardrails, metrics recording, and trace completion."""
        # Future phases attach output guardrails, cost logging, and telemetry here.

    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        json_schema: dict[str, object] | None = None,
        purpose: str = "answer",
    ) -> LLMClientResult:
        """Delegate generation to the underlying LLM, measuring duration and invoking hooks.

        ``json_schema`` is passed on only when given, so adapters that predate it still work.
        ``purpose`` (answer, rewrite, guard or judge) labels the call's span and metrics; it never
        reaches the provider.
        """
        await self._before_call(prompt, system_prompt)

        with model_call("llm", purpose, self.model_name) as call:
            start_time = time.perf_counter()
            if json_schema is None:
                response = await self._llm.generate(
                    prompt,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            else:
                response = await self._llm.generate(
                    prompt,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_schema=json_schema,
                )
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            call.finish(
                tokens_in=response.usage.prompt_tokens,
                tokens_out=response.usage.completion_tokens,
            )

        await self._after_call(response, latency_ms)

        return LLMClientResult(response=response, latency_ms=latency_ms)

    async def stream(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        purpose: str = "answer",
    ) -> AsyncIterator[str | TokenUsage]:
        """Delegate streaming to the underlying LLM (text chunks, then optional usage)."""
        await self._before_call(prompt, system_prompt)

        with model_call("llm", purpose, self.model_name, streamed=True) as call:
            usage = TokenUsage()
            async for chunk in self._llm.stream(
                prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            ):
                if isinstance(chunk, TokenUsage):
                    usage = chunk
                else:
                    call.first_token()
                yield chunk
            call.finish(tokens_in=usage.prompt_tokens, tokens_out=usage.completion_tokens)
