"""Single LLM call wrapper enforcing Invariant I7."""

import time
from collections.abc import AsyncIterator

from pydantic import BaseModel, ConfigDict, Field

from kb.domain.protocols import LLMProtocol, LLMResponse, TokenUsage
from kb.llm.resilience import (
    FALLBACK_PURPOSES,
    CallInfo,
    Resilience,
    Target,
    reset_request_deadline,
    set_request_deadline,
)
from kb.observability.tracing import model_call

# The request deadline is part of this client's contract: the API sets it, the client enforces it.
# resilience.py itself is imported only here and by the embedder/reranker wrappers (I7).
__all__ = ["LLMClient", "LLMClientResult", "reset_request_deadline", "set_request_deadline"]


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

    def __init__(
        self,
        llm: LLMProtocol,
        *,
        resilience: Resilience | None = None,
        fallback: LLMProtocol | None = None,
    ) -> None:
        """Initialize client with a concrete LLMProtocol implementation.

        Args:
            llm: The primary model.
            resilience: Retries, breaker, gate and deadline (7.2). None passes calls straight
                through, as offline tools (eval, red-team) and most unit tests want.
            fallback: A second model for answer and rewrite calls when the primary is out of
                retries or its breaker is open. Never used for guard or judge calls (D-149).
        """
        self._llm = llm
        self._resilience = resilience
        self._fallback = fallback if resilience is not None else None

    def _targets(self, purpose: str) -> list[Target]:
        """The primary model, then the fallback if this purpose may use it."""
        targets = [Target(self._llm, self.model_name)]
        if self._fallback is not None and purpose in FALLBACK_PURPOSES:
            name = str(getattr(self._fallback, "model_name", "unknown"))
            targets.append(Target(self._fallback, name, fallback=True))
        return targets

    @property
    def resilience(self) -> Resilience | None:
        """The shared retry/breaker/gate state, or None for a pass-through client."""
        return self._resilience

    @property
    def fallback_model_name(self) -> str | None:
        """The fallback model's name, or None when no fallback is configured."""
        if self._fallback is None:
            return None
        return str(getattr(self._fallback, "model_name", "unknown"))

    async def fallback_health_check(self) -> bool | None:
        """Whether the fallback model service answers; None when there is no fallback."""
        if self._fallback is None:
            return None
        probe = getattr(self._fallback, "health_check", None)
        if probe is None:
            return True
        try:
            return bool(await probe())
        except Exception:
            return False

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

        async def invoke(llm: LLMProtocol) -> LLMResponse:
            if json_schema is None:
                return await llm.generate(
                    prompt,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            return await llm.generate(
                prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                json_schema=json_schema,
            )

        with model_call("llm", purpose, self.model_name) as call:
            start_time = time.perf_counter()
            if self._resilience is None:
                response = await invoke(self._llm)
            else:
                response, info = await self._resilience.call(
                    purpose, self._targets(purpose), lambda target: invoke(target.llm)
                )
                call.served_by(info.model, fallback=info.fallback, retries=info.retries)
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

        def open_stream(llm: LLMProtocol) -> AsyncIterator[str | TokenUsage]:
            return llm.stream(
                prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )

        with model_call("llm", purpose, self.model_name, streamed=True) as call:
            usage = TokenUsage()
            info = CallInfo(model=self.model_name)
            source: AsyncIterator[str | TokenUsage]
            if self._resilience is None:
                source = open_stream(self._llm)
            else:
                source = self._resilience.stream(
                    purpose, self._targets(purpose), lambda target: open_stream(target.llm), info
                )
            try:
                async for chunk in source:
                    if isinstance(chunk, TokenUsage):
                        usage = chunk
                    else:
                        call.first_token()
                    yield chunk
            finally:
                # A consumer that stops early must not leave the provider stream (and a gate
                # slot) open until garbage collection.
                aclose = getattr(source, "aclose", None)
                if aclose is not None:
                    await aclose()
            call.served_by(info.model, fallback=info.fallback, retries=info.retries)
            call.finish(tokens_in=usage.prompt_tokens, tokens_out=usage.completion_tokens)
