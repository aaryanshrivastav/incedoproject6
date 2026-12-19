"""OpenRouter provider adapter implementing LLMProtocol (D-169).

OpenRouter speaks the OpenAI chat-completions protocol, so this adapter is plain HTTP and needs no
vendor SDK. Invariant I6: everything OpenRouter-specific stays in this module.

Two rules shape it:

* **The API key never leaves the Authorization header.** It is not logged, not part of any
  exception message and not part of ``repr``. Error messages carry the HTTP status or the error
  code OpenRouter reported, never its message text or the response body (a provider's error text
  can echo parts of the prompt).
* **A request counts against a small daily quota on the free tier**, so nothing here makes a
  request the caller did not ask for: no retries (the resilience layer owns them) and a readiness
  probe that only reads the public model list, which is not a completion.
"""

import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from kb.domain.protocols import (
    LLMError,
    LLMOverloadedError,
    LLMProtocol,
    LLMRejectedError,
    LLMResponse,
    LLMTimeoutError,
    LLMUnavailableError,
    TokenUsage,
)
from kb.llm.daily_cap import DailyCallCap

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
HEALTH_CACHE_SECONDS = 30.0


def _describe(exc: BaseException) -> str:
    """The exception type plus message; httpx timeouts have an empty message."""
    text = str(exc)
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def _error_for_status(status: int, what: str = "") -> LLMError:
    """Map an HTTP status (or an error code in a reply body) to the error class for it.

    429 and 503 are overload (retry later); other 5xx and 408 are transient failures (retry);
    any other 4xx means the request was refused, which a retry cannot fix (D-148). Only the
    number is reported.
    """
    message = f"OpenRouter {what}error: HTTP {status}"
    if status in (429, 503):
        return LLMOverloadedError(message)
    if 400 <= status < 500 and status != 408:
        return LLMRejectedError(message)
    return LLMUnavailableError(message)


def _error_from_body(data: dict[str, Any], what: str = "") -> LLMError | None:
    """The error OpenRouter reports inside a reply (``{"error": {"code": ...}}``), if any.

    OpenRouter can answer HTTP 200 and still carry an error object, for example when the chosen
    provider failed after the request was accepted.
    """
    error = data.get("error")
    if error is None:
        return None
    code = error.get("code") if isinstance(error, dict) else None
    if isinstance(code, int) and not isinstance(code, bool):
        return _error_for_status(code, what)
    return LLMUnavailableError(f"OpenRouter {what}error: the reply reported an error")


def _usage_from(data: Any) -> TokenUsage | None:
    """TokenUsage from an OpenRouter ``usage`` object, or None when it has no integer counts."""
    if not isinstance(data, dict):
        return None
    prompt = data.get("prompt_tokens")
    completion = data.get("completion_tokens")
    if not isinstance(prompt, int) or not isinstance(completion, int):
        return None
    return TokenUsage(
        prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion
    )


class OpenRouterLLM(LLMProtocol):
    """Hosted LLM adapter for OpenRouter's chat-completions API.

    Every request asks for a JSON object (``response_format``), like the Ollama adapter, so the
    prompts in ``prompts/`` (which all demand JSON) work unchanged. Not every free model honours
    ``response_format``; the prompts still say "JSON only", and an invalid reply is handled by the
    generator's retry, as for any model.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        timeout_seconds: float = 120,
        default_max_tokens: int = 1024,
        min_output_tokens: int = 0,
        transport: httpx.AsyncBaseTransport | None = None,
        call_cap: DailyCallCap | None = None,
    ) -> None:
        """Initialize the adapter.

        Args:
            api_key: The OpenRouter API key. Held privately; never logged or shown by ``repr``.
            model: The OpenRouter model id, for example ``vendor/name:free``.
            base_url: API base URL (default ``https://openrouter.ai/api/v1``).
            timeout_seconds: Socket timeout for each HTTP call. It bounds one read, not the whole
                request; the API's QUERY_TIMEOUT_SECONDS bounds the end-to-end budget.
            default_max_tokens: Output-token cap used when a call passes no ``max_tokens``.
            min_output_tokens: Floor on the output-token cap of every request; 0 = none. A
                reasoning model spends its hidden reasoning out of the same allowance, so a
                small cap (a guard or grounding label) can leave an empty reply (D-178).
            transport: Optional httpx transport; tests inject a mock so no network is needed.
            call_cap: Optional shared daily budget (D-175). Every completion request takes one
                unit first; the readiness probe does not.

        Raises:
            ValueError: ``api_key`` or ``model`` is empty.
        """
        if not api_key.strip():
            raise ValueError("An OpenRouter API key is required.")
        if not model.strip():
            raise ValueError("An OpenRouter model id is required.")
        self._api_key = api_key.strip()
        self.model = model.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.default_max_tokens = default_max_tokens
        self.min_output_tokens = max(0, min_output_tokens)
        self._transport = transport
        self._call_cap = call_cap
        self._health: tuple[float, bool] | None = None

    async def _take_call(self) -> None:
        """Count this request against the daily cap, if there is one (before anything is sent)."""
        if self._call_cap is not None:
            await self._call_cap.take()

    def __repr__(self) -> str:
        return f"OpenRouterLLM(model={self.model!r}, base_url={self.base_url!r})"

    @property
    def model_name(self) -> str:
        """Return the configured model id (the id that is priced and keyed on)."""
        return self.model

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}

    async def health_check(self) -> bool:
        """True when OpenRouter's public model list answers; never a completion request.

        The readiness probe runs every few seconds, so the answer is kept for
        ``HEALTH_CACHE_SECONDS`` and a probe is never sent more often than that. It never
        raises and uses a short timeout.
        """
        now = time.monotonic()
        if self._health is not None and now - self._health[0] < HEALTH_CACHE_SECONDS:
            return self._health[1]
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(min(self.timeout_seconds, 3.0)),
                transport=self._transport,
            ) as http:
                resp = await http.get(f"{self.base_url}/models")
            ok = resp.is_success
        except httpx.HTTPError:
            ok = False
        self._health = (now, ok)
        return ok

    def _build_payload(
        self,
        prompt: str,
        *,
        system_prompt: str | None,
        temperature: float,
        max_tokens: int | None,
        stream: bool,
        json_schema: dict[str, object] | None = None,
    ) -> dict[str, object]:
        """The chat-completions request body shared by generate() and stream()."""
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        response_format: dict[str, object] = (
            {
                "type": "json_schema",
                "json_schema": {"name": "response", "strict": True, "schema": json_schema},
            }
            if json_schema is not None
            else {"type": "json_object"}
        )
        payload: dict[str, object] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max(
                max_tokens if max_tokens is not None else self.default_max_tokens,
                self.min_output_tokens,
            ),
            "stream": stream,
            "response_format": response_format,
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}
        return payload

    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        json_schema: dict[str, object] | None = None,
    ) -> LLMResponse:
        """Generate one reply.

        Raises:
            LLMTimeoutError: No reply within the socket timeout.
            LLMOverloadedError: HTTP 429 or 503, or the same code inside the reply.
            LLMRejectedError: Another 4xx: the request itself was refused.
            LLMUnavailableError: A connection failure, 5xx, an error reply, or a malformed body.
            DailyCapReachedError: The day's call budget is spent; nothing was sent.
            ServiceBusyError: The call counter could not be reached; nothing was sent.
        """
        url = f"{self.base_url}/chat/completions"
        payload = self._build_payload(
            prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False,
            json_schema=json_schema,
        )
        await self._take_call()
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout_seconds), transport=self._transport
            ) as http:
                resp = await http.post(url, json=payload, headers=self._headers())
                resp.raise_for_status()
                data = resp.json()
        except httpx.TimeoutException as e:
            logger.error("OpenRouter call timed out: %s", type(e).__name__)
            raise LLMTimeoutError(f"OpenRouter timed out: {_describe(e)}") from e
        except httpx.HTTPStatusError as e:
            logger.error("OpenRouter answered HTTP %d", e.response.status_code)
            raise _error_for_status(e.response.status_code) from e
        except httpx.HTTPError as e:
            logger.error("Failed to reach OpenRouter: %s", type(e).__name__)
            raise LLMUnavailableError(f"OpenRouter connection error: {type(e).__name__}") from e
        except ValueError as e:
            raise LLMUnavailableError("OpenRouter returned a non-JSON response.") from e
        if not isinstance(data, dict):
            raise LLMUnavailableError("OpenRouter returned an unexpected response shape.")
        body_error = _error_from_body(data)
        if body_error is not None:
            raise body_error

        content = self._content_of(data)
        usage = _usage_from(data.get("usage")) or TokenUsage(
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(content.split()),
            total_tokens=len(prompt.split()) + len(content.split()),
        )
        return LLMResponse(content=content, usage=usage, model=self.model)

    @staticmethod
    def _content_of(data: dict[str, Any]) -> str:
        """The text of the first choice; an absent or non-string content is empty text."""
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise LLMUnavailableError("OpenRouter returned a reply with no choices.")
        choice = choices[0]
        if choice.get("finish_reason") == "error":
            raise LLMUnavailableError("OpenRouter reported a generation error.")
        message = choice.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        return content if isinstance(content, str) else ""

    async def stream(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str | TokenUsage]:
        """Stream text chunks, then one ``TokenUsage`` when OpenRouter reports the counts.

        The stream is server-sent events: ``data: {json}`` lines, comment lines starting with
        ``:`` (keep-alives, skipped) and a final ``data: [DONE]``. An error object inside a
        chunk ends the stream with the matching error. Leaving the ``async with`` (normal end,
        error, or the consumer cancelling) closes the connection, so OpenRouter stops generating.

        Raises:
            The same classes as :meth:`generate`.
        """
        url = f"{self.base_url}/chat/completions"
        payload = self._build_payload(
            prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
        usage: TokenUsage | None = None
        await self._take_call()
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout_seconds), transport=self._transport
            ) as http:
                async with http.stream("POST", url, json=payload, headers=self._headers()) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        line_str = line.strip()
                        if not line_str or line_str.startswith(":"):
                            continue
                        if not line_str.startswith("data:"):
                            continue
                        body = line_str[len("data:") :].strip()
                        if body == "[DONE]":
                            break
                        try:
                            chunk = json.loads(body)
                        except json.JSONDecodeError as e:
                            raise LLMUnavailableError(
                                "OpenRouter returned a malformed stream line."
                            ) from e
                        if not isinstance(chunk, dict):
                            raise LLMUnavailableError(
                                "OpenRouter returned an unexpected stream line."
                            )
                        body_error = _error_from_body(chunk, "streaming ")
                        if body_error is not None:
                            raise body_error
                        text = self._delta_text(chunk)
                        if text:
                            yield text
                        usage = _usage_from(chunk.get("usage")) or usage
        except httpx.TimeoutException as e:
            logger.error("OpenRouter stream timed out: %s", type(e).__name__)
            raise LLMTimeoutError(f"OpenRouter streaming timed out: {_describe(e)}") from e
        except httpx.HTTPStatusError as e:
            logger.error("OpenRouter answered HTTP %d", e.response.status_code)
            raise _error_for_status(e.response.status_code, "streaming ") from e
        except httpx.HTTPError as e:
            logger.error("Failed to stream from OpenRouter: %s", type(e).__name__)
            raise LLMUnavailableError(
                f"OpenRouter streaming connection error: {type(e).__name__}"
            ) from e
        if usage is not None:
            yield usage

    @staticmethod
    def _delta_text(chunk: dict[str, Any]) -> str:
        """The text in one stream chunk's first choice, or empty text."""
        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return ""
        choice = choices[0]
        if choice.get("finish_reason") == "error":
            raise LLMUnavailableError("OpenRouter reported a generation error while streaming.")
        delta = choice.get("delta")
        content = delta.get("content") if isinstance(delta, dict) else None
        return content if isinstance(content, str) else ""
