"""Ollama provider adapter implementing LLMProtocol.

Enforces Invariant I6: Vendor and transport details for Ollama are strictly
isolated to this module in src/kb/llm/.
"""

import json
import logging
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

logger = logging.getLogger(__name__)


def _usage_from_final_line(data: dict[str, Any]) -> TokenUsage | None:
    """Build TokenUsage from the counts on Ollama's final stream line, if it has them."""
    prompt = data.get("prompt_eval_count")
    completion = data.get("eval_count")
    if not isinstance(prompt, int) or not isinstance(completion, int):
        return None
    return TokenUsage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
    )


def _describe(exc: BaseException) -> str:
    """Return the exception type plus message; httpx timeouts have an empty message."""
    text = str(exc)
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def _status_error(exc: httpx.HTTPStatusError, base_url: str, what: str = "") -> LLMError:
    """Map an HTTP error status to the error class that says whether a retry can help.

    429 and 503 are overload (retry later); other 5xx and 408 are transient failures (retry);
    any other 4xx means the request itself was refused, which a retry cannot fix (D-148).
    """
    status = exc.response.status_code
    message = f"Ollama {what}connection error at {base_url}: HTTP {status}"
    if status in (429, 503):
        return LLMOverloadedError(message)
    if 400 <= status < 500 and status != 408:
        return LLMRejectedError(message)
    return LLMUnavailableError(message)


class OllamaLLM(LLMProtocol):
    """Local LLM adapter connecting to an Ollama daemon via HTTP API.

    Every request runs in Ollama's JSON mode, so **prompts must instruct the model to
    answer with a JSON object** (all prompts in ``prompts/`` do). With a prompt that does
    not ask for JSON the model can ramble until the token cap or the context is full.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2:3b",
        *,
        num_ctx: int = 4096,
        keep_alive: str = "5m",
        timeout_seconds: float = 120,
        default_max_tokens: int = 1024,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """Initialize Ollama adapter with API endpoint, model tag and runtime options.

        Args:
            base_url: Ollama daemon base URL.
            model: Model tag to run.
            num_ctx: Context window (tokens) sent on every request. Ollama silently
                truncates prompts that exceed the loaded context, so this must be set
                explicitly rather than inherited from the server default.
            keep_alive: How long Ollama keeps the model loaded after a request, so the
                next call skips the model load.
            timeout_seconds: Socket timeout for each HTTP call to Ollama. This bounds
                one read, not the whole request; the API's QUERY_TIMEOUT_SECONDS bounds
                the end-to-end budget.
            default_max_tokens: Output-token cap (``num_predict``) used when a call passes no
                ``max_tokens``. Bounds a model that rambles in JSON mode; a call's explicit
                ``max_tokens`` always wins.
            transport: Optional httpx transport used by generate() and stream(); tests
                inject a mock so no network is needed. Production leaves it unset.
        """
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive
        self.timeout_seconds = timeout_seconds
        self.default_max_tokens = default_max_tokens
        self._transport = transport

    @property
    def model_name(self) -> str:
        """Return model identifier."""
        return self.model

    async def health_check(self) -> bool:
        """Return True when the Ollama daemon answers ``GET /api/version``.

        Used by the readiness probe. It never raises and uses a short timeout, so a dead
        daemon cannot make ``/health/ready`` hang.
        """
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(min(self.timeout_seconds, 3.0)),
                transport=self._transport,
            ) as http:
                resp = await http.get(f"{self.base_url}/api/version")
            return resp.is_success
        except httpx.HTTPError:
            return False

    async def _post_json(self, url: str, payload: dict[str, object]) -> dict[str, Any]:
        """POST a JSON body to Ollama and return the decoded JSON reply.

        Runs on the event loop (no worker thread), so cancelling the awaiting task, for
        example when the query budget expires or the client disconnects, closes the
        connection and Ollama stops generating instead of finishing a discarded answer.

        Raises:
            LLMTimeoutError: When no reply arrives within the socket timeout.
            LLMUnavailableError: On a connection failure, a non-2xx reply, or a non-JSON body.
        """
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout_seconds),
                transport=self._transport,
            ) as http:
                resp = await http.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()
        except httpx.TimeoutException as e:
            logger.error("Ollama call timed out at %s: %s", url, _describe(e))
            raise LLMTimeoutError(f"Ollama timed out at {self.base_url}: {_describe(e)}") from e
        except httpx.HTTPStatusError as e:
            logger.error("Ollama answered HTTP %d at %s", e.response.status_code, url)
            raise _status_error(e, self.base_url) from e
        except httpx.HTTPError as e:
            logger.error("Failed to connect to Ollama at %s: %s", url, _describe(e))
            raise LLMUnavailableError(
                f"Ollama connection error at {self.base_url}: {_describe(e)}"
            ) from e
        except ValueError as e:
            raise LLMUnavailableError("Ollama returned a non-JSON response.") from e
        if not isinstance(data, dict):
            raise LLMUnavailableError("Ollama returned an unexpected response shape.")
        return data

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
        """Build the /api/generate request body shared by generate() and stream().

        Every prompt this project sends demands a strict JSON object (answer, query
        rewrite, judges, golden generation), so JSON mode is always on. Ollama then
        constrains decoding to valid JSON instead of relying on the model to comply. With
        ``json_schema`` the decoding is constrained to that schema (Ollama structured outputs).
        """
        options: dict[str, object] = {
            "temperature": temperature,
            "num_ctx": self.num_ctx,
        }
        options["num_predict"] = max_tokens if max_tokens is not None else self.default_max_tokens

        payload: dict[str, object] = {
            "model": self.model,
            "prompt": prompt,
            "stream": stream,
            "format": json_schema if json_schema is not None else "json",
            "keep_alive": self.keep_alive,
            "options": options,
        }
        if system_prompt:
            payload["system"] = system_prompt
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
        """Generate response from Ollama endpoint."""
        url = f"{self.base_url}/api/generate"
        payload = self._build_payload(
            prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False,
            json_schema=json_schema,
        )

        data = await self._post_json(url, payload)

        content = str(data.get("response", ""))
        p_eval = data.get("prompt_eval_count")
        prompt_tokens = int(p_eval) if isinstance(p_eval, (int, str)) else len(prompt.split())
        c_eval = data.get("eval_count")
        completion_tokens = int(c_eval) if isinstance(c_eval, (int, str)) else len(content.split())
        total_tokens = prompt_tokens + completion_tokens

        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )

        return LLMResponse(content=content, usage=usage, model=self.model)

    async def stream(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str | TokenUsage]:
        """Stream generated text chunks, then token usage, from the Ollama endpoint.

        Ollama reports ``prompt_eval_count`` and ``eval_count`` on its final (``done``)
        line; when present they are yielded last as one ``TokenUsage``.
        """
        url = f"{self.base_url}/api/generate"
        payload = self._build_payload(
            prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )

        # Lines are yielded as Ollama produces them, so the first token reaches the caller
        # while the model is still generating. Leaving the async-with (normal end, error, or
        # the consumer cancelling) closes the connection, which makes Ollama stop generating.
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout_seconds),
                transport=self._transport,
            ) as http:
                async with http.stream("POST", url, json=payload) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        line_str = line.strip()
                        if not line_str:
                            continue
                        try:
                            chunk_data = json.loads(line_str)
                        except json.JSONDecodeError as e:
                            raise LLMUnavailableError(
                                "Ollama returned a malformed stream line."
                            ) from e
                        error = chunk_data.get("error")
                        if error:
                            raise LLMUnavailableError(
                                f"Ollama reported an error while streaming: {error}"
                            )
                        chunk_text = chunk_data.get("response", "")
                        if chunk_text:
                            yield chunk_text
                        if chunk_data.get("done"):
                            usage = _usage_from_final_line(chunk_data)
                            if usage is not None:
                                yield usage
        except httpx.TimeoutException as e:
            logger.error("Ollama stream timed out at %s: %s", url, _describe(e))
            raise LLMTimeoutError(
                f"Ollama streaming timed out at {self.base_url}: {_describe(e)}"
            ) from e
        except httpx.HTTPStatusError as e:
            logger.error("Ollama answered HTTP %d at %s", e.response.status_code, url)
            raise _status_error(e, self.base_url, "streaming ") from e
        except httpx.HTTPError as e:
            logger.error("Failed to stream from Ollama at %s: %s", url, _describe(e))
            raise LLMUnavailableError(
                f"Ollama streaming connection error at {self.base_url}: {_describe(e)}"
            ) from e
