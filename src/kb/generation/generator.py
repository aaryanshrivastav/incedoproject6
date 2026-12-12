"""Generator invoking LLMClient with prompt versioning and citation enforcement."""

import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from kb.domain.answers import AnswerResult, RefusalReason, Usage
from kb.domain.protocols import TokenUsage
from kb.domain.retrieval import ContextBundle
from kb.generation.citations import (
    ModelOutputParseError,
    extract_and_validate_citations,
    parse_model_output,
    resolve_citations,
)
from kb.generation.context_prompt import build_label_map, render_context
from kb.generation.prompts import load_prompt
from kb.generation.refusal_messages import (
    INVALID_OUTPUT_MESSAGE,
    MODEL_DECLINED_MESSAGE,
    UNCITED_MESSAGE,
)
from kb.generation.stream import AnswerStreamExtractor
from kb.llm.client import LLMClient
from kb.observability.tracing import note_prompt, span

logger = logging.getLogger(__name__)


def _context_ids(bundle: ContextBundle) -> list[UUID]:
    """Return the bundle's chunk IDs in context order (a set would order them arbitrarily)."""
    return [item.chunk_id for item in bundle.items]


def _declared_citations(parsed: dict[str, Any]) -> list[str]:
    """Read the model's ``citations`` field defensively: it is untrusted and may be any type.

    A list yields its non-null items as strings, a lone string is one reference, and anything
    else (number, bool, object) yields none. Resolution against the context happens later.
    """
    raw = parsed.get("citations")
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, list):
        return [str(c) for c in raw if c is not None]
    return []


# Retry instructions are versioned prompt files (I9, D-066). Each is appended to the user prompt.
JSON_RETRY_PROMPT = "answer_retry_json"
UNCITED_RETRY_PROMPT = "answer_retry_uncited"


@dataclass(frozen=True)
class _ParseOutcome:
    """Result of parsing a model reply, retrying once if it was not valid JSON.

    Attributes:
        parsed: The decoded JSON object, or None when the reply and its retry were both invalid.
        prompt_tokens: Prompt tokens spent on the retry call (0 when no retry was made).
        completion_tokens: Completion tokens spent on the retry call.
        model: Model name from the retry response, or None when no retry was made.
    """

    parsed: dict[str, Any] | None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str | None = None


class Generator:
    """Orchestrates prompt preparation, LLM generation, validation, and citation resolution."""

    def __init__(
        self,
        client: LLMClient,
        prompt_name: str = "answer",
        prompt_version: str | None = None,
        on_uncited: str = "retry",
        snippet_max_chars: int = 240,
    ) -> None:
        """Initialize generator with LLM client, prompt specs, and validation policies."""
        self.client = client
        self.prompt_name = prompt_name
        self.on_uncited = on_uncited.lower()
        self.snippet_max_chars = snippet_max_chars

        # Pre-load prompt templates to fail fast if any is missing
        # None means the registry's active version (or an in-memory eval override, D-134).
        self.metadata, self.system_prompt = load_prompt(prompt_name, prompt_version)
        self.prompt_version = self.metadata.version
        # Metadata is kept so each retry is recorded on the trace when it runs (F4, audit phase 6).
        self._json_retry_meta, self._json_retry_prompt = load_prompt(JSON_RETRY_PROMPT)
        self._uncited_retry_meta, self._uncited_retry_prompt = load_prompt(UNCITED_RETRY_PROMPT)

    @property
    def retry_prompt_versions(self) -> list[str]:
        """``name@version@sha256`` of both retry prompts: part of what an answer depends on."""
        metas = (self._json_retry_meta, self._uncited_retry_meta)
        return [f"{m.name}@{m.version}@{m.sha256}" for m in metas]

    async def _parse_or_retry(self, raw_content: str, user_prompt: str) -> _ParseOutcome:
        """Parse a model reply as JSON; if it is not valid, ask once more and parse that.

        Shared by the JSON and streaming flows so both retry by the same rule (audit X1).

        Args:
            raw_content: The model's first reply.
            user_prompt: The prompt that produced it; the retry appends the retry instruction.

        Returns:
            The parsed object plus the retry call's token usage and model name. ``parsed`` is
            None when the retry was invalid too, and the caller refuses with
            ``invalid_model_output``.

        Raises:
            LLMError: From the retry call, like any other model call.
        """
        try:
            return _ParseOutcome(parse_model_output(raw_content))
        except ModelOutputParseError:
            logger.warning("Model JSON parsing failed on initial attempt. Retrying once.")

        meta = self._json_retry_meta
        note_prompt(meta.name, meta.version, meta.sha256)
        retry_res = await self.client.generate(
            f"{user_prompt}\n\n{self._json_retry_prompt}",
            system_prompt=self.system_prompt,
            temperature=0.0,
        )
        usage = retry_res.response.usage
        try:
            parsed: dict[str, Any] | None = parse_model_output(retry_res.response.content)
        except ModelOutputParseError:
            logger.error("Model JSON parsing failed on retry. Refusing.")
            parsed = None
        return _ParseOutcome(
            parsed=parsed,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            model=retry_res.response.model,
        )

    def build_refusal(
        self,
        reason: RefusalReason,
        answer: str,
        *,
        model: str,
        context_chunk_ids: list[UUID],
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        invalid_citations: list[str] | None = None,
    ) -> AnswerResult:
        """Build the one refusal result shape: no citations, a typed reason, usage totals.

        Every refusal in the pipeline (pre-checks, model declines, invalid output, uncited
        answers) goes through here so the shape cannot drift between paths (I2).

        Args:
            reason: Typed refusal reason.
            answer: Human-readable explanation shown to the caller.
            model: Model identifier recorded on the result.
            context_chunk_ids: IDs of the chunks that were in the context.
            prompt_tokens: Prompt tokens spent so far (0 when no LLM call was made).
            completion_tokens: Completion tokens spent so far.
            invalid_citations: Cited IDs that were not in the context, if any.
        """
        return AnswerResult(
            answer=answer,
            citations=[],
            refusal=True,
            refusal_reason=reason,
            invalid_citations=invalid_citations or [],
            prompt_version=self.prompt_version,
            model=model,
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
            context_chunk_ids=context_chunk_ids,
        )

    async def generate(
        self,
        question: str,
        bundle: ContextBundle,
    ) -> AnswerResult:
        """Generate cited answer from question and assembled context bundle.

        Args:
            question: User inquiry string.
            bundle: ContextBundle containing retrieved reference chunks.

        Returns:
            AnswerResult model with sanitized text, validated citations, or refusal state.
        """
        context_ids = _context_ids(bundle)
        context_block = render_context(bundle)
        user_prompt = f"{context_block}\n\nUser Question:\n{question}"
        note_prompt(self.metadata.name, self.metadata.version, self.metadata.sha256)

        total_prompt_tokens = 0
        total_completion_tokens = 0

        # 1. First LLM generation attempt (Invariant I7: single client entry point)
        llm_res = await self.client.generate(
            user_prompt,
            system_prompt=self.system_prompt,
            temperature=0.0,
        )
        total_prompt_tokens += llm_res.response.usage.prompt_tokens
        total_completion_tokens += llm_res.response.usage.completion_tokens
        model_name = llm_res.response.model

        # 2. Parse model output JSON (with 1 retry on malformed JSON)
        outcome = await self._parse_or_retry(llm_res.response.content, user_prompt)
        total_prompt_tokens += outcome.prompt_tokens
        total_completion_tokens += outcome.completion_tokens
        model_name = outcome.model or model_name
        if outcome.parsed is None:
            return self.build_refusal(
                RefusalReason.invalid_model_output,
                INVALID_OUTPUT_MESSAGE,
                model=model_name,
                context_chunk_ids=context_ids,
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
            )

        return await self._finalize_parsed_output(
            outcome.parsed,
            user_prompt=user_prompt,
            bundle=bundle,
            model_name=model_name,
            total_prompt_tokens=total_prompt_tokens,
            total_completion_tokens=total_completion_tokens,
        )

    async def generate_stream(
        self,
        question: str,
        bundle: ContextBundle,
    ) -> AsyncIterator[tuple[str, str | AnswerResult]]:
        """Stream answer text deltas via LLMClient.stream, then yield validated AnswerResult."""
        context_ids = _context_ids(bundle)
        context_block = render_context(bundle)
        user_prompt = f"{context_block}\n\nUser Question:\n{question}"
        note_prompt(self.metadata.name, self.metadata.version, self.metadata.sha256)
        model_name = self.client.model_name

        extractor = AnswerStreamExtractor()
        raw_parts: list[str] = []
        total_prompt_tokens = 0
        total_completion_tokens = 0

        async for chunk in self.client.stream(
            user_prompt,
            system_prompt=self.system_prompt,
            temperature=0.0,
        ):
            if isinstance(chunk, TokenUsage):
                # Reported once, when the stream ends; it is accounting, not answer text.
                total_prompt_tokens += chunk.prompt_tokens
                total_completion_tokens += chunk.completion_tokens
                continue
            raw_parts.append(chunk)
            delta = extractor.feed(chunk)
            if delta:
                yield ("token", delta)

        tail = extractor.finish()
        if tail:
            yield ("token", tail)

        raw_content = "".join(raw_parts)

        outcome = await self._parse_or_retry(raw_content, user_prompt)
        total_prompt_tokens += outcome.prompt_tokens
        total_completion_tokens += outcome.completion_tokens
        model_name = outcome.model or model_name
        if outcome.parsed is None:
            yield (
                "result",
                self.build_refusal(
                    RefusalReason.invalid_model_output,
                    INVALID_OUTPUT_MESSAGE,
                    model=model_name,
                    context_chunk_ids=context_ids,
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                ),
            )
            return

        result = await self._finalize_parsed_output(
            outcome.parsed,
            user_prompt=user_prompt,
            bundle=bundle,
            model_name=model_name,
            total_prompt_tokens=total_prompt_tokens,
            total_completion_tokens=total_completion_tokens,
        )
        yield ("result", result)

    async def _finalize_parsed_output(
        self,
        parsed: dict[str, Any],
        *,
        user_prompt: str,
        bundle: ContextBundle,
        model_name: str,
        total_prompt_tokens: int,
        total_completion_tokens: int,
    ) -> AnswerResult:
        """Apply refusal, citation extraction/stripping, uncited retry, and resolution."""
        context_ids = _context_ids(bundle)
        label_map = build_label_map(bundle)

        # 3. Check for model-declared refusal
        if parsed.get("refusal") is True:
            # The model's own text is untrusted and never shown or stored (D-125).
            return self.build_refusal(
                RefusalReason.model_declined,
                MODEL_DECLINED_MESSAGE,
                model=model_name,
                context_chunk_ids=context_ids,
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
            )

        # 4. Extract and validate citations
        raw_answer = str(parsed.get("answer") or "")
        raw_citations = _declared_citations(parsed)
        with span("citations"):
            sanitized_answer, valid_ids, invalid_ids = extract_and_validate_citations(
                raw_answer, raw_citations, label_map
            )

        # 5. Handle non-refusal with zero valid citations
        if not valid_ids:
            if self.on_uncited == "retry":
                logger.warning("Non-refusal answer had zero valid citations. Retrying once.")
                meta = self._uncited_retry_meta
                note_prompt(meta.name, meta.version, meta.sha256)
                uncited_res = await self.client.generate(
                    f"{user_prompt}\n\n{self._uncited_retry_prompt}",
                    system_prompt=self.system_prompt,
                    temperature=0.0,
                )
                total_prompt_tokens += uncited_res.response.usage.prompt_tokens
                total_completion_tokens += uncited_res.response.usage.completion_tokens

                try:
                    retry_parsed = parse_model_output(uncited_res.response.content)
                    if retry_parsed.get("refusal") is True:
                        return self.build_refusal(
                            RefusalReason.model_declined,
                            MODEL_DECLINED_MESSAGE,
                            model=model_name,
                            context_chunk_ids=context_ids,
                            prompt_tokens=total_prompt_tokens,
                            completion_tokens=total_completion_tokens,
                        )

                    retry_raw_answer = str(retry_parsed.get("answer") or "")
                    retry_raw_citations = _declared_citations(retry_parsed)
                    sanitized_answer, valid_ids, invalid_ids = extract_and_validate_citations(
                        retry_raw_answer, retry_raw_citations, label_map
                    )
                except ModelOutputParseError:
                    valid_ids = []

            # If still zero valid citations, refuse
            if not valid_ids:
                return self.build_refusal(
                    RefusalReason.uncited_answer,
                    UNCITED_MESSAGE,
                    model=model_name,
                    context_chunk_ids=context_ids,
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    invalid_citations=invalid_ids,
                )

        # 6. Resolve citations to stored chunk text
        with span("citations"):
            citations = resolve_citations(valid_ids, bundle, max_chars=self.snippet_max_chars)

        return AnswerResult(
            answer=sanitized_answer,
            citations=citations,
            refusal=False,
            refusal_reason=None,
            invalid_citations=invalid_ids,
            prompt_version=self.prompt_version,
            model=model_name,
            usage=Usage(
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                total_tokens=total_prompt_tokens + total_completion_tokens,
            ),
            context_chunk_ids=context_ids,
        )
