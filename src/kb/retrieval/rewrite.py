"""Conversation-aware query rewriting for elliptical follow-up questions."""

import json
import logging
import re
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict

from kb.generation.context_prompt import escape_chunk_text
from kb.generation.prompts import load_prompt
from kb.llm.client import LLMClient
from kb.observability.tracing import note_prompt

logger = logging.getLogger(__name__)

_CITATION_MARKER_RE = re.compile(r"\[\[chunk:[^\]]+\]\]")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_MAX_ASSISTANT_CHARS = 500
_MAX_REWRITTEN_CHARS = 500


@dataclass(frozen=True)
class HistoryTurn:
    """Single conversation turn passed to QueryRewriter."""

    role: str
    content: str


class RewrittenQuery(BaseModel):
    """Result of query rewriting."""

    model_config = ConfigDict(frozen=True)

    text: str
    used_history: bool = False


def _sanitize_assistant_text(content: str) -> str:
    """Strip inline citation markers and cap assistant history text."""
    stripped = _CITATION_MARKER_RE.sub("", content)
    collapsed = re.sub(r"\s+", " ", stripped).strip()
    if len(collapsed) > _MAX_ASSISTANT_CHARS:
        return collapsed[:_MAX_ASSISTANT_CHARS]
    return collapsed


def _extract_json_object(raw: str) -> dict[str, object]:
    """Parse strict JSON object, tolerating optional markdown code fences."""
    text = raw.strip()
    fence_match = _JSON_FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()
    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError("Rewrite output must be a JSON object.")
    return obj


class QueryRewriter:
    """Rewrites follow-up questions into standalone queries via LLMClient (I7, I9)."""

    def __init__(
        self,
        llm_client: LLMClient,
        *,
        history_turns: int = 4,
        prompt_name: str = "rewrite",
        prompt_version: str | None = None,
    ) -> None:
        self.client = llm_client
        self.history_turns = max(0, history_turns)
        self.prompt_name = prompt_name
        self.metadata, self.system_prompt = load_prompt(prompt_name, prompt_version)
        self.prompt_version = self.metadata.version

    def build_user_prompt(self, question: str, history: list[HistoryTurn]) -> str:
        """Render the delimited untrusted history block and follow-up question."""
        max_messages = self.history_turns * 2
        recent = history[-max_messages:] if max_messages > 0 else []
        lines: list[str] = []
        for turn in recent:
            role_label = "Assistant" if turn.role == "assistant" else "User"
            body = (
                _sanitize_assistant_text(turn.content)
                if turn.role == "assistant"
                else re.sub(r"\s+", " ", turn.content).strip()
            )
            if body:
                # History is replayed model/user text: defuse forged delimiters (I3).
                lines.append(f"{role_label}: {escape_chunk_text(body)}")

        history_block = "\n".join(lines)
        follow_up = escape_chunk_text(question.strip())
        return f"<history>\n{history_block}\n</history>\n\nFollow-up question: {follow_up}"

    async def rewrite(
        self,
        question: str,
        history: list[HistoryTurn],
    ) -> RewrittenQuery:
        """Rewrite question using history, falling back to original question on any failure."""
        clean_question = re.sub(r"\s+", " ", question).strip()
        if not history or self.history_turns <= 0:
            return RewrittenQuery(text=clean_question, used_history=False)

        user_prompt = self.build_user_prompt(clean_question, history)
        note_prompt(self.metadata.name, self.metadata.version, self.metadata.sha256)
        try:
            res = await self.client.generate(
                user_prompt,
                system_prompt=self.system_prompt,
                temperature=0.0,
                purpose="rewrite",
            )
            parsed = _extract_json_object(res.response.content)
            standalone_raw = parsed.get("standalone_question")
            if not isinstance(standalone_raw, str):
                raise ValueError("Missing or non-string 'standalone_question' field.")
            single_line = re.sub(r"\s+", " ", standalone_raw).strip()
            if not single_line:
                raise ValueError("Empty 'standalone_question' output.")
            capped = single_line[:_MAX_REWRITTEN_CHARS]
            return RewrittenQuery(text=capped, used_history=True)
        except Exception as exc:
            logger.warning("Query rewrite failed (%s); falling back to original question.", exc)
            return RewrittenQuery(text=clean_question, used_history=False)
