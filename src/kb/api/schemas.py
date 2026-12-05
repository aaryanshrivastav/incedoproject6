"""Shared Pydantic request/response schemas for query, conversations, and feedback."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from kb.domain.answers import Citation, GuardrailAction, RefusalReason, ResponseKind, Usage


class CitationResponse(BaseModel):
    """Sanitized citation returned to API clients (never exposes source_uri)."""

    document_title: str
    page: int | None = None
    section: str | None = None
    snippet: str
    snippet_truncated: bool
    chunk_id: UUID
    document_id: UUID

    @classmethod
    def from_domain(cls, citation: Citation) -> "CitationResponse":
        """Convert domain Citation into API response without source_uri."""
        return cls(
            document_title=citation.document_title,
            page=citation.page,
            section=citation.section,
            snippet=citation.snippet,
            snippet_truncated=citation.snippet_truncated,
            chunk_id=citation.chunk_id,
            document_id=citation.document_id,
        )


class QueryRequest(BaseModel):
    """Request body for POST /v1/hubs/{hub_id}/query."""

    model_config = ConfigDict(extra="forbid")

    question: str
    conversation_id: UUID | None = None
    stream: bool = False

    @field_validator("question")
    @classmethod
    def validate_question(cls, v: str) -> str:
        """Trim whitespace and enforce 1..2000 non-blank characters."""
        trimmed = v.strip()
        if not trimmed:
            raise ValueError("question must not be blank.")
        if len(trimmed) > 2000:
            raise ValueError("question must be at most 2000 characters.")
        return trimmed


class QueryResponse(BaseModel):
    """Complete cited answer response (also emitted as SSE 'final' payload)."""

    answer: str
    citations: list[CitationResponse] = Field(default_factory=list)
    conversation_id: UUID
    message_id: UUID
    refusal: bool
    refusal_reason: RefusalReason | None = None
    kind: ResponseKind = ResponseKind.answer
    guardrail_action: GuardrailAction = Field(
        default=GuardrailAction.none,
        description=(
            "What the output guard did: none, redacted (text removed or masked) or blocked. "
            "Reasons are never exposed."
        ),
    )
    usage: Usage
    prompt_version: str


class ConversationSummaryResponse(BaseModel):
    """Conversation list item summary."""

    id: UUID
    title: str | None = None
    updated_at: datetime
    message_count: int


class ConversationListResponse(BaseModel):
    """Paginated list of caller's conversations in a hub."""

    items: list[ConversationSummaryResponse]
    next_cursor: str | None = None


CONVERSATION_TITLE_MAX_LEN = 120
"""Longest title a user may give a conversation (the automatic title is 60 characters)."""


class ConversationRenameRequest(BaseModel):
    """Request body for PATCH /v1/conversations/{conversation_id}."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(max_length=CONVERSATION_TITLE_MAX_LEN * 2)

    @field_validator("title")
    @classmethod
    def _clean_title(cls, value: str) -> str:
        """Trim, reject control characters, and require 1 to 120 characters."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("title must not be empty")
        if len(cleaned) > CONVERSATION_TITLE_MAX_LEN:
            raise ValueError(f"title must be at most {CONVERSATION_TITLE_MAX_LEN} characters")
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
            raise ValueError("title must not contain control characters")
        return cleaned


class ConversationRenameResponse(BaseModel):
    """The conversation's id and its new title."""

    id: UUID
    title: str


class MessageResponse(BaseModel):
    """Persisted conversation message with sanitized citations."""

    id: UUID
    role: str
    content: str
    citations: list[CitationResponse] = Field(default_factory=list)
    prompt_version: str | None = None
    refusal: bool = False
    refusal_reason: RefusalReason | None = None
    created_at: datetime


class ConversationDetailResponse(BaseModel):
    """Conversation metadata and ordered message history."""

    id: UUID
    hub_id: UUID
    title: str | None = None
    created_at: datetime
    updated_at: datetime
    messages: list[MessageResponse]


class FeedbackRequest(BaseModel):
    """Request body for POST /v1/feedback."""

    model_config = ConfigDict(extra="forbid")

    message_id: UUID
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=1000)


class FeedbackResponse(BaseModel):
    """Stored feedback confirmation."""

    message_id: UUID
    rating: Literal["up", "down"]
    comment: str | None = None
