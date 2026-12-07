"""SQLAlchemy 2.0 ORM models for PostgreSQL knowledge repository."""

from datetime import datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Computed,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy import (
    text as sa_text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from kb.config import get_settings

# Column widths for values that come from documents and so can be arbitrarily long. Code that
# stores them clips to these lengths (audit M3); source_uri is an identity and is rejected instead.
TITLE_MAX_LEN = 512
SECTION_MAX_LEN = 512
SOURCE_URI_MAX_LEN = 1024


class Base(DeclarativeBase):
    """Base class for all database models."""

    pass


class HubModel(Base):
    """Knowledge hub entity representing an isolated context or project."""

    __tablename__ = "hubs"
    __table_args__ = (UniqueConstraint("org_id", "name", name="uq_hubs_org_name"),)

    id: Mapped[UUID] = mapped_column(primary_key=True, server_default=sa_text("gen_random_uuid()"))
    org_id: Mapped[UUID] = mapped_column(nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=sa_text("now()"), nullable=False
    )

    documents: Mapped[list["DocumentModel"]] = relationship(
        "DocumentModel",
        secondary="hub_documents",
        back_populates="hubs",
    )
    conversations: Mapped[list["ConversationModel"]] = relationship(
        "ConversationModel",
        back_populates="hub",
        cascade="all, delete-orphan",
    )


class UserModel(Base):
    """Sign-in bookkeeping (audit H1). Never read for authorization: identity comes from the JWT."""

    __tablename__ = "users"
    __table_args__ = (Index("ix_users_org_id", "org_id"),)

    user_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    org_id: Mapped[UUID] = mapped_column(nullable=False)
    is_guest: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=sa_text("false")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=sa_text("now()"), nullable=False
    )
    last_sign_in_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=sa_text("now()"), nullable=False
    )


class OnlineEvalScoreModel(Base):
    """Faithfulness score of a sampled live answer (D-136). Scores and IDs only, never text."""

    __tablename__ = "online_eval_scores"
    __table_args__ = (
        CheckConstraint(
            "status IN ('ok', 'judge_failure', 'skipped')", name="ck_online_eval_scores_status"
        ),
        UniqueConstraint("request_id", "metric", name="uq_online_eval_scores_request_metric"),
        Index("ix_online_eval_scores_created_at", "created_at"),
        Index("ix_online_eval_scores_prompt", "prompt_name", "prompt_version", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, server_default=sa_text("gen_random_uuid()"))
    request_id: Mapped[str] = mapped_column(String(128), nullable=False)
    message_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("messages.id", ondelete="SET NULL"), nullable=True
    )
    hub_id: Mapped[UUID] = mapped_column(nullable=False)
    metric: Mapped[str] = mapped_column(String(64), nullable=False)
    score: Mapped[Decimal | None] = mapped_column(Numeric, nullable=True)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    judge_model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    judge_prompt_version: Mapped[str | None] = mapped_column(String(32), nullable=True)
    prompt_name: Mapped[str] = mapped_column(String(64), nullable=False)
    prompt_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=sa_text("now()"), nullable=False
    )


class CorpusEpochModel(Base):
    """Per-org counter that rises with every change to what a user may see or read (D-152).

    The answer cache key carries it, so a document, ACL, scope, hub-link or chunk change makes
    every earlier cached answer of that org unreachable. It is bumped in the same transaction as
    the change (``kb.db.epoch.bump_epoch``), so a rollback leaves it alone.
    """

    __tablename__ = "corpus_epochs"

    org_id: Mapped[UUID] = mapped_column(primary_key=True)
    epoch: Mapped[int] = mapped_column(
        BigInteger, nullable=False, default=0, server_default=sa_text("0")
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=sa_text("now()"), nullable=False
    )


class DocumentModel(Base):
    """Document metadata, versioning, status, and hub scope."""

    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint("status IN ('active', 'superseded', 'failed')", name="ck_documents_status"),
        CheckConstraint("scope IN ('hub', 'global')", name="ck_documents_scope"),
        UniqueConstraint("org_id", "source_uri", "version", name="uq_documents_org_source_version"),
        Index(
            "ix_documents_active_source",
            "org_id",
            "source_uri",
            unique=True,
            postgresql_where=sa_text("status = 'active'"),
        ),
        Index("ix_documents_org_status_scope", "org_id", "status", "scope"),
        Index("ix_documents_acl_tags", "acl_tags", postgresql_using="gin"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, server_default=sa_text("gen_random_uuid()"))
    org_id: Mapped[UUID] = mapped_column(nullable=False)
    source_uri: Mapped[str] = mapped_column(String(SOURCE_URI_MAX_LEN), nullable=False)
    title: Mapped[str] = mapped_column(String(TITLE_MAX_LEN), nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="active")
    failure_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Partial PDF ingest (audit M6): NULL means unknown; partial when the two differ.
    pages_total: Mapped[int | None] = mapped_column(Integer, nullable=True)
    pages_ingested: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Size of the uploaded file, for the per-org upload quota (D-154). NULL on rows written
    # before migration 008 and on failed attempts; the quota counts those as 0.
    size_bytes: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    scope: Mapped[str] = mapped_column(String(32), nullable=False, default="hub")
    owner_hub_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("hubs.id", ondelete="SET NULL"),
        nullable=True,
    )
    acl_tags: Mapped[list[str]] = mapped_column(
        ARRAY(String),
        nullable=False,
        server_default=sa_text("'{}'"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=sa_text("now()"), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=sa_text("now()"),
        onupdate=sa_text("now()"),
        nullable=False,
    )

    hubs: Mapped[list[HubModel]] = relationship(
        "HubModel",
        secondary="hub_documents",
        back_populates="documents",
    )
    chunks: Mapped[list["ChunkModel"]] = relationship(
        "ChunkModel",
        back_populates="document",
        cascade="all, delete-orphan",
    )


class HubDocumentModel(Base):
    """Many-to-many junction between hubs and documents."""

    __tablename__ = "hub_documents"
    __table_args__ = (Index("ix_hub_documents_document_id", "document_id"),)

    hub_id: Mapped[UUID] = mapped_column(
        ForeignKey("hubs.id", ondelete="CASCADE"),
        primary_key=True,
    )
    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"),
        primary_key=True,
    )


# Read embedding dimension dynamically from Settings (fallback to 768 if unconfigured)
try:
    _EMBEDDING_DIM = get_settings().EMBEDDING_DIM or 768
except Exception:
    _EMBEDDING_DIM = 768


class ChunkModel(Base):
    """Text chunk with embedding vector, full-text tsvector, and provenance."""

    __tablename__ = "chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "ordinal", name="uq_chunks_document_ordinal"),
        Index(
            "ix_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        Index("ix_chunks_tsv", "tsv", postgresql_using="gin"),
        Index("ix_chunks_document_active", "document_id", "is_active"),
        Index("ix_chunks_content_hash", "content_hash"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, server_default=sa_text("gen_random_uuid()"))
    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    parent_chunk_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("chunks.id", ondelete="SET NULL"),
        nullable=True,
    )
    text: Mapped[str] = mapped_column(Text, nullable=False)
    page: Mapped[int | None] = mapped_column(Integer, nullable=True)
    section: Mapped[str | None] = mapped_column(String(SECTION_MAX_LEN), nullable=True)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        nullable=False,
        server_default=sa_text("'{}'::jsonb"),
    )
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    embedding: Mapped[list[float]] = mapped_column(
        Vector(_EMBEDDING_DIM),
        nullable=False,
    )
    tsv: Mapped[Any] = mapped_column(
        TSVECTOR,
        Computed("to_tsvector('english', text)", persisted=True),
        nullable=False,
    )

    document: Mapped[DocumentModel] = relationship("DocumentModel", back_populates="chunks")


class ConversationModel(Base):
    """Conversation history grouping user and assistant interaction turns."""

    __tablename__ = "conversations"

    id: Mapped[UUID] = mapped_column(primary_key=True, server_default=sa_text("gen_random_uuid()"))
    hub_id: Mapped[UUID] = mapped_column(ForeignKey("hubs.id", ondelete="CASCADE"), nullable=False)
    user_id: Mapped[str] = mapped_column(String(255), nullable=False)
    title: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=sa_text("now()"), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=sa_text("now()"), nullable=False
    )

    hub: Mapped[HubModel] = relationship("HubModel", back_populates="conversations")
    messages: Mapped[list["MessageModel"]] = relationship(
        "MessageModel",
        back_populates="conversation",
        cascade="all, delete-orphan",
    )


class MessageModel(Base):
    """Single message in a conversation thread with citations and trace metadata."""

    __tablename__ = "messages"
    __table_args__ = (
        CheckConstraint("role IN ('user', 'assistant', 'system')", name="ck_messages_role"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, server_default=sa_text("gen_random_uuid()"))
    conversation_id: Mapped[UUID] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    role: Mapped[str] = mapped_column(String(32), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    citations: Mapped[dict[str, Any] | list[Any] | None] = mapped_column(JSONB, nullable=True)
    prompt_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    trace_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    meta: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        server_default=sa_text("'{}'::jsonb"),
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=sa_text("now()"), nullable=False
    )

    conversation: Mapped[ConversationModel] = relationship(
        "ConversationModel",
        back_populates="messages",
    )
    feedback: Mapped[list["FeedbackModel"]] = relationship(
        "FeedbackModel",
        back_populates="message",
        cascade="all, delete-orphan",
    )


class FeedbackModel(Base):
    """User feedback rating and optional commentary for a generated response."""

    __tablename__ = "feedback"
    __table_args__ = (
        CheckConstraint("rating IN (-1, 1)", name="ck_feedback_rating"),
        UniqueConstraint("message_id", "user_id", name="uq_feedback_message_user"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, server_default=sa_text("gen_random_uuid()"))
    message_id: Mapped[UUID] = mapped_column(
        ForeignKey("messages.id", ondelete="CASCADE"),
        nullable=False,
    )
    user_id: Mapped[str] = mapped_column(String(255), nullable=False)
    rating: Mapped[int] = mapped_column(Integer, nullable=False)
    comment: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=sa_text("now()"), nullable=False
    )

    message: Mapped[MessageModel] = relationship("MessageModel", back_populates="feedback")
