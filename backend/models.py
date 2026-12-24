"""SQLAlchemy 2.0 ORM models for IntentFit PostgreSQL persistence."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(UTC)


def new_uuid() -> str:
    """Return a string UUIDv4 primary key."""
    return str(uuid4())


class Base(DeclarativeBase):
    """Shared SQLAlchemy declarative base."""


class Batch(Base):
    """Batch intake metadata and processing outcome."""

    __tablename__ = "batches"
    __table_args__ = (
        CheckConstraint("file_format IN ('csv', 'json')", name="ck_batches_file_format"),
        CheckConstraint(
            "status IN ('processing', 'completed', 'failed')",
            name="ck_batches_status",
        ),
        CheckConstraint("total_rows >= 0", name="ck_batches_total_rows"),
        CheckConstraint("processed_rows >= 0", name="ck_batches_processed_rows"),
        CheckConstraint("failed_rows >= 0", name="ck_batches_failed_rows"),
        Index("idx_batches_created_at", "created_at"),
    )

    batch_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    source_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_format: Mapped[str] = mapped_column(String(16), nullable=False)
    total_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    processed_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    failed_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    policy_id: Mapped[str] = mapped_column(String(64), nullable=False)
    high_risk_protection_enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="processing")
    batch_metadata: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now
    )

    tickets: Mapped[list[Ticket]] = relationship(back_populates="batch")


class Ticket(Base):
    """Persisted routing decision and lifecycle state for one support query."""

    __tablename__ = "tickets"
    __table_args__ = (
        CheckConstraint("source IN ('live_triage', 'batch')", name="ck_tickets_source"),
        CheckConstraint("risk_tier IN ('low', 'medium', 'high')", name="ck_tickets_risk_tier"),
        CheckConstraint(
            "routing_action IN ("
            "'auto_handle', 'clarify_with_top_k', 'human_escalate', 'suspected_oos_review'"
            ")",
            name="ck_tickets_routing_action",
        ),
        CheckConstraint(
            "status IN ("
            "'auto_handled', 'pending_clarification', 'pending_human_review', "
            "'pending_oos_review', 'confirmed', 'corrected', 'reassigned', 'resolved'"
            ")",
            name="ck_tickets_status",
        ),
        CheckConstraint(
            "calibrated_confidence >= 0.0 AND calibrated_confidence <= 1.0",
            name="ck_tickets_confidence_range",
        ),
        CheckConstraint(
            "top1_top2_margin >= 0.0 AND top1_top2_margin <= 1.0",
            name="ck_tickets_margin_range",
        ),
        CheckConstraint("text_char_count >= 0", name="ck_tickets_char_count"),
        CheckConstraint("text_word_count >= 0", name="ck_tickets_word_count"),
        Index("idx_tickets_status_created", "status", "created_at"),
        Index("idx_tickets_batch_id", "batch_id"),
        Index("idx_tickets_routing_action", "routing_action"),
        Index("idx_tickets_support_team", "support_team"),
        Index("idx_tickets_risk_tier", "risk_tier"),
        Index("idx_tickets_text_sha256", "text_sha256"),
    )

    ticket_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    batch_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("batches.batch_id", ondelete="SET NULL"), nullable=True
    )
    source: Mapped[str] = mapped_column(String(32), nullable=False)
    text_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    text_char_count: Mapped[int] = mapped_column(Integer, nullable=False)
    text_word_count: Mapped[int] = mapped_column(Integer, nullable=False)
    # NULL by default unless INTENTFIT_STORE_RAW_TEXT=true (and PII-redacted when enabled).
    stored_text: Mapped[str | None] = mapped_column(Text, nullable=True)

    predicted_intent: Mapped[str] = mapped_column(String(128), nullable=False)
    support_team: Mapped[str] = mapped_column(String(64), nullable=False)
    risk_tier: Mapped[str] = mapped_column(String(16), nullable=False)
    routing_action: Mapped[str] = mapped_column(String(32), nullable=False)
    reason_code: Mapped[str] = mapped_column(String(64), nullable=False)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    requires_human_review: Mapped[bool] = mapped_column(Boolean, nullable=False)

    calibrated_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    top1_top2_margin: Mapped[float] = mapped_column(Float, nullable=False)
    normalized_entropy: Mapped[float] = mapped_column(Float, nullable=False)
    energy: Mapped[float] = mapped_column(Float, nullable=False)
    uncertainty_signals: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    prediction_metadata: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)

    policy_id: Mapped[str] = mapped_column(String(64), nullable=False)
    policy_mode: Mapped[str] = mapped_column(String(32), nullable=False)
    high_risk_protection_enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    model_id: Mapped[str] = mapped_column(String(64), nullable=False)
    temperature: Mapped[float] = mapped_column(Float, nullable=False)
    latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)

    status: Mapped[str] = mapped_column(String(32), nullable=False)
    final_intent: Mapped[str | None] = mapped_column(String(128), nullable=True)
    final_team: Mapped[str | None] = mapped_column(String(64), nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now
    )

    batch: Mapped[Batch | None] = relationship(back_populates="tickets")
    reviews: Mapped[list[TicketReview]] = relationship(
        back_populates="ticket",
        cascade="all, delete-orphan",
        order_by="TicketReview.created_at.desc()",
    )


class TicketReview(Base):
    """Human confirmation, correction, reassignment, or resolution audit record."""

    __tablename__ = "ticket_reviews"
    __table_args__ = (
        CheckConstraint(
            "decision IN ('confirm', 'correct', 'reassign', 'request_clarification', 'resolve')",
            name="ck_ticket_reviews_decision",
        ),
        Index("idx_ticket_reviews_ticket_created", "ticket_id", "created_at"),
    )

    review_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    ticket_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("tickets.ticket_id", ondelete="CASCADE"), nullable=False
    )
    decision: Mapped[str] = mapped_column(String(32), nullable=False)
    previous_intent: Mapped[str | None] = mapped_column(String(128), nullable=True)
    new_intent: Mapped[str | None] = mapped_column(String(128), nullable=True)
    previous_team: Mapped[str | None] = mapped_column(String(64), nullable=True)
    new_team: Mapped[str | None] = mapped_column(String(64), nullable=True)
    reviewer_note: Mapped[str | None] = mapped_column(String(500), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )

    ticket: Mapped[Ticket] = relationship(back_populates="reviews")


class RoutingConfigHistory(Base):
    """Audit log of active routing policy changes and effective thresholds."""

    __tablename__ = "routing_config_history"
    __table_args__ = (
        CheckConstraint(
            "mode IN ('efficiency', 'balanced', 'strict')",
            name="ck_routing_config_mode",
        ),
        Index("idx_routing_config_applied_at", "applied_at"),
    )

    change_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    mode: Mapped[str] = mapped_column(String(32), nullable=False)
    policy_id: Mapped[str] = mapped_column(String(64), nullable=False)
    high_risk_protection_enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    effective_thresholds: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict
    )
    applied_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )
