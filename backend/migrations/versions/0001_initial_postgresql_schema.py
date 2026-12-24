"""Initial PostgreSQL schema for IntentFit (batches, tickets, reviews, config history).

Revision ID: 0001_initial_pg
Revises: None
Create Date: 2026-12-24
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial_pg"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "batches",
        sa.Column("batch_id", sa.String(length=36), primary_key=True, nullable=False),
        sa.Column("source_filename", sa.String(length=255), nullable=False),
        sa.Column("file_format", sa.String(length=16), nullable=False),
        sa.Column("total_rows", sa.Integer(), nullable=False),
        sa.Column("processed_rows", sa.Integer(), nullable=False),
        sa.Column("failed_rows", sa.Integer(), nullable=False),
        sa.Column("policy_id", sa.String(length=64), nullable=False),
        sa.Column("high_risk_protection_enabled", sa.Boolean(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("batch_metadata", postgresql.JSONB(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("file_format IN ('csv', 'json')", name="ck_batches_file_format"),
        sa.CheckConstraint(
            "status IN ('processing', 'completed', 'failed')", name="ck_batches_status"
        ),
        sa.CheckConstraint("total_rows >= 0", name="ck_batches_total_rows"),
        sa.CheckConstraint("processed_rows >= 0", name="ck_batches_processed_rows"),
        sa.CheckConstraint("failed_rows >= 0", name="ck_batches_failed_rows"),
    )
    op.create_index("idx_batches_created_at", "batches", ["created_at"])

    op.create_table(
        "tickets",
        sa.Column("ticket_id", sa.String(length=36), primary_key=True, nullable=False),
        sa.Column(
            "batch_id",
            sa.String(length=36),
            sa.ForeignKey("batches.batch_id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("source", sa.String(length=32), nullable=False),
        sa.Column("text_sha256", sa.String(length=64), nullable=False),
        sa.Column("text_char_count", sa.Integer(), nullable=False),
        sa.Column("text_word_count", sa.Integer(), nullable=False),
        sa.Column("stored_text", sa.Text(), nullable=True),
        sa.Column("predicted_intent", sa.String(length=128), nullable=False),
        sa.Column("support_team", sa.String(length=64), nullable=False),
        sa.Column("risk_tier", sa.String(length=16), nullable=False),
        sa.Column("routing_action", sa.String(length=32), nullable=False),
        sa.Column("reason_code", sa.String(length=64), nullable=False),
        sa.Column("explanation", sa.Text(), nullable=False),
        sa.Column("requires_human_review", sa.Boolean(), nullable=False),
        sa.Column("calibrated_confidence", sa.Float(), nullable=False),
        sa.Column("top1_top2_margin", sa.Float(), nullable=False),
        sa.Column("normalized_entropy", sa.Float(), nullable=False),
        sa.Column("energy", sa.Float(), nullable=False),
        sa.Column("uncertainty_signals", postgresql.JSONB(), nullable=False),
        sa.Column("prediction_metadata", postgresql.JSONB(), nullable=False),
        sa.Column("policy_id", sa.String(length=64), nullable=False),
        sa.Column("policy_mode", sa.String(length=32), nullable=False),
        sa.Column("high_risk_protection_enabled", sa.Boolean(), nullable=False),
        sa.Column("model_id", sa.String(length=64), nullable=False),
        sa.Column("temperature", sa.Float(), nullable=False),
        sa.Column("latency_ms", sa.Float(), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("final_intent", sa.String(length=128), nullable=True),
        sa.Column("final_team", sa.String(length=64), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("source IN ('live_triage', 'batch')", name="ck_tickets_source"),
        sa.CheckConstraint("risk_tier IN ('low', 'medium', 'high')", name="ck_tickets_risk_tier"),
        sa.CheckConstraint(
            "routing_action IN ("
            "'auto_handle', 'clarify_with_top_k', 'human_escalate', 'suspected_oos_review'"
            ")",
            name="ck_tickets_routing_action",
        ),
        sa.CheckConstraint(
            "status IN ("
            "'auto_handled', 'pending_clarification', 'pending_human_review', "
            "'pending_oos_review', 'confirmed', 'corrected', 'reassigned', 'resolved'"
            ")",
            name="ck_tickets_status",
        ),
        sa.CheckConstraint(
            "calibrated_confidence >= 0.0 AND calibrated_confidence <= 1.0",
            name="ck_tickets_confidence_range",
        ),
        sa.CheckConstraint(
            "top1_top2_margin >= 0.0 AND top1_top2_margin <= 1.0",
            name="ck_tickets_margin_range",
        ),
        sa.CheckConstraint("text_char_count >= 0", name="ck_tickets_char_count"),
        sa.CheckConstraint("text_word_count >= 0", name="ck_tickets_word_count"),
    )
    op.create_index("idx_tickets_status_created", "tickets", ["status", "created_at"])
    op.create_index("idx_tickets_batch_id", "tickets", ["batch_id"])
    op.create_index("idx_tickets_routing_action", "tickets", ["routing_action"])
    op.create_index("idx_tickets_support_team", "tickets", ["support_team"])
    op.create_index("idx_tickets_risk_tier", "tickets", ["risk_tier"])
    op.create_index("idx_tickets_text_sha256", "tickets", ["text_sha256"])

    op.create_table(
        "ticket_reviews",
        sa.Column("review_id", sa.String(length=36), primary_key=True, nullable=False),
        sa.Column(
            "ticket_id",
            sa.String(length=36),
            sa.ForeignKey("tickets.ticket_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("decision", sa.String(length=32), nullable=False),
        sa.Column("previous_intent", sa.String(length=128), nullable=True),
        sa.Column("new_intent", sa.String(length=128), nullable=True),
        sa.Column("previous_team", sa.String(length=64), nullable=True),
        sa.Column("new_team", sa.String(length=64), nullable=True),
        sa.Column("reviewer_note", sa.String(length=500), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "decision IN ('confirm', 'correct', 'reassign', 'resolve')",
            name="ck_ticket_reviews_decision",
        ),
    )
    op.create_index(
        "idx_ticket_reviews_ticket_created", "ticket_reviews", ["ticket_id", "created_at"]
    )

    op.create_table(
        "routing_config_history",
        sa.Column("change_id", sa.String(length=36), primary_key=True, nullable=False),
        sa.Column("mode", sa.String(length=32), nullable=False),
        sa.Column("policy_id", sa.String(length=64), nullable=False),
        sa.Column("high_risk_protection_enabled", sa.Boolean(), nullable=False),
        sa.Column("effective_thresholds", postgresql.JSONB(), nullable=False),
        sa.Column("applied_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "mode IN ('efficiency', 'balanced', 'strict')",
            name="ck_routing_config_mode",
        ),
    )
    op.create_index("idx_routing_config_applied_at", "routing_config_history", ["applied_at"])


def downgrade() -> None:
    op.drop_index("idx_routing_config_applied_at", table_name="routing_config_history")
    op.drop_table("routing_config_history")
    op.drop_index("idx_ticket_reviews_ticket_created", table_name="ticket_reviews")
    op.drop_table("ticket_reviews")
    op.drop_index("idx_tickets_text_sha256", table_name="tickets")
    op.drop_index("idx_tickets_risk_tier", table_name="tickets")
    op.drop_index("idx_tickets_support_team", table_name="tickets")
    op.drop_index("idx_tickets_routing_action", table_name="tickets")
    op.drop_index("idx_tickets_batch_id", table_name="tickets")
    op.drop_index("idx_tickets_status_created", table_name="tickets")
    op.drop_table("tickets")
    op.drop_index("idx_batches_created_at", table_name="batches")
    op.drop_table("batches")
