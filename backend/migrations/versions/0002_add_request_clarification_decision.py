"""Allow 'request_clarification' decision in ticket_reviews check constraint.

Revision ID: 0002_clarify_decision
Revises: 0001_initial_pg
Create Date: 2026-12-24
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0002_clarify_decision"
down_revision: str | Sequence[str] | None = "0001_initial_pg"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.drop_constraint("ck_ticket_reviews_decision", "ticket_reviews", type_="check")
    op.create_check_constraint(
        "ck_ticket_reviews_decision",
        "ticket_reviews",
        "decision IN ('confirm', 'correct', 'reassign', 'request_clarification', 'resolve')",
    )


def downgrade() -> None:
    op.drop_constraint("ck_ticket_reviews_decision", "ticket_reviews", type_="check")
    op.create_check_constraint(
        "ck_ticket_reviews_decision",
        "ticket_reviews",
        "decision IN ('confirm', 'correct', 'reassign', 'resolve')",
    )
