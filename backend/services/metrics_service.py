"""Strictly PostgreSQL-backed operational overview metric aggregations."""

from __future__ import annotations

import numpy as np
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from backend.models import Ticket, TicketReview
from backend.repository import PENDING_REVIEW_STATUSES
from backend.routers.triage import _ticket_to_response
from backend.schemas import (
    HumanFeedbackMetricsSchema,
    LatencyStatsSchema,
    OverviewResponse,
)


def compute_operational_overview(
    session: Session,
    *,
    active_policy_id: str | None,
    active_policy_mode: str | None,
    high_risk_protection_enabled: bool,
) -> OverviewResponse:
    """Compute real operational stats from PostgreSQL (zero fabricated metrics)."""
    total_tickets = int(session.execute(select(func.count(Ticket.ticket_id))).scalar_one())

    by_action_default = {
        "auto_handle": 0,
        "clarify_with_top_k": 0,
        "human_escalate": 0,
        "suspected_oos_review": 0,
    }
    by_risk_default = {"low": 0, "medium": 0, "high": 0}
    by_team: dict[str, int] = {}
    by_status: dict[str, int] = {}

    if total_tickets > 0:
        for act, cnt in session.execute(
            select(Ticket.routing_action, func.count(Ticket.ticket_id)).group_by(
                Ticket.routing_action
            )
        ).all():
            by_action_default[str(act)] = int(cnt)

        for risk, cnt in session.execute(
            select(Ticket.risk_tier, func.count(Ticket.ticket_id)).group_by(Ticket.risk_tier)
        ).all():
            by_risk_default[str(risk)] = int(cnt)

        effective_team = func.coalesce(Ticket.final_team, Ticket.support_team)
        for team, cnt in session.execute(
            select(effective_team, func.count(Ticket.ticket_id)).group_by(effective_team)
        ).all():
            by_team[str(team)] = int(cnt)

        for st, cnt in session.execute(
            select(Ticket.status, func.count(Ticket.ticket_id)).group_by(Ticket.status)
        ).all():
            by_status[str(st)] = int(cnt)

    auto_handled_count = by_action_default["auto_handle"]
    pending_human_reviews = sum(by_status.get(s, 0) for s in PENDING_REVIEW_STATUSES)
    suspected_oos_pending = by_status.get("pending_oos_review", 0)
    resolved_count = by_status.get("resolved", 0)
    auto_routing_rate = round(auto_handled_count / total_tickets, 4) if total_tickets > 0 else None

    latencies = [
        float(val)
        for val in session.scalars(select(Ticket.latency_ms).where(Ticket.latency_ms.is_not(None)))
    ]
    if latencies:
        arr = np.asarray(latencies, dtype=np.float64)
        latency_stats = LatencyStatsSchema(
            sample_count=len(latencies),
            mean_ms=round(float(arr.mean()), 2),
            p50_ms=round(float(np.percentile(arr, 50)), 2),
            p95_ms=round(float(np.percentile(arr, 95)), 2),
        )
    else:
        latency_stats = LatencyStatsSchema(sample_count=0)

    # Operational accuracy strictly from verified human confirm/correct reviews.
    eval_rows = session.execute(
        select(TicketReview.ticket_id, TicketReview.decision)
        .where(TicketReview.decision.in_(("confirm", "correct")))
        .order_by(TicketReview.created_at.asc())
    ).all()
    if eval_rows:
        # Use latest confirm/correct outcome per ticket for exact accuracy.
        latest_by_ticket: dict[str, str] = {str(tid): str(dec) for tid, dec in eval_rows}
        confirmed_cnt = sum(1 for d in latest_by_ticket.values() if d == "confirm")
        corrected_cnt = sum(1 for d in latest_by_ticket.values() if d == "correct")
        evaluated_cnt = len(latest_by_ticket)
        feedback = HumanFeedbackMetricsSchema(
            evaluated_count=evaluated_cnt,
            confirmed_count=confirmed_cnt,
            corrected_count=corrected_cnt,
            human_correction_rate=round(corrected_cnt / evaluated_cnt, 4),
            verified_operational_accuracy=round(confirmed_cnt / evaluated_cnt, 4),
        )
    else:
        feedback = HumanFeedbackMetricsSchema(
            evaluated_count=0,
            confirmed_count=0,
            corrected_count=0,
        )

    recent_tickets = list(
        session.scalars(select(Ticket).order_by(desc(Ticket.created_at)).limit(10)).all()
    )

    return OverviewResponse(
        active_policy_id=active_policy_id,
        active_policy_mode=active_policy_mode,
        high_risk_protection_enabled=high_risk_protection_enabled,
        total_tickets=total_tickets,
        auto_handled_count=auto_handled_count,
        auto_routing_rate=auto_routing_rate,
        pending_human_reviews=pending_human_reviews,
        suspected_oos_pending=suspected_oos_pending,
        resolved_count=resolved_count,
        by_routing_action=by_action_default,
        by_support_team=by_team,
        by_risk_tier=by_risk_default,
        by_status=by_status,
        latency_ms=latency_stats,
        human_feedback=feedback,
        recent_activity=[_ticket_to_response(t) for t in recent_tickets],
    )
