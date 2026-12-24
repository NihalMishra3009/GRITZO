"""Parameterized SQLAlchemy 2.0 repository and ticket lifecycle helpers."""

from __future__ import annotations

from typing import Any

from sqlalchemy import asc, case, desc, func, select
from sqlalchemy.orm import Session

from backend.models import Batch, RoutingConfigHistory, Ticket, TicketReview, utc_now
from backend.privacy import extract_text_metadata, prepare_stored_text

PENDING_REVIEW_STATUSES: tuple[str, ...] = (
    "pending_clarification",
    "pending_human_review",
    "pending_oos_review",
)

ACTION_TO_INITIAL_STATUS: dict[str, str] = {
    "auto_handle": "auto_handled",
    "clarify_with_top_k": "pending_clarification",
    "human_escalate": "pending_human_review",
    "suspected_oos_review": "pending_oos_review",
}

ALLOWED_STATUS_TRANSITIONS: dict[str, frozenset[str]] = {
    "auto_handled": frozenset(
        {"confirmed", "corrected", "reassigned", "pending_clarification", "resolved"}
    ),
    "pending_clarification": frozenset({"confirmed", "corrected", "reassigned", "resolved"}),
    "pending_human_review": frozenset(
        {"confirmed", "corrected", "reassigned", "pending_clarification", "resolved"}
    ),
    "pending_oos_review": frozenset(
        {"corrected", "reassigned", "pending_clarification", "resolved"}
    ),
    "confirmed": frozenset({"resolved"}),
    "corrected": frozenset({"resolved"}),
    "reassigned": frozenset({"resolved"}),
    "resolved": frozenset(),
}


def initial_status_for_action(routing_action: str) -> str:
    """Map a routing action to its initial ticket lifecycle status."""
    if routing_action not in ACTION_TO_INITIAL_STATUS:
        raise ValueError(f"Unsupported routing_action '{routing_action}'.")
    return ACTION_TO_INITIAL_STATUS[routing_action]


def validate_status_transition(current_status: str, next_status: str) -> None:
    """Raise ``ValueError`` if ``current_status -> next_status`` is invalid."""
    allowed = ALLOWED_STATUS_TRANSITIONS.get(current_status, frozenset())
    if next_status not in allowed:
        raise ValueError(
            f"Invalid ticket status transition: '{current_status}' -> '{next_status}'."
        )


def create_ticket_from_inference(
    session: Session,
    *,
    raw_text: str,
    prediction: dict[str, Any],
    policy_mode: str,
    high_risk_protection_enabled: bool,
    effective_thresholds: dict[str, Any],
    store_raw_text: bool,
    source: str = "live_triage",
    batch_id: str | None = None,
) -> Ticket:
    """Persist a successful inference decision inside the caller's transaction."""
    meta = extract_text_metadata(raw_text)
    action = str(prediction["action"])
    status = initial_status_for_action(action)
    now = utc_now()

    uncertainty_signals = {
        "msp_uncertainty": round(1.0 - float(prediction["calibrated_confidence"]), 4),
        "margin_uncertainty": round(1.0 - float(prediction["top1_top2_margin"]), 4),
        "normalized_entropy": float(prediction["normalized_entropy"]),
        "energy": float(prediction["energy"]),
    }
    prediction_metadata = {
        "top_k_candidates": prediction["top_k_candidates"],
        "limitation_note": prediction["limitation_note"],
        "effective_thresholds": effective_thresholds,
    }

    ticket = Ticket(
        batch_id=batch_id,
        source=source,
        text_sha256=meta.text_sha256,
        text_char_count=meta.char_count,
        text_word_count=meta.word_count,
        stored_text=prepare_stored_text(raw_text, store_raw_text=store_raw_text),
        predicted_intent=str(prediction["predicted_intent"]),
        support_team=str(prediction["support_team"]),
        risk_tier=str(prediction["risk_tier"]),
        routing_action=action,
        reason_code=str(prediction["reason_code"]),
        explanation=str(prediction["explanation"]),
        requires_human_review=bool(prediction["requires_human_review"]),
        calibrated_confidence=float(prediction["calibrated_confidence"]),
        top1_top2_margin=float(prediction["top1_top2_margin"]),
        normalized_entropy=float(prediction["normalized_entropy"]),
        energy=float(prediction["energy"]),
        uncertainty_signals=uncertainty_signals,
        prediction_metadata=prediction_metadata,
        policy_id=str(prediction["policy_id"]),
        policy_mode=policy_mode,
        high_risk_protection_enabled=high_risk_protection_enabled,
        model_id=str(prediction["model_id"]),
        temperature=float(prediction["temperature"]),
        latency_ms=float(prediction["latency_ms"]) if "latency_ms" in prediction else None,
        status=status,
        created_at=now,
        updated_at=now,
    )
    session.add(ticket)
    session.flush()
    return ticket


def get_ticket_by_id(session: Session, ticket_id: str) -> Ticket | None:
    """Fetch a ticket by primary key."""
    return session.get(Ticket, ticket_id)


def transition_ticket_status(
    session: Session,
    *,
    ticket: Ticket,
    decision: str,
    new_intent: str | None = None,
    new_team: str | None = None,
    reviewer_note: str | None = None,
) -> TicketReview:
    """Validate and persist a lifecycle review transition on ``ticket``."""
    decision_to_status = {
        "confirm": "confirmed",
        "correct": "corrected",
        "reassign": "reassigned",
        "request_clarification": "pending_clarification",
        "resolve": "resolved",
    }
    if decision not in decision_to_status:
        raise ValueError(f"Unsupported review decision '{decision}'.")
    next_status = decision_to_status[decision]
    validate_status_transition(ticket.status, next_status)

    prev_intent = ticket.final_intent or ticket.predicted_intent
    prev_team = ticket.final_team or ticket.support_team

    if decision == "confirm":
        ticket.final_intent = prev_intent
        ticket.final_team = prev_team
    elif decision == "correct":
        if not new_intent:
            raise ValueError("new_intent is required for 'correct' decision.")
        ticket.final_intent = new_intent
        ticket.final_team = new_team or prev_team
    elif decision == "reassign":
        if not new_team:
            raise ValueError("new_team is required for 'reassign' decision.")
        ticket.final_intent = prev_intent
        ticket.final_team = new_team
    elif decision == "request_clarification":
        ticket.requires_human_review = True
    elif decision == "resolve":
        ticket.final_intent = ticket.final_intent or ticket.predicted_intent
        ticket.final_team = ticket.final_team or ticket.support_team

    ticket.status = next_status
    ticket.updated_at = utc_now()

    review = TicketReview(
        ticket_id=ticket.ticket_id,
        decision=decision,
        previous_intent=prev_intent,
        new_intent=ticket.final_intent,
        previous_team=prev_team,
        new_team=ticket.final_team,
        reviewer_note=reviewer_note[:500] if reviewer_note else None,
        created_at=utc_now(),
    )
    session.add(review)
    session.flush()
    return review


def record_config_change(
    session: Session,
    *,
    mode: str,
    policy_id: str,
    high_risk_protection_enabled: bool,
    effective_thresholds: dict[str, Any],
) -> RoutingConfigHistory:
    """Append an audit row for an applied routing policy configuration."""
    row = RoutingConfigHistory(
        mode=mode,
        policy_id=policy_id,
        high_risk_protection_enabled=high_risk_protection_enabled,
        effective_thresholds=effective_thresholds,
        applied_at=utc_now(),
    )
    session.add(row)
    session.flush()
    return row


def list_tickets(
    session: Session,
    *,
    statuses: tuple[str, ...] | None = None,
    support_team: str | None = None,
    risk_tier: str | None = None,
    routing_action: str | None = None,
    batch_id: str | None = None,
    sort_by: str = "created_at",
    sort_order: str = "desc",
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[Ticket], int]:
    """Query tickets with parameterized filters, allow-listed sorting, and paging."""
    filters = []
    if statuses:
        filters.append(Ticket.status.in_(statuses))
    if support_team:
        filters.append(func.coalesce(Ticket.final_team, Ticket.support_team) == support_team)
    if risk_tier:
        filters.append(Ticket.risk_tier == risk_tier)
    if routing_action:
        filters.append(Ticket.routing_action == routing_action)
    if batch_id:
        filters.append(Ticket.batch_id == batch_id)

    risk_rank = case(
        (Ticket.risk_tier == "high", 3),
        (Ticket.risk_tier == "medium", 2),
        else_=1,
    )
    sort_map = {
        "created_at": Ticket.created_at,
        "calibrated_confidence": Ticket.calibrated_confidence,
        "risk_tier": risk_rank,
    }
    col = sort_map.get(sort_by, Ticket.created_at)
    order_expr = asc(col) if sort_order == "asc" else desc(col)

    count_stmt = select(func.count(Ticket.ticket_id)).where(*filters)
    total = int(session.execute(count_stmt).scalar_one())

    stmt = (
        select(Ticket)
        .where(*filters)
        .order_by(order_expr, desc(Ticket.ticket_id))
        .limit(limit)
        .offset(offset)
    )
    items = list(session.scalars(stmt).all())
    return items, total


def list_reviews_for_ticket(session: Session, ticket_id: str) -> list[TicketReview]:
    """Return chronological review history (newest first) for one ticket."""
    stmt = (
        select(TicketReview)
        .where(TicketReview.ticket_id == ticket_id)
        .order_by(desc(TicketReview.created_at))
    )
    return list(session.scalars(stmt).all())


def get_batch_by_id(session: Session, batch_id: str) -> Batch | None:
    """Fetch batch metadata row by UUID."""
    return session.get(Batch, batch_id)


def list_batches(session: Session, *, limit: int = 50, offset: int = 0) -> tuple[list[Batch], int]:
    """List recent batches newest first with total count."""
    total = int(session.execute(select(func.count(Batch.batch_id))).scalar_one())
    stmt = select(Batch).order_by(desc(Batch.created_at)).limit(limit).offset(offset)
    return list(session.scalars(stmt).all()), total


def get_latest_config_change(session: Session) -> RoutingConfigHistory | None:
    """Fetch the most recently persisted routing configuration row."""
    stmt = select(RoutingConfigHistory).order_by(desc(RoutingConfigHistory.applied_at)).limit(1)
    return session.scalars(stmt).first()


def list_config_history(session: Session, *, limit: int = 20) -> list[RoutingConfigHistory]:
    """Return recent routing policy configuration change history."""
    stmt = select(RoutingConfigHistory).order_by(desc(RoutingConfigHistory.applied_at)).limit(limit)
    return list(session.scalars(stmt).all())
