"""Human-in-the-loop review queue endpoints (Phase 6B.3)."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request, status
from sqlalchemy.exc import SQLAlchemyError

from backend.database import DatabaseManager
from backend.models import TicketReview
from backend.repository import (
    PENDING_REVIEW_STATUSES,
    get_ticket_by_id,
    list_reviews_for_ticket,
    list_tickets,
    transition_ticket_status,
)
from backend.routers.triage import _ticket_to_response
from backend.schemas import (
    ErrorResponse,
    QueueListResponse,
    ReviewActionResponse,
    ReviewRecordResponse,
    ReviewRequest,
    TicketDetailResponse,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from routing import load_support_team_map  # noqa: E402
from training.data import load_label_map  # noqa: E402

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/queue", tags=["review-queue"])


def _review_to_response(review: TicketReview) -> ReviewRecordResponse:
    return ReviewRecordResponse(
        review_id=review.review_id,
        ticket_id=review.ticket_id,
        decision=review.decision,  # type: ignore[arg-type]
        previous_intent=review.previous_intent,
        new_intent=review.new_intent,
        previous_team=review.previous_team,
        new_team=review.new_team,
        reviewer_note=review.reviewer_note,
        created_at=review.created_at,
    )


def _load_taxonomy(request: Request) -> tuple[set[str], set[str], dict[str, str]]:
    cfg = request.app.state.settings
    id2label, _ = load_label_map(cfg.data_dir / "splits" / "label_map.json")
    valid_intents = set(id2label.values())
    team_map = load_support_team_map(
        cfg.configs_dir / "support_team_map.json",
        expected_intents=valid_intents,
    )
    return valid_intents, set(team_map.team_descriptions.keys()), team_map.intent_to_team


@router.get(
    "",
    response_model=QueueListResponse,
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse}},
)
async def list_queue(
    request: Request,
    ticket_status: str | None = Query(default=None, alias="status"),
    team: str | None = Query(default=None),
    risk_tier: str | None = Query(default=None),
    action: str | None = Query(default=None),
    sort_by: str = Query(default="created_at"),
    sort_order: str = Query(default="desc"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> QueueListResponse:
    """List review queue tickets with filters, sorting, and pagination."""
    db: DatabaseManager = request.app.state.db
    statuses: tuple[str, ...] | None
    if ticket_status == "all":
        statuses = None
    elif ticket_status:
        statuses = (ticket_status,)
    else:
        statuses = PENDING_REVIEW_STATUSES

    try:
        with db.session_scope() as session:
            rows, total = list_tickets(
                session,
                statuses=statuses,
                support_team=team,
                risk_tier=risk_tier,
                routing_action=action,
                sort_by=sort_by,
                sort_order=sort_order,
                limit=limit,
                offset=offset,
            )
            return QueueListResponse(
                items=[_ticket_to_response(t) for t in rows],
                total=total,
                limit=limit,
                offset=offset,
            )
    except (SQLAlchemyError, RuntimeError) as exc:
        logger.error("Failed to list review queue: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable; review queue could not be retrieved.",
        ) from exc


@router.get(
    "/{ticket_id}",
    response_model=TicketDetailResponse,
    responses={
        status.HTTP_404_NOT_FOUND: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
)
async def get_queue_ticket(ticket_id: str, request: Request) -> TicketDetailResponse:
    """Fetch a ticket together with its human review audit history."""
    db: DatabaseManager = request.app.state.db
    try:
        with db.session_scope() as session:
            ticket = get_ticket_by_id(session, ticket_id)
            if ticket is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Ticket not found.",
                )
            reviews = list_reviews_for_ticket(session, ticket_id)
            return TicketDetailResponse(
                ticket=_ticket_to_response(ticket),
                reviews=[_review_to_response(r) for r in reviews],
            )
    except HTTPException:
        raise
    except (SQLAlchemyError, RuntimeError) as exc:
        logger.error("Failed to fetch queue ticket: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable; ticket could not be retrieved.",
        ) from exc


@router.patch(
    "/{ticket_id}/review",
    response_model=ReviewActionResponse,
    responses={
        status.HTTP_404_NOT_FOUND: {"model": ErrorResponse},
        status.HTTP_409_CONFLICT: {"model": ErrorResponse},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
)
async def submit_review(
    ticket_id: str,
    payload: ReviewRequest,
    request: Request,
) -> ReviewActionResponse:
    """Apply a validated human review transition (never triggers retraining)."""
    db: DatabaseManager = request.app.state.db
    valid_intents, valid_teams, intent_to_team = _load_taxonomy(request)

    new_intent = payload.new_intent.strip() if payload.new_intent else None
    new_team = payload.new_team.strip() if payload.new_team else None

    if payload.decision == "correct":
        if not new_intent or new_intent not in valid_intents:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="A valid BANKING77 new_intent is required for 'correct' decisions.",
            )
        if new_team is None:
            new_team = intent_to_team[new_intent]
        elif new_team not in valid_teams:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Unknown support team supplied in new_team.",
            )
    elif payload.decision == "reassign" and (not new_team or new_team not in valid_teams):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="A valid new_team is required for 'reassign' decisions.",
        )

    try:
        with db.session_scope() as session:
            ticket = get_ticket_by_id(session, ticket_id)
            if ticket is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Ticket not found.",
                )
            try:
                review = transition_ticket_status(
                    session,
                    ticket=ticket,
                    decision=payload.decision,
                    new_intent=new_intent,
                    new_team=new_team,
                    reviewer_note=payload.reviewer_note,
                )
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=str(exc),
                ) from exc
            return ReviewActionResponse(
                ticket=_ticket_to_response(ticket),
                review=_review_to_response(review),
            )
    except HTTPException:
        raise
    except (SQLAlchemyError, RuntimeError) as exc:
        logger.error("Failed to record review transition: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable; review action could not be saved.",
        ) from exc
