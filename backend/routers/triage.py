"""Live triage and persisted ticket retrieval endpoints (Phase 6B.2)."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request, status
from sqlalchemy.exc import SQLAlchemyError

from backend.database import DatabaseManager
from backend.models import Ticket
from backend.privacy import extract_text_metadata
from backend.repository import (
    create_ticket_from_inference,
    get_ticket_by_id,
    initial_status_for_action,
)
from backend.schemas import (
    ErrorResponse,
    TicketResponse,
    TriageRequest,
    TriageResponse,
    UncertaintySignalsSchema,
)
from backend.services.inference_service import InferenceService

logger = logging.getLogger(__name__)
router = APIRouter(tags=["triage"])


def _ticket_to_response(ticket: Ticket) -> TicketResponse:
    return TicketResponse(
        ticket_id=ticket.ticket_id,
        batch_id=ticket.batch_id,
        source=ticket.source,
        text_sha256=ticket.text_sha256,
        text_char_count=ticket.text_char_count,
        text_word_count=ticket.text_word_count,
        stored_text=ticket.stored_text,
        predicted_intent=ticket.predicted_intent,
        support_team=ticket.support_team,
        risk_tier=ticket.risk_tier,  # type: ignore[arg-type]
        routing_action=ticket.routing_action,  # type: ignore[arg-type]
        reason_code=ticket.reason_code,
        explanation=ticket.explanation,
        requires_human_review=ticket.requires_human_review,
        calibrated_confidence=ticket.calibrated_confidence,
        top1_top2_margin=ticket.top1_top2_margin,
        normalized_entropy=ticket.normalized_entropy,
        energy=ticket.energy,
        uncertainty_signals=ticket.uncertainty_signals,
        prediction_metadata=ticket.prediction_metadata,
        policy_id=ticket.policy_id,
        policy_mode=ticket.policy_mode,
        high_risk_protection_enabled=ticket.high_risk_protection_enabled,
        model_id=ticket.model_id,
        temperature=ticket.temperature,
        latency_ms=ticket.latency_ms,
        status=ticket.status,  # type: ignore[arg-type]
        final_intent=ticket.final_intent,
        final_team=ticket.final_team,
        created_at=ticket.created_at,
        updated_at=ticket.updated_at,
    )


@router.post(
    "/triage",
    response_model=TriageResponse,
    responses={
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
)
async def live_triage(payload: TriageRequest, request: Request) -> TriageResponse:
    """Run singleton offline inference and optionally persist transactionally."""
    cfg = request.app.state.settings
    inference: InferenceService = request.app.state.inference
    db: DatabaseManager = request.app.state.db

    if len(payload.text) > cfg.max_query_chars:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Query exceeds maximum allowed length of {cfg.max_query_chars} characters.",
        )

    # Run inference FIRST so model failures never create misleading ticket rows.
    prediction = await inference.predict(payload.text)
    thresholds = inference.effective_thresholds_snapshot()
    meta = extract_text_metadata(payload.text)
    action = str(prediction["action"])
    init_status = initial_status_for_action(action)
    ticket_id: str | None = None

    if payload.persist_ticket:
        try:
            with db.session_scope() as session:
                ticket = create_ticket_from_inference(
                    session,
                    raw_text=payload.text,
                    prediction=prediction,
                    policy_mode=str(thresholds["mode"]),
                    high_risk_protection_enabled=bool(thresholds["high_risk_protection_enabled"]),
                    effective_thresholds=thresholds,
                    store_raw_text=cfg.store_raw_text,
                    source="live_triage",
                )
                ticket_id = ticket.ticket_id
        except (SQLAlchemyError, RuntimeError) as exc:
            logger.error("Failed to persist triage ticket: %s", type(exc).__name__)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Database unavailable; ticket decision could not be persisted.",
            ) from exc

    uncertainty = UncertaintySignalsSchema(
        msp_uncertainty=round(1.0 - float(prediction["calibrated_confidence"]), 4),
        margin_uncertainty=round(1.0 - float(prediction["top1_top2_margin"]), 4),
        normalized_entropy=float(prediction["normalized_entropy"]),
        energy=float(prediction["energy"]),
    )
    return TriageResponse(
        ticket_id=ticket_id,
        raw_text_stored=bool(payload.persist_ticket and cfg.store_raw_text),
        text_sha256=meta.text_sha256,
        text_char_count=meta.char_count,
        text_word_count=meta.word_count,
        action=action,  # type: ignore[arg-type]
        status=init_status,  # type: ignore[arg-type]
        reason_code=str(prediction["reason_code"]),
        predicted_intent=str(prediction["predicted_intent"]),
        support_team=str(prediction["support_team"]),
        risk_tier=str(prediction["risk_tier"]),  # type: ignore[arg-type]
        calibrated_confidence=float(prediction["calibrated_confidence"]),
        top1_top2_margin=float(prediction["top1_top2_margin"]),
        uncertainty_signals=uncertainty,
        top_k_candidates=prediction["top_k_candidates"],
        requires_human_review=bool(prediction["requires_human_review"]),
        explanation=str(prediction["explanation"]),
        limitation_note=str(prediction["limitation_note"]),
        policy_id=str(prediction["policy_id"]),
        policy_mode=str(thresholds["mode"]),
        high_risk_protection_enabled=bool(thresholds["high_risk_protection_enabled"]),
        effective_thresholds=thresholds,
        model_id=str(prediction["model_id"]),
        temperature=float(prediction["temperature"]),
        latency_ms=prediction.get("latency_ms"),
        translated_from_script=prediction.get("translated_from_script"),
        bridge_active=bool(prediction.get("bridge_active", False)),
    )


@router.get(
    "/tickets/{ticket_id}",
    response_model=TicketResponse,
    responses={
        status.HTTP_404_NOT_FOUND: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
)
async def get_ticket(ticket_id: str, request: Request) -> TicketResponse:
    """Retrieve one persisted ticket decision by UUID."""
    db: DatabaseManager = request.app.state.db
    try:
        with db.session_scope() as session:
            ticket = get_ticket_by_id(session, ticket_id)
            if ticket is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Ticket not found.",
                )
            return _ticket_to_response(ticket)
    except HTTPException:
        raise
    except (SQLAlchemyError, RuntimeError) as exc:
        logger.error("Failed to fetch ticket: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable; ticket could not be retrieved.",
        ) from exc
