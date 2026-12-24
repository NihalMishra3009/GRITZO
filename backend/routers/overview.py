"""Operational overview endpoint returning real PostgreSQL aggregations."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request, status
from sqlalchemy.exc import SQLAlchemyError

from backend.database import DatabaseManager
from backend.schemas import ErrorResponse, OverviewResponse
from backend.services.inference_service import InferenceService
from backend.services.metrics_service import compute_operational_overview

logger = logging.getLogger(__name__)
router = APIRouter(tags=["overview"])


@router.get(
    "/overview",
    response_model=OverviewResponse,
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse}},
)
async def operational_overview(request: Request) -> OverviewResponse:
    """Return strictly live PostgreSQL operational statistics (empty states when 0 rows)."""
    db: DatabaseManager = request.app.state.db
    inference: InferenceService = request.app.state.inference
    snap = inference.health_snapshot()
    try:
        with db.session_scope() as session:
            return compute_operational_overview(
                session,
                active_policy_id=snap["active_policy_id"],
                active_policy_mode=snap["active_policy_mode"],
                high_risk_protection_enabled=bool(snap["high_risk_protection_enabled"]),
            )
    except (SQLAlchemyError, RuntimeError) as exc:
        logger.error("Failed to compute overview metrics: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable; operational overview could not be computed.",
        ) from exc
