"""Routing configuration endpoints with hot swap and PostgreSQL persistence."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, status
from sqlalchemy.exc import SQLAlchemyError

from backend.database import DatabaseManager
from backend.models import RoutingConfigHistory
from backend.repository import list_config_history, record_config_change
from backend.schemas import (
    ErrorResponse,
    RoutingConfigHistoryResponse,
    RoutingConfigResponse,
    RoutingConfigUpdateRequest,
)
from backend.services.inference_service import InferenceService
from backend.settings import (
    POLICY_PRESET_FILES,
    PROPOSED_HIGH_RISK_MIN_MARGIN,
    PROPOSED_HIGH_RISK_MIN_MSP,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from routing import RoutingPolicyConfig  # noqa: E402

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/config", tags=["routing-config"])


def _history_to_response(row: RoutingConfigHistory) -> RoutingConfigHistoryResponse:
    return RoutingConfigHistoryResponse(
        change_id=row.change_id,
        mode=row.mode,  # type: ignore[arg-type]
        policy_id=row.policy_id,
        high_risk_protection_enabled=row.high_risk_protection_enabled,
        effective_thresholds=row.effective_thresholds,
        applied_at=row.applied_at,
    )


def _load_presets(request: Request) -> dict[str, dict[str, object]]:
    cfg = request.app.state.settings
    presets: dict[str, dict[str, object]] = {}
    for mode in POLICY_PRESET_FILES:
        presets[mode] = RoutingPolicyConfig.load(cfg.policy_path_for_mode(mode)).to_dict()
    return presets


def _build_response(
    request: Request,
    history_rows: list[RoutingConfigHistory],
) -> RoutingConfigResponse:
    inference: InferenceService = request.app.state.inference
    effective = inference.effective_thresholds_snapshot()
    return RoutingConfigResponse(
        active_mode=str(effective["mode"]),  # type: ignore[arg-type]
        active_policy_id=str(effective["policy_id"]),
        high_risk_protection_enabled=bool(effective["high_risk_protection_enabled"]),
        effective_policy=effective,
        available_presets=_load_presets(request),
        proposed_high_risk_override={
            "high_risk_auto_min_msp": PROPOSED_HIGH_RISK_MIN_MSP,
            "high_risk_auto_min_margin": PROPOSED_HIGH_RISK_MIN_MARGIN,
            "rule": "max(preset, override) independently per threshold",
            "status": "proposed_pending_final_blind_evaluation",
        },
        history=[_history_to_response(r) for r in history_rows],
    )


@router.get(
    "/routing",
    response_model=RoutingConfigResponse,
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse}},
)
async def get_routing_config(request: Request) -> RoutingConfigResponse:
    """Return active routing policy, presets, proposed override, and change history."""
    db: DatabaseManager = request.app.state.db
    try:
        with db.session_scope() as session:
            history_rows = list_config_history(session, limit=20)
        return _build_response(request, history_rows)
    except (SQLAlchemyError, RuntimeError) as exc:
        logger.error("Failed to fetch routing config history: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable; routing configuration history could not be loaded.",
        ) from exc


@router.put(
    "/routing",
    response_model=RoutingConfigResponse,
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse}},
)
async def update_routing_config(
    payload: RoutingConfigUpdateRequest,
    request: Request,
) -> RoutingConfigResponse:
    """Hot-swap routing policy without reloading weights and persist audit row."""
    inference: InferenceService = request.app.state.inference
    db: DatabaseManager = request.app.state.db

    previous_mode = inference.active_mode
    previous_hr = inference.high_risk_enabled

    # Apply atomically in memory under InferenceService lock (no weight reload).
    updated = inference.apply_policy(
        mode=payload.mode,
        high_risk_protection_enabled=payload.high_risk_protection_enabled,
    )
    effective = inference.effective_thresholds_snapshot()

    try:
        with db.session_scope() as session:
            record_config_change(
                session,
                mode=payload.mode,
                policy_id=updated.policy_id,
                high_risk_protection_enabled=payload.high_risk_protection_enabled,
                effective_thresholds=effective,
            )
            history_rows = list_config_history(session, limit=20)
    except (SQLAlchemyError, RuntimeError) as exc:
        # Roll back in-memory swap if PostgreSQL persistence fails so state stays consistent.
        inference.apply_policy(mode=previous_mode, high_risk_protection_enabled=previous_hr)
        logger.error("Failed to persist routing config change: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable; routing policy change was reverted.",
        ) from exc

    return _build_response(request, history_rows)
