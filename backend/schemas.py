"""Pydantic v2 API contract schemas (Phase 6B.1 foundation)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

PolicyMode = Literal["efficiency", "balanced", "strict"]


class ErrorDetail(BaseModel):
    """Structured API error payload."""

    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    """Consistent error envelope returned by all 4xx/5xx handlers."""

    error: ErrorDetail


class HealthResponse(BaseModel):
    """Runtime health and readiness status for ``/api/v1/health`` and ``/ready``."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_id: str | None = None
    calibration_ref: str | None = None
    device: str | None = None
    offline_mode: bool
    active_policy_mode: str | None = None
    active_policy_id: str | None = None
    high_risk_protection_enabled: bool = False
    store_raw_text: bool = False
    startup_error: str | None = None
