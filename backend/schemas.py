"""Pydantic v2 API contract schemas (Phase 6B.2)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

PolicyMode = Literal["efficiency", "balanced", "strict"]
RoutingActionLiteral = Literal[
    "auto_handle",
    "clarify_with_top_k",
    "human_escalate",
    "suspected_oos_review",
]
RiskTierLiteral = Literal["low", "medium", "high"]
TicketStatusLiteral = Literal[
    "auto_handled",
    "pending_clarification",
    "pending_human_review",
    "pending_oos_review",
    "confirmed",
    "corrected",
    "reassigned",
    "resolved",
]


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
    db_connected: bool = False
    db_error: str | None = None
    model_id: str | None = None
    calibration_ref: str | None = None
    device: str | None = None
    offline_mode: bool
    active_policy_mode: str | None = None
    active_policy_id: str | None = None
    high_risk_protection_enabled: bool = False
    store_raw_text: bool = False
    startup_error: str | None = None


class TopKCandidateSchema(BaseModel):
    """Top-k calibrated candidate intent suggestion."""

    intent: str
    probability: float
    support_team: str
    risk_tier: RiskTierLiteral


class UncertaintySignalsSchema(BaseModel):
    """Aligned uncertainty scores (higher = more uncertain)."""

    msp_uncertainty: float
    margin_uncertainty: float
    normalized_entropy: float
    energy: float


class TriageRequest(BaseModel):
    """Single-query live triage payload."""

    text: str = Field(..., min_length=1, max_length=2000)
    persist_ticket: bool = True

    @field_validator("text")
    @classmethod
    def _strip_and_require_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Customer message text must not be blank.")
        return stripped


class TriageResponse(BaseModel):
    """Live triage inference and optional persisted ticket summary."""

    ticket_id: str | None = None
    evidence_source: Literal["live_operational"] = "live_operational"
    raw_text_stored: bool = False
    text_sha256: str
    text_char_count: int
    text_word_count: int
    action: RoutingActionLiteral
    status: TicketStatusLiteral
    reason_code: str
    predicted_intent: str
    support_team: str
    risk_tier: RiskTierLiteral
    calibrated_confidence: float
    top1_top2_margin: float
    uncertainty_signals: UncertaintySignalsSchema
    top_k_candidates: list[TopKCandidateSchema]
    requires_human_review: bool
    explanation: str
    limitation_note: str
    policy_id: str
    policy_mode: str
    high_risk_protection_enabled: bool
    effective_thresholds: dict[str, Any]
    model_id: str
    temperature: float
    latency_ms: float | None = None


class TicketResponse(BaseModel):
    """Persisted ticket record returned by ``GET /api/v1/tickets/{ticket_id}``."""

    ticket_id: str
    batch_id: str | None = None
    source: str
    text_sha256: str
    text_char_count: int
    text_word_count: int
    stored_text: str | None = None
    predicted_intent: str
    support_team: str
    risk_tier: RiskTierLiteral
    routing_action: RoutingActionLiteral
    reason_code: str
    explanation: str
    requires_human_review: bool
    calibrated_confidence: float
    top1_top2_margin: float
    normalized_entropy: float
    energy: float
    uncertainty_signals: dict[str, Any]
    prediction_metadata: dict[str, Any]
    policy_id: str
    policy_mode: str
    high_risk_protection_enabled: bool
    model_id: str
    temperature: float
    latency_ms: float | None = None
    status: TicketStatusLiteral
    final_intent: str | None = None
    final_team: str | None = None
    created_at: datetime
    updated_at: datetime
