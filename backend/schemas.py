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
    translated_from_script: Literal["devanagari"] | None = None
    bridge_active: bool = False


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


ReviewDecisionLiteral = Literal[
    "confirm",
    "correct",
    "reassign",
    "request_clarification",
    "resolve",
]


class ReviewRequest(BaseModel):
    """Human-in-the-loop review action payload."""

    decision: ReviewDecisionLiteral
    new_intent: str | None = None
    new_team: str | None = None
    reviewer_note: str | None = Field(default=None, max_length=500)


class ReviewRecordResponse(BaseModel):
    """Persisted review audit entry."""

    review_id: str
    ticket_id: str
    decision: ReviewDecisionLiteral
    previous_intent: str | None = None
    new_intent: str | None = None
    previous_team: str | None = None
    new_team: str | None = None
    reviewer_note: str | None = None
    created_at: datetime


class QueueListResponse(BaseModel):
    """Paginated review queue response."""

    items: list[TicketResponse]
    total: int
    limit: int
    offset: int


class TicketDetailResponse(BaseModel):
    """Ticket plus its full review history."""

    ticket: TicketResponse
    reviews: list[ReviewRecordResponse]


class ReviewActionResponse(BaseModel):
    """Result of applying one review action."""

    ticket: TicketResponse
    review: ReviewRecordResponse


class BatchSummaryResponse(BaseModel):
    """Batch processing metadata and outcome summary."""

    batch_id: str
    source_filename: str
    file_format: Literal["csv", "json"]
    total_rows: int
    processed_rows: int
    failed_rows: int
    policy_id: str
    high_risk_protection_enabled: bool
    status: Literal["processing", "completed", "failed"]
    batch_metadata: dict[str, Any]
    created_at: datetime
    updated_at: datetime


class BatchListResponse(BaseModel):
    """Paginated batch listing."""

    items: list[BatchSummaryResponse]
    total: int
    limit: int
    offset: int


class BatchDetailResponse(BaseModel):
    """Batch summary alongside filterable ticket rows."""

    batch: BatchSummaryResponse
    items: list[TicketResponse]
    total: int
    limit: int
    offset: int


class LatencyStatsSchema(BaseModel):
    """Measured inference latency summary over recorded PostgreSQL tickets."""

    sample_count: int
    mean_ms: float | None = None
    p50_ms: float | None = None
    p95_ms: float | None = None


class HumanFeedbackMetricsSchema(BaseModel):
    """Verified operational accuracy strictly from human confirm/correct reviews."""

    evaluated_count: int
    confirmed_count: int
    corrected_count: int
    human_correction_rate: float | None = None
    verified_operational_accuracy: float | None = None
    note: str = (
        "Calculated strictly from human confirm/correct reviews; "
        "model confidence is NOT measured prediction accuracy."
    )


class OverviewResponse(BaseModel):
    """Strictly PostgreSQL-backed live operational overview metrics."""

    evidence_source: Literal["live_operational"] = "live_operational"
    active_policy_id: str | None = None
    active_policy_mode: str | None = None
    high_risk_protection_enabled: bool = False
    total_tickets: int
    auto_handled_count: int
    auto_routing_rate: float | None = None
    pending_human_reviews: int
    suspected_oos_pending: int
    resolved_count: int
    by_routing_action: dict[str, int]
    by_support_team: dict[str, int]
    by_risk_tier: dict[str, int]
    by_status: dict[str, int]
    latency_ms: LatencyStatsSchema
    human_feedback: HumanFeedbackMetricsSchema
    recent_activity: list[TicketResponse]


class RoutingConfigUpdateRequest(BaseModel):
    """Request payload to switch active routing policy mode and high-risk override."""

    mode: PolicyMode
    high_risk_protection_enabled: bool = False


class RoutingConfigHistoryResponse(BaseModel):
    """Persisted routing policy configuration change entry."""

    change_id: str
    mode: PolicyMode
    policy_id: str
    high_risk_protection_enabled: bool
    effective_thresholds: dict[str, Any]
    applied_at: datetime


class RoutingConfigResponse(BaseModel):
    """Current active routing policy, presets, proposed override, and history."""

    active_mode: PolicyMode
    active_policy_id: str
    high_risk_protection_enabled: bool
    effective_policy: dict[str, Any]
    available_presets: dict[str, dict[str, Any]]
    proposed_high_risk_override: dict[str, Any]
    history: list[RoutingConfigHistoryResponse]
