export type RoutingAction =
  | "auto_handle"
  | "clarify_with_top_k"
  | "human_escalate"
  | "suspected_oos_review";

export type RiskTier = "low" | "medium" | "high";

export type TicketStatus =
  | "auto_handled"
  | "pending_clarification"
  | "pending_human_review"
  | "pending_oos_review"
  | "confirmed"
  | "corrected"
  | "reassigned"
  | "resolved";

export type PolicyMode = "efficiency" | "balanced" | "strict";

export type EvidenceSource =
  | "live_operational"
  | "experimental_validation"
  | "synthetic_diagnostic"
  | "runtime_benchmark";

export interface ApiErrorEnvelope {
  error: {
    code: string;
    message: string;
    details?: Record<string, unknown>;
  };
}

export interface HealthResponse {
  status: "ok" | "degraded";
  model_loaded: boolean;
  db_connected: boolean;
  db_error: string | null;
  model_id: string | null;
  calibration_ref: string | null;
  device: string | null;
  offline_mode: boolean;
  active_policy_mode: string | null;
  active_policy_id: string | null;
  high_risk_protection_enabled: boolean;
  store_raw_text: boolean;
  startup_error: string | null;
}

export interface TopKCandidate {
  intent: string;
  probability: number;
  support_team: string;
  risk_tier: RiskTier;
}

export interface UncertaintySignals {
  msp_uncertainty: number;
  margin_uncertainty: number;
  normalized_entropy: number;
  energy: number;
}

export interface TriageRequest {
  text: string;
  persist_ticket: boolean;
}

export interface TriageResponse {
  ticket_id: string | null;
  evidence_source: "live_operational";
  raw_text_stored: boolean;
  text_sha256: string;
  text_char_count: number;
  text_word_count: number;
  action: RoutingAction;
  status: TicketStatus;
  reason_code: string;
  predicted_intent: string;
  support_team: string;
  risk_tier: RiskTier;
  calibrated_confidence: number;
  top1_top2_margin: number;
  uncertainty_signals: UncertaintySignals;
  top_k_candidates: TopKCandidate[];
  requires_human_review: boolean;
  explanation: string;
  limitation_note: string;
  policy_id: string;
  policy_mode: PolicyMode;
  high_risk_protection_enabled: boolean;
  effective_thresholds: Record<string, unknown>;
  model_id: string;
  temperature: number;
  latency_ms: number | null;
}

export interface TicketRecord {
  ticket_id: string;
  batch_id: string | null;
  source: string;
  text_sha256: string;
  text_char_count: number;
  text_word_count: number;
  stored_text: string | null;
  predicted_intent: string;
  support_team: string;
  risk_tier: RiskTier;
  routing_action: RoutingAction;
  reason_code: string;
  explanation: string;
  requires_human_review: boolean;
  calibrated_confidence: number;
  top1_top2_margin: number;
  normalized_entropy: number;
  energy: number;
  policy_id: string;
  policy_mode: string;
  high_risk_protection_enabled: boolean;
  model_id: string;
  temperature: number;
  latency_ms: number | null;
  status: TicketStatus;
  final_intent: string | null;
  final_team: string | null;
  created_at: string;
  updated_at: string;
}

export interface OverviewResponse {
  evidence_source: "live_operational";
  active_policy_id: string | null;
  active_policy_mode: string | null;
  high_risk_protection_enabled: boolean;
  total_tickets: number;
  auto_handled_count: number;
  auto_routing_rate: number | null;
  pending_human_reviews: number;
  suspected_oos_pending: number;
  resolved_count: number;
  by_routing_action: Record<string, number>;
  by_support_team: Record<string, number>;
  by_risk_tier: Record<string, number>;
  by_status: Record<string, number>;
  latency_ms: {
    sample_count: number;
    mean_ms: number | null;
    p50_ms: number | null;
    p95_ms: number | null;
  };
  human_feedback: {
    evaluated_count: number;
    confirmed_count: number;
    corrected_count: number;
    human_correction_rate: number | null;
    verified_operational_accuracy: number | null;
    note: string;
  };
  recent_activity: TicketRecord[];
}

export interface RoutingPolicyPreset {
  policy_id: string;
  auto_min_msp: number;
  auto_min_margin: number;
  clarify_min_msp: number;
  clarify_min_margin: number;
  oos_energy_threshold: number;
  notes?: string;
}

export interface RoutingConfigHistoryItem {
  change_id: string;
  mode: PolicyMode;
  policy_id: string;
  high_risk_protection_enabled: boolean;
  effective_thresholds: Record<string, unknown>;
  applied_at: string;
}

export interface RoutingConfigResponse {
  active_mode: PolicyMode;
  active_policy_id: string;
  high_risk_protection_enabled: boolean;
  effective_policy: Record<string, unknown>;
  available_presets: Record<PolicyMode, RoutingPolicyPreset>;
  proposed_high_risk_override: {
    high_risk_auto_min_msp: number;
    high_risk_auto_min_margin: number;
    rule: string;
    status: string;
  };
  history: RoutingConfigHistoryItem[];
}
