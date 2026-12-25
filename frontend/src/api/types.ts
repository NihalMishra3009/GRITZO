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
  calibration_ref?: string | null;
  temperature: number;
  latency_ms: number | null;
  translated_from_script?: "devanagari" | null;
  bridge_active?: boolean;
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

export type ReviewDecision =
  | "confirm"
  | "correct"
  | "reassign"
  | "request_clarification"
  | "resolve";

export interface ReviewRecord {
  review_id: string;
  ticket_id: string;
  decision: ReviewDecision;
  previous_intent: string | null;
  new_intent: string | null;
  previous_team: string | null;
  new_team: string | null;
  reviewer_note: string | null;
  created_at: string;
}

export interface TicketRecordExtended extends TicketRecord {
  uncertainty_signals?: UncertaintySignals;
  prediction_metadata?: {
    top_k_candidates?: TopKCandidate[];
    limitation_note?: string;
    effective_thresholds?: Record<string, unknown>;
  };
}

export interface QueueListResponse {
  items: TicketRecordExtended[];
  total: number;
  limit: number;
  offset: number;
}

export interface TicketDetailResponse {
  ticket: TicketRecordExtended;
  reviews: ReviewRecord[];
}

export interface ReviewRequest {
  decision: ReviewDecision;
  new_intent?: string | null;
  new_team?: string | null;
  reviewer_note?: string | null;
}

export interface ReviewActionResponse {
  ticket: TicketRecordExtended;
  review: ReviewRecord;
}

export interface BatchSummary {
  batch_id: string;
  source_filename: string;
  file_format: "csv" | "json";
  total_rows: number;
  processed_rows: number;
  failed_rows: number;
  policy_id: string;
  high_risk_protection_enabled: boolean;
  status: "processing" | "completed" | "failed";
  batch_metadata: {
    by_routing_action?: Record<string, number>;
    by_support_team?: Record<string, number>;
    by_risk_tier?: Record<string, number>;
    row_errors?: { row: number; error: string }[];
    total_inference_ms?: number;
    avg_ms_per_query?: number | null;
  };
  created_at: string;
  updated_at: string;
}

export interface BatchListResponse {
  items: BatchSummary[];
  total: number;
  limit: number;
  offset: number;
}

export interface BatchDetailResponse {
  batch: BatchSummary;
  items: TicketRecordExtended[];
  total: number;
  limit: number;
  offset: number;
}

export interface ModelIntelligenceSnapshot {
  schema_version: string;
  generated_by: string;
  official_test_set_status: string;
  evidence_disclaimer: string;
  missing_artifacts: string[];
  dataset_overview: {
    evidence_source: EvidenceSource;
    source_file: string;
    dataset_id: string;
    tokenizer_id: string;
    split_seed: number;
    val_size: number;
    test_split_rows_preserved_blind: number;
    class_distribution: {
      total_train_split_rows: number;
      num_classes: number;
      min_count: number;
      max_count: number;
      mean_count: number;
      median_count: number;
      imbalance_ratio_max_min: number;
      all_class_counts?: Record<string, number>;
    };
    lengths: {
      distilbert_token_length?: { p50: number; p95: number; p99: number; p100: number; mean: number };
      word_count?: { p50: number; p95: number; p99: number; p100: number; mean: number };
      char_length?: { p50: number; p95: number; p99: number; p100: number; mean: number };
    };
    quality_and_duplicates: Record<string, unknown>;
    informal_and_spelling: Record<string, unknown>;
  } | null;
  baseline_vs_selected: {
    evidence_source: EvidenceSource;
    source_files: string[];
    note: string;
    baseline: { exp_id: string; best_epoch: number; val_loss: number; duration_sec: number; peak_vram_mib: number; metrics: Record<string, number> };
    selected: { exp_id: string; best_epoch: number; val_loss: number; duration_sec: number; peak_vram_mib: number; metrics: Record<string, number> };
    deltas: Record<string, number>;
  } | null;
  experiment_leaderboard: {
    evidence_source: EvidenceSource;
    source_files: string[];
    entries: {
      exp_id: string;
      experiment_name: string;
      status: string;
      best_epoch?: number;
      val_loss?: number;
      accuracy?: number;
      macro_f1?: number;
      weighted_f1?: number;
      ece_15_bins?: number;
      zero_f1_count?: number;
      num_errors?: number;
      total_duration_sec?: number;
      peak_vram_mib?: number;
    }[];
    exp006_decision: { triggered: boolean; reason: string; ran: boolean } | null;
  } | null;
  per_intent_performance: {
    evidence_source: EvidenceSource;
    source_files: string[];
    num_intents: number;
    intents: {
      intent: string;
      support_val: number;
      support_team: string;
      risk_tier: RiskTier;
      baseline_f1: number;
      selected_f1: number;
      f1_delta: number;
    }[];
  } | null;
  training_curves: {
    evidence_source: EvidenceSource;
    source_files: string[];
    "EXP-001": { epoch: number; train_loss: number; val_loss: number; val_accuracy?: number; val_macro_f1?: number }[];
    "EXP-005": { epoch: number; train_loss: number; val_loss: number; val_accuracy?: number; val_macro_f1?: number }[];
  } | null;
  confusion_matrix_highlights: {
    evidence_source: EvidenceSource;
    source_files: string[];
    baseline_top_25_pairs: { true_label: string; predicted_label: string; count: number }[];
    selected_top_10_pairs: { true_label: string; predicted_label: string; count: number }[];
  } | null;
  calibration: {
    evidence_source: EvidenceSource;
    source_file: string;
    params: { temperature_final: number; cv_temperature_mean: number; cv_temperature_std: number };
    raw_metrics: Record<string, number>;
    calibrated_oof_metrics: Record<string, number>;
    ranking_check_oof: Record<string, unknown>;
  } | null;
  uncertainty_signals: {
    evidence_source: EvidenceSource;
    source_file: string;
    positive_class: string;
    val_rows: number;
    error_count: number;
    error_prevalence: number;
    metrics: Record<string, { auroc: number; auprc: number; aurc: number; risk_at_coverage: Record<string, number> }>;
  } | null;
  robustness_probes: {
    evidence_source: EvidenceSource;
    source_file: string;
    source_note: string;
    eval_probe_count: number;
    category_stats: Record<string, { count: number; top1_accuracy?: number; top3_accuracy?: number; both_in_top2_rate?: number; signals: Record<string, { mean: number; std: number }> }>;
    oos_detection_tasks: Record<string, Record<string, { auroc: number; auprc: number }>>;
    top_10_overconfident_oos_failures: { probe_id: string; category: string; text: string; predicted_intent: string; calibrated_conf: number; signals: Record<string, number> }[];
  } | null;
  routing_optimization: {
    evidence_source: EvidenceSource;
    source_file: string;
    validation_reuse_disclosure: string;
    oos_handling_policy: string;
    runs: {
      policy_family: string;
      target_accuracy: number;
      oof_metrics: Record<string, number | null>;
      mean_fold_thresholds: Record<string, number | null>;
    }[];
    cost_sensitivity: {
      manual_review_cost: number;
      wrong_auto_base_cost: number;
      ratio_wrong_to_review: number;
      best_policy: string;
      best_cost_per_1000: number;
    }[];
  } | null;
  high_risk_protection: {
    evidence_source: EvidenceSource;
    source_file: string;
    high_risk_override_sweep_on_balanced: {
      label: string;
      high_risk_auto_min_msp: number | null;
      high_risk_auto_min_margin: number | null;
      metrics: Record<string, number | null>;
    }[];
  } | null;
  inference_benchmark: {
    evidence_source: EvidenceSource;
    source_file: string;
    benchmark: {
      device: string;
      policy_id: string;
      batch_size: number;
      single_latency_ms: { mean: number; p50: number; p95: number; min: number; max: number };
      batch_total_ms: number;
      batch_per_query_ms: number;
      consistency: { queries_compared: number; intent_matches: number; action_matches: number; max_abs_confidence_diff: number };
    };
  } | null;
  limitations: { id: string; severity: string; summary: string }[];
}
