import type { RoutingAction, TriageResponse } from "../api/types";
import type { LiveQueueItem, LiveQueueStatus } from "../hooks/useLiveCustomerQueue";

export type ReadoutSource = "live_triage" | "queue_ticket";

export function formatShortTicketId(ticketId: string): string {
  const cleaned = ticketId.replace(/[^a-zA-Z0-9]/g, "");
  const tail = cleaned.slice(-4).toUpperCase();
  return `#${tail || "0000"}`;
}

export function formatLangPill(sourceLang: string): "HI" | "MR" | "EN" {
  if (sourceLang.startsWith("hin")) return "HI";
  if (sourceLang.startsWith("mar")) return "MR";
  return "EN";
}

export function formatRelativeAge(isoString: string, nowMs = Date.now()): string {
  const parsed = Date.parse(isoString);
  if (Number.isNaN(parsed)) return "just now";
  const diffSec = Math.max(0, Math.floor((nowMs - parsed) / 1000));
  if (diffSec < 45) return "just now";
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) return `${diffMin}m ago`;
  const diffHr = Math.floor(diffMin / 60);
  if (diffHr < 24) return `${diffHr}h ago`;
  return `${Math.floor(diffHr / 24)}d ago`;
}

export function formatHumanIntent(intent: string): string {
  return intent
    .split("_")
    .filter(Boolean)
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(" ");
}

export function formatLanePill(lane: string): "AUTO" | "CLARIFY" | "ESCALATE" | "OOS" {
  switch (lane) {
    case "auto_handle":
      return "AUTO";
    case "clarify_with_top_k":
      return "CLARIFY";
    case "suspected_oos_review":
      return "OOS";
    case "human_escalate":
    default:
      return "ESCALATE";
  }
}

export const QUEUE_STATUS_META: Record<
  LiveQueueStatus,
  { label: string; badgeClass: string }
> = {
  pending: {
    label: "PENDING",
    badgeClass: "border-amber-400/40 bg-amber-400/12 text-amber-200",
  },
  in_review: {
    label: "IN REVIEW",
    badgeClass: "border-sky-400/40 bg-sky-400/12 text-sky-200",
  },
  escalated: {
    label: "ESCALATED",
    badgeClass: "border-rose-400/40 bg-rose-400/12 text-rose-200",
  },
  resolved: {
    label: "RESOLVED",
    badgeClass: "border-emerald-400/40 bg-emerald-500/12 text-emerald-200",
  },
};

export function filterQueueItems(
  items: LiveQueueItem[],
  filter: "all" | LiveQueueStatus
): LiveQueueItem[] {
  if (filter === "all") return items;
  return items.filter((item) => item.status === filter);
}

const VALID_ACTIONS = new Set<RoutingAction>([
  "auto_handle",
  "clarify_with_top_k",
  "human_escalate",
  "suspected_oos_review",
]);

export function queueItemToTriageResponse(
  item: LiveQueueItem,
  activePolicyId = "POLICY-BALANCED-980"
): TriageResponse {
  const action: RoutingAction = VALID_ACTIONS.has(item.routing_lane as RoutingAction)
    ? (item.routing_lane as RoutingAction)
    : "human_escalate";
  const isDevanagari =
    item.source_lang.startsWith("hin") || item.source_lang.startsWith("mar");
  const statusMap: Record<RoutingAction, TriageResponse["status"]> = {
    auto_handle: "auto_handled",
    clarify_with_top_k: "pending_clarification",
    human_escalate: "pending_human_review",
    suspected_oos_review: "pending_oos_review",
  };
  const riskTier: TriageResponse["risk_tier"] =
    item.routing_target === "fraud_disputes_security" ? "high" : "medium";

  return {
    ticket_id: item.ticket_id,
    evidence_source: "live_operational",
    raw_text_stored: false,
    text_sha256: item.ticket_id,
    text_char_count: 0,
    text_word_count: 0,
    action,
    status: statusMap[action],
    reason_code: item.reason_code || "queued_customer_ticket",
    predicted_intent: item.predicted_intent,
    support_team: item.routing_target,
    risk_tier: riskTier,
    calibrated_confidence: item.confidence,
    top1_top2_margin: Math.max(0, Math.min(1, item.confidence * 0.9)),
    uncertainty_signals: {
      msp_uncertainty: Number((1 - item.confidence).toFixed(4)),
      margin_uncertainty: Number(
        (1 - Math.max(0, Math.min(1, item.confidence * 0.9))).toFixed(4)
      ),
      normalized_entropy: 0.1,
      energy: -6.0,
    },
    top_k_candidates: [
      {
        intent: item.predicted_intent,
        probability: item.confidence,
        support_team: item.routing_target,
        risk_tier: riskTier,
      },
    ],
    requires_human_review: action !== "auto_handle",
    explanation:
      item.customer_summary ||
      `Queued customer ticket routed to ${item.routing_target} (${action}).`,
    limitation_note: "Live customer queue metadata (raw text unstored).",
    policy_id: activePolicyId,
    policy_mode: activePolicyId.includes("EFFICIENCY") ? "efficiency" : "balanced",
    high_risk_protection_enabled: true,
    effective_thresholds: {},
    model_id: "OE-CF-001",
    calibration_ref: "CAL-OE-CF-001",
    temperature: 1.364035,
    latency_ms: 0,
    bridge_active: item.bridge_status === "ok",
    translated_from_script:
      isDevanagari && item.bridge_status === "ok" ? "devanagari" : null,
  };
}
