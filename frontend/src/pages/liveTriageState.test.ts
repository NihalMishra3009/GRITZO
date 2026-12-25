import { describe, expect, it } from "vitest";
import { ApiError } from "../api/client";
import type { TriageResponse } from "../api/types";
import {
  buildSessionRun,
  formatTriageError,
  resolveVoiceStopDecision,
  upsertSessionRuns,
} from "./liveTriageState";

function makeResponse(overrides: Partial<TriageResponse> = {}): TriageResponse {
  return {
    ticket_id: null,
    evidence_source: "live_operational",
    raw_text_stored: false,
    text_sha256: "sha-1",
    text_char_count: 12,
    text_word_count: 3,
    action: "auto_handle",
    status: "auto_handled",
    reason_code: "high_confidence_clear_margin",
    predicted_intent: "lost_or_stolen_card",
    support_team: "fraud_disputes_security",
    risk_tier: "high",
    calibrated_confidence: 0.974,
    top1_top2_margin: 0.97,
    uncertainty_signals: {
      msp_uncertainty: 0.026,
      margin_uncertainty: 0.03,
      normalized_entropy: 0.05,
      energy: -8.36,
    },
    top_k_candidates: [],
    requires_human_review: false,
    explanation: "Auto-routed.",
    limitation_note: "Single-label.",
    policy_id: "POLICY-BALANCED-980",
    policy_mode: "balanced",
    high_risk_protection_enabled: true,
    effective_thresholds: {},
    model_id: "OE-CF-001",
    calibration_ref: "CAL-OE-CF-001",
    temperature: 1.364035,
    latency_ms: 5.4,
    bridge_active: false,
    translated_from_script: null,
    ...overrides,
  };
}

describe("liveTriageState", () => {
  it("retains the live submitted query in-memory even when raw_text_stored is false", () => {
    const run = buildSessionRun("  lost my card  ", makeResponse({ raw_text_stored: false }));
    expect(run.query).toBe("lost my card");
    expect(run.response.raw_text_stored).toBe(false);

    const next = buildSessionRun(
      "मेरा कार्ड खो गया है",
      makeResponse({
        text_sha256: "sha-2",
        bridge_active: true,
        translated_from_script: "devanagari",
      })
    );
    const list = upsertSessionRuns([run], next, 6);
    expect(list).toHaveLength(2);
    expect(list[0].query).toBe("मेरा कार्ड खो गया है");
    expect(list[0].response.bridge_active).toBe(true);
    expect(list[1].query).toBe("lost my card");

    // Re-running same hash replaces and moves to front without duplicating
    const updated = upsertSessionRuns(list, buildSessionRun("lost my card", makeResponse()), 6);
    expect(updated).toHaveLength(2);
    expect(updated[0].response.text_sha256).toBe("sha-1");
  });

  it("auto-submits captured speech on orb stop only when enabled, non-empty, and idle", () => {
    expect(
      resolveVoiceStopDecision({
        capturedTranscript: "  refund not received ",
        autoSubmitOnStop: true,
        isSubmitting: false,
      })
    ).toEqual({ shouldSubmit: true, query: "refund not received" });

    expect(
      resolveVoiceStopDecision({
        capturedTranscript: "   ",
        autoSubmitOnStop: true,
        isSubmitting: false,
      })
    ).toEqual({ shouldSubmit: false, query: "" });

    expect(
      resolveVoiceStopDecision({
        capturedTranscript: "lost my card",
        autoSubmitOnStop: false,
        isSubmitting: false,
      })
    ).toEqual({ shouldSubmit: false, query: "" });

    expect(
      resolveVoiceStopDecision({
        capturedTranscript: "lost my card",
        autoSubmitOnStop: true,
        isSubmitting: true,
      })
    ).toEqual({ shouldSubmit: false, query: "" });
  });

  it("formats ApiError, Error, and unknown triage errors visibly", () => {
    expect(formatTriageError(new ApiError(422, "validation_error", "Text cannot be blank."))).toBe(
      "Text cannot be blank. (HTTP 422)"
    );
    expect(formatTriageError(new ApiError(503, "service_unavailable", "Model loading."))).toBe(
      "Model loading. (HTTP 503)"
    );
    expect(formatTriageError(new Error("Failed to fetch"))).toBe("Failed to fetch");
    expect(formatTriageError(null)).toMatch(/backend is running/i);
  });
});
