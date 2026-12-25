import { describe, expect, it } from "vitest";
import type { TriageResponse } from "../api/types";
import {
  DEFAULT_BROWSER_TTS_PITCH,
  DEFAULT_BROWSER_TTS_RATE,
  buildGroundedReply,
  selectBrowserVoice,
  shouldSkipDuplicateSpeak,
} from "./useVoiceAgent";

function makeTriage(overrides: Partial<TriageResponse> = {}): TriageResponse {
  return {
    ticket_id: "t-123",
    evidence_source: "live_operational",
    raw_text_stored: false,
    text_sha256: "abc123",
    text_char_count: 24,
    text_word_count: 5,
    action: "auto_handle",
    status: "auto_handled",
    reason_code: "high_confidence_clear_margin",
    predicted_intent: "activate_my_card",
    support_team: "cards_fulfillment",
    risk_tier: "low",
    calibrated_confidence: 0.9391,
    top1_top2_margin: 0.9304,
    uncertainty_signals: {
      energy: -6.406,
      msp_uncertainty: 0.0609,
      margin_uncertainty: 0.0696,
      normalized_entropy: 0.1001,
    },
    top_k_candidates: [
      {
        intent: "activate_my_card",
        probability: 0.9391,
        support_team: "cards_fulfillment",
        risk_tier: "low",
      },
      {
        intent: "contactless_not_working",
        probability: 0.0087,
        support_team: "card_payments_atm",
        risk_tier: "low",
      },
      {
        intent: "transaction_charged_twice",
        probability: 0.007,
        support_team: "fraud_disputes_security",
        risk_tier: "high",
      },
    ],
    requires_human_review: false,
    explanation: "Auto-routed cleanly.",
    limitation_note: "Single-label routing does not guarantee multi-intent detection.",
    policy_id: "POLICY-BALANCED-980",
    policy_mode: "balanced",
    high_risk_protection_enabled: true,
    effective_thresholds: {},
    model_id: "EXP-005",
    temperature: 1.254235,
    latency_ms: 28.5,
    ...overrides,
  };
}

function makeVoice(
  name: string,
  lang: string,
  opts: { default?: boolean; localService?: boolean } = {}
): SpeechSynthesisVoice {
  return {
    name,
    lang,
    voiceURI: name,
    default: opts.default ?? false,
    localService: opts.localService ?? true,
  };
}

describe("buildGroundedReply", () => {
  it("formats auto_handle as brief 3-part Acknowledgement + Intent -> Evidence -> Routing", () => {
    const reply = buildGroundedReply(makeTriage(), "concise");
    expect(reply).toBe(
      "Understood — this looks like activate my card. At 93.9% confidence with a 93.0% margin, I've auto-routed it to cards fulfillment."
    );
    expect(reply.split(/\s+/).length).toBeLessThanOrEqual(32);
    expect(reply).not.toMatch(/POLICY-|Single-label|Raw text|CAL-|T=/i);
  });

  it("formats clarify_with_top_k with top1, possibly top2, confidence, and clarification pause", () => {
    const reply = buildGroundedReply(
      makeTriage({
        action: "clarify_with_top_k",
        predicted_intent: "order_physical_card",
        calibrated_confidence: 0.7032,
        top_k_candidates: [
          {
            intent: "order_physical_card",
            probability: 0.7032,
            support_team: "cards_fulfillment",
            risk_tier: "low",
          },
          {
            intent: "apple_pay_or_google_pay",
            probability: 0.0671,
            support_team: "card_payments_atm",
            risk_tier: "low",
          },
        ],
      }),
      "concise"
    );
    expect(reply).toBe(
      "Got it — I'm hearing order physical card, possibly Apple Pay or Google Pay. At 70.3% confidence, I've paused to ask for clarification before routing."
    );
    expect(reply.split(/\s+/).length).toBeLessThanOrEqual(32);
    expect(reply).not.toMatch(/POLICY-|Single-label|Raw text|CAL-|T=/i);
  });

  it("omits noisy intent candidates on human_escalate when confidence < 25%", () => {
    const reply = buildGroundedReply(
      makeTriage({
        action: "human_escalate",
        calibrated_confidence: 0.1665,
        predicted_intent: "apple_pay_or_google_pay",
        support_team: "card_payments_atm",
      }),
      "concise"
    );
    expect(reply).toBe(
      "I heard your message, but confidence is only 16.7%. Because that's too low to route reliably, I've escalated it for human review."
    );
    expect(reply).not.toContain("Apple Pay");
    expect(reply.split(/\s+/).length).toBeLessThanOrEqual(32);
    expect(reply).not.toMatch(/POLICY-|Single-label|Raw text|CAL-|T=/i);
  });

  it("includes closest match and team on human_escalate when confidence >= 25%", () => {
    const reply = buildGroundedReply(
      makeTriage({
        action: "human_escalate",
        calibrated_confidence: 0.42,
        predicted_intent: "change_pin",
        support_team: "cards_fulfillment",
      }),
      "operational"
    );
    expect(reply).toBe(
      "I heard your request, closest match change PIN. Because confidence is only 42.0%, I've escalated it to cards fulfillment for human review."
    );
    expect(reply.split(/\s+/).length).toBeLessThanOrEqual(32);
    expect(reply).not.toMatch(/POLICY-|Single-label|Raw text|CAL-|T=/i);
  });

  it("formats suspected_oos_review with closest match, confidence, energy, and manual review", () => {
    const reply = buildGroundedReply(
      makeTriage({
        action: "suspected_oos_review",
        predicted_intent: "why_verify_identity",
        calibrated_confidence: 0.2418,
        uncertainty_signals: {
          energy: -2.9834,
          msp_uncertainty: 0.7582,
          margin_uncertainty: 0.9307,
          normalized_entropy: 0.7451,
        },
      }),
      "support"
    );
    expect(reply).toBe(
      "I heard your message, closest banking match why verify identity. Due to low confidence (24.2%) and high energy (-2.98), I've routed it to manual review."
    );
    expect(reply.split(/\s+/).length).toBeLessThanOrEqual(32);
    expect(reply).not.toMatch(/POLICY-|Single-label|Raw text|CAL-|T=/i);
  });

  it("formats PIN, ATM, Apple Pay, and Google Pay friendly labels cleanly", () => {
    const reply = buildGroundedReply(
      makeTriage({
        action: "auto_handle",
        predicted_intent: "atm_support",
        support_team: "card_payments_atm",
        calibrated_confidence: 0.96,
        top1_top2_margin: 0.91,
      }),
      "concise"
    );
    expect(reply).toBe(
      "Understood — this looks like ATM support. At 96.0% confidence with a 91.0% margin, I've auto-routed it to card payments atm."
    );
  });

  it("never hallucinates database/web search or reads boilerplate across all actions & tones", () => {
    const tones = ["concise", "operational", "support"] as const;
    const actions = [
      "auto_handle",
      "clarify_with_top_k",
      "human_escalate",
      "suspected_oos_review",
    ] as const;
    for (const tone of tones) {
      for (const action of actions) {
        const reply = buildGroundedReply(makeTriage({ action }), tone);
        expect(reply.toLowerCase()).not.toMatch(
          /database|web search|searched the web|external web|policy-|single-label|raw text|cal-/
        );
        expect(reply.split(/\s+/).length).toBeLessThanOrEqual(32);
      }
    }
  });
});

describe("shouldSkipDuplicateSpeak", () => {
  it("skips duplicate non-empty run tokens and allows new or empty tokens", () => {
    expect(shouldSkipDuplicateSpeak("1:t-123", "1:t-123")).toBe(true);
    expect(shouldSkipDuplicateSpeak("1:t-123", "2:t-123")).toBe(false);
    expect(shouldSkipDuplicateSpeak("", "")).toBe(false);
  });
});

describe("selectBrowserVoice", () => {
  it("ranks female voices ahead of male voices for English locales", () => {
    const voices = [
      makeVoice("Microsoft David Desktop - English (United States)", "en-US", { default: true }),
      makeVoice("Microsoft Mark - English (United States)", "en-US"),
      makeVoice("Microsoft Zira Desktop - English (United States)", "en-US"),
    ];
    expect(selectBrowserVoice(voices, "en-US")?.name).toBe(
      "Microsoft Zira Desktop - English (United States)"
    );
  });

  it("prefers exact-locale natural female voices (Aria / Sonia / Clara / Neerja)", () => {
    const voices = [
      makeVoice("Microsoft Prabhat Online (Natural) - English (India)", "en-IN", {
        localService: false,
      }),
      makeVoice("Microsoft Sonia Online (Natural) - English (United Kingdom)", "en-GB", {
        localService: false,
      }),
      makeVoice("Microsoft Neerja Online (Natural) - English (India)", "en-IN", {
        localService: false,
      }),
    ];
    expect(selectBrowserVoice(voices, "en-IN")?.name).toBe(
      "Microsoft Neerja Online (Natural) - English (India)"
    );
    expect(selectBrowserVoice(voices, "en-GB")?.name).toBe(
      "Microsoft Sonia Online (Natural) - English (United Kingdom)"
    );
  });

  it("prefers Google UK/US English female voices over male voices", () => {
    const voices = [
      makeVoice("Daniel", "en-GB"),
      makeVoice("Google UK English Male", "en-GB", { localService: false }),
      makeVoice("Google UK English Female", "en-GB", { localService: false }),
    ];
    expect(selectBrowserVoice(voices, "en-GB")?.name).toBe("Google UK English Female");
  });

  it("honors explicit preferredVoiceName override", () => {
    const voices = [
      makeVoice("Microsoft Aria Online (Natural) - English (United States)", "en-US", {
        localService: false,
      }),
      makeVoice("Microsoft David Desktop - English (United States)", "en-US"),
    ];
    expect(
      selectBrowserVoice(
        voices,
        "en-US",
        "Microsoft David Desktop - English (United States)"
      )?.name
    ).toBe("Microsoft David Desktop - English (United States)");
  });

  it("falls back gracefully when no female voice exists and returns null on empty list", () => {
    const voices = [
      makeVoice("French Voice", "fr-FR"),
      makeVoice("Microsoft David", "en-US"),
    ];
    expect(selectBrowserVoice(voices, "en-US")?.name).toBe("Microsoft David");
    expect(selectBrowserVoice([], "en-US")).toBeNull();
  });

  it("uses soft normal cadence defaults and ranks natural neural female voices over desktop ones", () => {
    expect(DEFAULT_BROWSER_TTS_RATE).toBe(0.98);
    expect(DEFAULT_BROWSER_TTS_PITCH).toBe(1.02);

    const usVoices = [
      makeVoice("Microsoft Zira Desktop - English (United States)", "en-US", {
        default: true,
        localService: true,
      }),
      makeVoice("Microsoft Aria Online (Natural) - English (United States)", "en-US", {
        localService: false,
      }),
    ];
    expect(selectBrowserVoice(usVoices, "en-US")?.name).toBe(
      "Microsoft Aria Online (Natural) - English (United States)"
    );

    const inVoices = [
      makeVoice("Microsoft Zira Desktop - English (United States)", "en-US", {
        default: true,
        localService: true,
      }),
      makeVoice("Microsoft Neerja Online (Natural) - English (India)", "en-IN", {
        localService: false,
      }),
    ];
    expect(selectBrowserVoice(inVoices, "en-IN")?.name).toBe(
      "Microsoft Neerja Online (Natural) - English (India)"
    );
  });
});
