import { describe, expect, it } from "vitest";
import {
  BANKING77_CUSTOMER_MAP,
  buildCustomerPortalReply,
  hasDevanagariScript,
  isSimpleGreeting,
  resolveCustomerIntentMeta,
  resolveDevanagariSrcLang,
} from "./customerIntentMap";

describe("customerIntentMap", () => {
  it("maps all 77 BANKING77 intents to clean English categories and sectors without snake_case leaks", () => {
    const entries = Object.entries(BANKING77_CUSTOMER_MAP);
    expect(entries).toHaveLength(77);

    for (const [intent] of entries) {
      const { category, sector } = resolveCustomerIntentMeta(intent);
      expect(category.length).toBeGreaterThan(2);
      expect(sector.length).toBeGreaterThan(2);
      expect(category).not.toMatch(/[a-z]+_[a-z]+/);
      expect(sector).not.toMatch(/[a-z]+_[a-z]+/);
    }

    // Check case/punctuation variants from label_map.json
    expect(resolveCustomerIntentMeta("Refund_not_showing_up").category).toBe(
      "Missing Refund"
    );
    expect(resolveCustomerIntentMeta("reverted_card_payment?").category).toBe(
      "Reverted Card Payment"
    );
  });

  it("formats localized in-scope replies for en-IN, hi-IN, and mr-IN", () => {
    const en = buildCustomerPortalReply({
      transcript: "I lost my debit card",
      locale: "en-IN",
      action: "auto_handle",
      predictedIntent: "lost_or_stolen_card",
      supportTeam: "fraud_disputes_security",
      calibratedConfidence: 0.96,
    });
    expect(en).toBe(
      "Your request comes under Lost or Stolen Card and has been forwarded to the Fraud, Disputes & Security team."
    );

    const hi = buildCustomerPortalReply({
      transcript: "मेरा कार्ड खो गया है",
      locale: "hi-IN",
      action: "clarify_with_top_k",
      predictedIntent: "lost_or_stolen_card",
      supportTeam: "fraud_disputes_security",
      calibratedConfidence: 0.89,
    });
    expect(hi).toContain("Lost or Stolen Card");
    expect(hi).toContain("Fraud, Disputes & Security");
    expect(hi).toContain("आपकी रिक्वेस्ट");

    const mr = buildCustomerPortalReply({
      transcript: "माझे कार्ड हरवले आहे",
      locale: "mr-IN",
      action: "auto_handle",
      predictedIntent: "lost_or_stolen_card",
      supportTeam: "fraud_disputes_security",
      calibratedConfidence: 0.91,
    });
    expect(mr).toContain("तुमची विनंती");
    expect(mr).not.toContain("lost_or_stolen_card");
  });

  it("returns invalid/out-of-scope copy on abstention without leaking unconfirmed request_refund", () => {
    const oosEn = buildCustomerPortalReply({
      transcript: "apple",
      locale: "en-IN",
      action: "suspected_oos_review",
      predictedIntent: "request_refund",
      calibratedConfidence: 0.19,
    });
    expect(oosEn).toBe(
      "Invalid or out-of-scope request. This doesn't match a banking support topic, so it has been sent to the General Review team."
    );
    expect(oosEn).not.toContain("request_refund");
    expect(oosEn).not.toContain("Refund Request");

    const abstainedHi = buildCustomerPortalReply({
      transcript: "मुझे सेब चाहिए।",
      locale: "hi-IN",
      action: "human_escalate",
      predictedIntent: "request_refund",
      calibratedConfidence: 0.064,
      reasonCode: "very_low_confidence",
    });
    expect(abstainedHi).toContain("आउट-ऑफ़-स्कोप");
    expect(abstainedHi).not.toContain("request_refund");
    expect(abstainedHi).not.toContain("Refund Request");

    const oosMr = buildCustomerPortalReply({
      transcript: "आज पाऊस पडेल का",
      locale: "mr-IN",
      action: "suspected_oos_review",
      predictedIntent: "country_support",
      calibratedConfidence: 0.12,
    });
    expect(oosMr).toContain("आउट-ऑफ-स्कोप");
  });

  it("returns friendly guidance prompt for simple greetings", () => {
    expect(isSimpleGreeting("hi")).toBe(true);
    expect(isSimpleGreeting("Hello!")).toBe(true);
    expect(isSimpleGreeting("नमस्ते")).toBe(true);
    expect(isSimpleGreeting("नमस्कार।")).toBe(true);
    expect(isSimpleGreeting("I lost my card")).toBe(false);

    const enGreeting = buildCustomerPortalReply({
      transcript: "Hello!",
      locale: "en-IN",
      action: "human_escalate",
      predictedIntent: "age_limit",
      calibratedConfidence: 0.15,
    });
    expect(enGreeting).toContain("Please describe your banking issue");
    expect(enGreeting).not.toContain("Specialist");

    const hiGreeting = buildCustomerPortalReply({
      transcript: "नमस्ते",
      locale: "hi-IN",
    });
    expect(hiGreeting).toContain("कृपया अपनी बैंकिंग समस्या लिखें");
  });

  it("auto-detects Devanagari script even when en-IN is selected", () => {
    expect(hasDevanagariScript("मेरा क्रेडिट कार्ड का प्रॉब्लम है")).toBe(true);
    expect(hasDevanagariScript("I lost my card")).toBe(false);

    expect(resolveDevanagariSrcLang("मेरा क्रेडिट कार्ड का प्रॉब्लम है", "en-IN")).toBe(
      "hin_Deva"
    );
    expect(resolveDevanagariSrcLang("माझ्या क्रेडिट कार्डची समस्या आहे", "mr-IN")).toBe(
      "mar_Deva"
    );
    expect(resolveDevanagariSrcLang("I lost my card", "en-IN")).toBe("eng_Latn");
  });

  it("separates vague or typo banking queries from true out-of-scope inputs on abstention", () => {
    const lostWallet = buildCustomerPortalReply({
      transcript: "i have lost my wallet",
      locale: "en-IN",
      action: "human_escalate",
      predictedIntent: "lost_or_stolen_card",
      calibratedConfidence: 0.14,
      reasonCode: "very_low_confidence",
    });
    expect(lostWallet).toBe(
      "Your request comes under Lost or Stolen Card and has been forwarded to the Fraud, Disputes & Security team."
    );

    const typoCard = buildCustomerPortalReply({
      transcript: "hi i have a issue with credit acrd",
      locale: "en-IN",
      action: "suspected_oos_review",
      predictedIntent: "card_not_working",
      calibratedConfidence: 0.18,
    });
    expect(typoCard).toBe(
      "Your request comes under Card Services and has been forwarded to the Card Services team."
    );

    const txIssue = buildCustomerPortalReply({
      transcript: "transaction issue",
      locale: "en-IN",
      action: "human_escalate",
      predictedIntent: "pending_transfer",
      calibratedConfidence: 0.12,
      reasonCode: "very_low_confidence",
    });
    expect(txIssue).toBe(
      "Your request comes under Transfers & Payments and has been forwarded to the Transfers & Payments team."
    );

    const trueOosTranslated = buildCustomerPortalReply({
      transcript: "मुझे सेब चाहिए।",
      translatedEnglish: "I want an apple.",
      locale: "en-IN",
      action: "suspected_oos_review",
      predictedIntent: "request_refund",
      calibratedConfidence: 0.08,
    });
    expect(trueOosTranslated).toBe(
      "Invalid or out-of-scope request. This doesn't match a banking support topic, so it has been sent to the General Review team."
    );
  });
});
