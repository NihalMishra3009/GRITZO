import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { CustomerPortalPage } from "./CustomerPortalPage";
import {
  createInitialGreetingMessage,
  formatCustomerShortRef,
  mapActionToCustomerStatus,
  shouldAutoSubmitCustomerStt,
  submitCustomerQuery,
  toCustomerConfirmation,
} from "./customerPortalState";

describe("CustomerPortalPage & customerPortalState", () => {
  it("submits customer query to /api/voice/turn and returns mapped sector reply without snake_case leaks", async () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        ticket_id: "LIVE-CUST0001",
        translated_english: "My refund has not arrived yet.",
        model_response: "Internal ignored.",
        routing_decision: {
          action: "auto_handle",
          predicted_intent: "request_refund",
          support_team: "billing_disputes",
          calibrated_confidence: 0.974,
          normalized_entropy: 0.05,
          energy: -8.12,
        },
      }),
    });

    const confirmation = await submitCustomerQuery({
      transcript: "मेरा रिफंड अभी तक नहीं आया",
      language: "hi-IN",
      fetchImpl: mockFetch as unknown as typeof fetch,
    });

    expect(mockFetch).toHaveBeenCalledTimes(1);
    const [url, init] = mockFetch.mock.calls[0] as [string, RequestInit];
    expect(url).toBe("/api/voice/turn");
    expect(JSON.parse(String(init.body))).toEqual({
      transcript: "मेरा रिफंड अभी तक नहीं आया",
      src_lang: "hin_Deva",
      persist_ticket: true,
      tone: "support",
      source: "customer",
    });

    expect(confirmation.ticketId).toBe("LIVE-CUST0001");
    expect(formatCustomerShortRef(confirmation.ticketId)).toBe("#0001");
    expect(confirmation.translatedEnglish).toBe("My refund has not arrived yet.");
    expect(confirmation.replyMessage).toBe(
      "Your request comes under Refund Request and has been forwarded to the Billing & Fees team."
    );
    expect(confirmation.replyMessage).not.toContain("request_refund");
    expect(confirmation.replyMessage).not.toContain("97.4%");

    // Auto-detects Devanagari even when en-IN is active
    await submitCustomerQuery({
      transcript: "मेरा क्रेडिट कार्ड का प्रॉब्लम है",
      language: "en-IN",
      fetchImpl: mockFetch as unknown as typeof fetch,
    });
    const [, init2] = mockFetch.mock.calls[1] as [string, RequestInit];
    expect(JSON.parse(String(init2.body)).src_lang).toBe("hin_Deva");
  });

  it("handles simple greetings without logging a ticket and hides unconfirmed OOS matches", async () => {
    const mockFetch = vi.fn();
    const greeting = await submitCustomerQuery({
      transcript: "Hello!",
      language: "en-IN",
      fetchImpl: mockFetch as unknown as typeof fetch,
    });
    expect(mockFetch).not.toHaveBeenCalled();
    expect(greeting.replyMessage).toContain("Please describe your banking issue");

    expect(mapActionToCustomerStatus("auto_handle").statusLabel).toBe(
      "Resolved / guidance sent"
    );
    const oos = toCustomerConfirmation(
      {
        ticket_id: "LIVE-9999",
        routing_decision: {
          action: "suspected_oos_review",
          predicted_intent: "request_refund",
          calibrated_confidence: 0.08,
        },
      },
      { transcript: "मुझे सेब चाहिए।", locale: "hi-IN" }
    );
    expect(oos.replyMessage).toContain("Invalid or out-of-scope request");
    expect(oos.replyMessage).not.toContain("request_refund");
    expect(oos.replyMessage).not.toContain("Refund Request");

    expect(shouldAutoSubmitCustomerStt("card")).toBe(false);
    expect(shouldAutoSubmitCustomerStt("hi")).toBe(false);
    expect(shouldAutoSubmitCustomerStt("I lost my card")).toBe(true);
  });

  it("renders mobile phone frame, send icon, and omits orb strip, status/step strip, and telemetry", () => {
    const html = renderToStaticMarkup(
      createElement(CustomerPortalPage, {
        initialMessages: [
          createInitialGreetingMessage(),
          { id: "u1", role: "user", text: "My card was lost today" },
          {
            id: "a1",
            role: "assistant",
            text: "Your request comes under Lost or Stolen Card and has been forwarded to the Fraud, Disputes & Security team.",
            translatedEnglish: "My card was lost today.",
          },
        ],
        onSwitchToAdmin: () => undefined,
      })
    );

    expect(html).toContain("customer-phone-frame");
    expect(html).toContain("max-w-[430px]");
    expect(html).toContain("customer-bg-orb");
    expect(html).toContain("customer-translated-en");
    expect(html).toContain("EN: My card was lost today.");
    expect(html).toContain("customer-bg-orb");
    expect(html).toContain("opacity-45");
    expect(html).toContain("Refresh chat");
    expect(html).toContain("Admin Ops");
    expect(html).toContain("Start voice input");
    expect(html).toContain("Submit Query");
    expect(html).toContain("#007ACC");

    // Orb strip pill and step/status strip must stay removed
    expect(html).not.toContain("Ready ·");
    expect(html).not.toContain("customer-live-tracker");
    expect(html).not.toContain("Being Reviewed");
    expect(html).not.toContain("Specialist Escalated");
    expect(html).not.toContain("New Chat");
    expect(html).not.toContain(">Speak<");
    expect(html).not.toContain(">Send<");

    // No internal telemetry leaks
    expect(html).not.toContain("request_refund");
    expect(html).not.toContain("calibrated_confidence");
    expect(html).not.toContain("normalized_entropy");
    expect(html).not.toContain("bridge_status");
    expect(html).not.toContain("OOS Energy");
  });
});
