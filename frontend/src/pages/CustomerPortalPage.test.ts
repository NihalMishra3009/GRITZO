import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { CustomerPortalPage } from "./CustomerPortalPage";
import {
  applyTicketUpdateToMessages,
  createInitialGreetingMessage,
  formatCustomerShortRef,
  mapActionToCustomerStatus,
  submitCustomerQuery,
  toCustomerConfirmation,
} from "./customerPortalState";

describe("CustomerPortalPage & customerPortalState", () => {
  it("submits customer query to /api/voice/turn with persist_ticket=true, tone=support, source=customer", async () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        ticket_id: "LIVE-CUST0001",
        model_response:
          "Your request has been received and routed to the appropriate banking support team for immediate handling.",
        routing_decision: {
          action: "auto_handle",
          predicted_intent: "request_refund",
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
    expect(confirmation.statusLabel).toBe("Resolved / guidance sent");
    expect(confirmation.replyMessage).not.toContain("request_refund");
    expect(confirmation.replyMessage).not.toContain("97.4%");
  });

  it("maps internal actions, strips leaked telemetry, and updates SSE status in chat messages", () => {
    expect(mapActionToCustomerStatus("auto_handle").statusLabel).toBe(
      "Resolved / guidance sent"
    );
    expect(mapActionToCustomerStatus("clarify_with_top_k").statusLabel).toBe(
      "Needs a quick clarification"
    );
    expect(mapActionToCustomerStatus("human_escalate").statusLabel).toBe(
      "Logged for a specialist to review"
    );

    const sanitized = toCustomerConfirmation({
      ticket_id: "LIVE-9999",
      model_response:
        "Closest match request_refund at 31.2% confidence and energy -3.45.",
      routing_decision: { action: "suspected_oos_review" },
    });
    expect(sanitized.replyMessage).not.toContain("request_refund");
    expect(sanitized.replyMessage).not.toContain("31.2%");

    const updated = applyTicketUpdateToMessages(
      [
        createInitialGreetingMessage(),
        {
          id: "a1",
          role: "assistant",
          text: sanitized.replyMessage,
          ticketId: "LIVE-9999",
          statusLabel: sanitized.statusLabel,
          statusTone: sanitized.statusTone,
          liveState: "pending",
          timeline: [{ state: "pending", at: "2026-12-26T08:00:00Z" }],
        },
      ],
      "LIVE-9999",
      "resolved",
      [
        { state: "pending", at: "2026-12-26T08:00:00Z" },
        { state: "resolved", at: "2026-12-26T08:01:00Z" },
      ]
    );
    expect(updated[1].liveState).toBe("resolved");
    expect(updated[1].statusLabel).toBe("Resolved by support");
  });

  it("renders ChatGPT-style thread and 4-step tracker without internal taxonomy or telemetry", () => {
    const html = renderToStaticMarkup(
      createElement(CustomerPortalPage, {
        initialMessages: [
          createInitialGreetingMessage(),
          { id: "u1", role: "user", text: "My card was lost today" },
          {
            id: "a1",
            role: "assistant",
            text: "Thank you for reaching out. Your request has been logged for a banking specialist to review and follow up.",
            ticketId: "LIVE-4242",
            statusLabel: "Being reviewed by support",
            statusTone: "clarify",
            liveState: "in_review",
            timeline: [
              { state: "pending", at: "2026-12-26T08:00:00Z" },
              { state: "in_review", at: "2026-12-26T08:01:00Z" },
            ],
          },
        ],
        onSwitchToAdmin: () => undefined,
      })
    );

    expect(html).toContain("customer-chat-thread");
    expect(html).toContain("Hello! How can I help you with your banking request today?");
    expect(html).toContain("My card was lost today");
    expect(html).toContain("#4242");
    expect(html).toContain("Being reviewed by support");
    expect(html).toContain("customer-live-tracker");
    expect(html).toContain("Received");
    expect(html).toContain("Being Reviewed");
    expect(html).toContain("Specialist Escalated");
    expect(html).toContain("Resolved");
    expect(html).toContain("English");
    expect(html).toContain("Hindi");
    expect(html).toContain("Marathi");
    expect(html).toContain("New Chat");
    expect(html).toContain("Admin Ops");
    expect(html).toContain("Start voice input");
    expect(html).toContain("Speak");
    expect(html).not.toContain("request_refund");
    expect(html).not.toContain("calibrated_confidence");
    expect(html).not.toContain("normalized_entropy");
    expect(html).not.toContain("bridge_status");
    expect(html).not.toContain("OOS Energy");
  });
});
