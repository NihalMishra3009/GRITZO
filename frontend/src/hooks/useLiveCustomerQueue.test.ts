import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { AppShell } from "../components/common/AppShell";
import {
  type LiveQueueItem,
  markQueueItemProcessedOptimistic,
  normalizeQueueSnapshot,
  transitionQueueItemOptimistic,
} from "./useLiveCustomerQueue";
import { LiveTriagePage } from "../pages/LiveTriagePage";
import {
  filterQueueItems,
  formatHumanIntent,
  formatLanePill,
  formatLangPill,
  formatShortTicketId,
  queueItemToTriageResponse,
} from "../pages/liveQueueFormatters";

const SAMPLE_ITEM: LiveQueueItem = {
  ticket_id: "LIVE-A1B2C3D4",
  created_at: "2026-12-26T08:00:00Z",
  source_lang: "hin_Deva",
  bridge_status: "ok",
  predicted_intent: "lost_or_stolen_card",
  confidence: 0.985,
  routing_lane: "auto_handle",
  routing_target: "fraud_disputes_security",
  reason_code: "high_confidence_clear_margin",
  status: "pending",
  customer_summary:
    "Your request has been received and routed to the appropriate banking support team for immediate handling.",
  timeline: [{ state: "pending", at: "2026-12-26T08:00:00Z" }],
};

describe("useLiveCustomerQueue & Admin Ops queue UI", () => {
  it("supports claim -> escalate -> resolve transitions, formats cards, and maps to active TriageResponse", () => {
    const snap = normalizeQueueSnapshot({ items: [SAMPLE_ITEM] });
    expect(snap.pending_count).toBe(1);

    const claimed = transitionQueueItemOptimistic(snap.items, "LIVE-A1B2C3D4", "claim");
    expect(claimed.items[0].status).toBe("in_review");
    expect(claimed.pending_count).toBe(0);

    const escalated = transitionQueueItemOptimistic(
      claimed.items,
      "LIVE-A1B2C3D4",
      "escalate"
    );
    expect(escalated.items[0].status).toBe("escalated");

    const resolved = markQueueItemProcessedOptimistic(escalated.items, "LIVE-A1B2C3D4");
    expect(resolved.items[0].status).toBe("resolved");

    expect(formatShortTicketId("LIVE-A1B2C3D4")).toBe("#C3D4");
    expect(formatLangPill("hin_Deva")).toBe("HI");
    expect(formatHumanIntent("lost_or_stolen_card")).toBe("Lost Or Stolen Card");
    expect(formatLanePill("auto_handle")).toBe("AUTO");
    expect(filterQueueItems(resolved.items, "resolved")).toHaveLength(1);
    expect(filterQueueItems(resolved.items, "pending")).toHaveLength(0);

    const mapped = queueItemToTriageResponse(SAMPLE_ITEM, "POLICY-BALANCED-980");
    expect(mapped.ticket_id).toBe("LIVE-A1B2C3D4");
    expect(mapped.action).toBe("auto_handle");
    expect(mapped.predicted_intent).toBe("lost_or_stolen_card");
    expect(mapped.calibrated_confidence).toBe(0.985);
    expect(mapped.raw_text_stored).toBe(false);
    expect(mapped.bridge_active).toBe(true);
    expect(mapped.translated_from_script).toBe("devanagari");
    expect(mapped.top_k_candidates[0].intent).toBe("lost_or_stolen_card");
  });

  it("renders live pending count badge in AppShell nav and scannable queue cards in LiveTriagePage", () => {
    const shellHtml = renderToStaticMarkup(
      createElement(AppShell, {
        active: "overview",
        onSelect: () => undefined,
        liveQueuePendingCount: 3,
        children: createElement("div", null, "content"),
      })
    );
    expect(shellHtml).toContain("nav-live-queue-badge");
    expect(shellHtml).toContain(">3<");

    const triageHtml = renderToStaticMarkup(
      createElement(LiveTriagePage, {
        liveQueue: {
          items: [SAMPLE_ITEM],
          pendingCount: 1,
          connected: true,
          processingId: null,
          error: null,
          transitionTicket: async () => undefined,
          clearResolved: async () => undefined,
          markProcessed: async () => undefined,
          refresh: async () => undefined,
        },
      })
    );
    expect(triageHtml).toContain("Incoming Customer Queue");
    expect(triageHtml).toContain("1 pending");
    expect(triageHtml).toContain("SSE Live");
    expect(triageHtml).toContain("#C3D4");
    expect(triageHtml).toContain("Lost Or Stolen Card");
    expect(triageHtml).toContain(">Run<");
    expect(triageHtml).not.toContain("Start Review");
    expect(triageHtml).not.toContain("Auto-focus new tickets");
  });
});
