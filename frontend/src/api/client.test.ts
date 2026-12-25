import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, apiClient } from "./client";

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("apiClient", () => {
  it("builds filtered batch export URLs correctly", () => {
    const url = apiClient.batchExportUrl("batch-123", "csv", {
      action: "human_escalate",
      risk_tier: "high",
      team: undefined,
    });
    expect(url).toBe(
      "/api/v1/batches/batch-123/export?format=csv&action=human_escalate&risk_tier=high"
    );
  });

  it("omits empty query params in listQueue", async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ items: [], total: 0, limit: 20, offset: 0 }),
    });
    vi.stubGlobal("fetch", fetchMock);

    await apiClient.listQueue({ status: "", team: "fx_currency", limit: 20, offset: 0 });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock.mock.calls[0][0]).toBe("/api/v1/queue?team=fx_currency&limit=20&offset=0");
  });

  it("parses backend ErrorResponse envelope into ApiError", async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: false,
      status: 409,
      json: async () => ({
        error: {
          code: "http_409",
          message: "Invalid ticket status transition.",
        },
      }),
    });
    vi.stubGlobal("fetch", fetchMock);

    await expect(
      apiClient.submitReview("tid-1", { decision: "confirm" })
    ).rejects.toMatchObject({
      name: "ApiError",
      status: 409,
      code: "http_409",
      message: "Invalid ticket status transition.",
    } satisfies Partial<ApiError>);
  });

  it("sends FormData without overriding Content-Type on uploadBatch", async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        batch_id: "b-1",
        total_rows: 1,
        processed_rows: 1,
        failed_rows: 0,
      }),
    });
    vi.stubGlobal("fetch", fetchMock);

    const file = new File(["text\nhello\n"], "sample.csv", { type: "text/csv" });
    await apiClient.uploadBatch(file, "text");
    const init = fetchMock.mock.calls[0][1] as RequestInit;
    const headers = init.headers as Record<string, string>;
    expect(init.body).toBeInstanceOf(FormData);
    expect(headers["Content-Type"]).toBeUndefined();
  });

  it("aligns apiClient calls with the /api/v1 endpoint contract", async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({}),
    });
    vi.stubGlobal("fetch", fetchMock);

    await apiClient.getHealth();
    await apiClient.getOverview();
    await apiClient.runTriage({ text: "Activate my card", persist_ticket: false });
    await apiClient.getRoutingConfig();
    await apiClient.updateRoutingConfig("balanced", true);
    await apiClient.listQueue({ status: "all", limit: 20 });
    await apiClient.getQueueTicket("tid-42");
    await apiClient.submitReview("tid-42", { decision: "resolve", reviewer_note: "ok" });
    await apiClient.listBatches(50, 0);
    await apiClient.getBatchDetail("bid-7", { limit: 100 });
    await apiClient.getModelIntelligence();

    const calls = fetchMock.mock.calls.map(([url, init]) => ({
      url: String(url),
      method: (init as RequestInit | undefined)?.method ?? "GET",
      headers: ((init as RequestInit | undefined)?.headers ?? {}) as Record<string, string>,
    }));

    expect(calls.map((c) => `${c.method} ${c.url}`)).toEqual([
      "GET /api/v1/health",
      "GET /api/v1/overview",
      "POST /api/v1/triage",
      "GET /api/v1/config/routing",
      "PUT /api/v1/config/routing",
      "GET /api/v1/queue?status=all&limit=20",
      "GET /api/v1/queue/tid-42",
      "PATCH /api/v1/queue/tid-42/review",
      "GET /api/v1/batches?limit=50&offset=0",
      "GET /api/v1/batches/bid-7?limit=100",
      "GET /api/v1/model-intelligence",
    ]);

    for (const c of calls) {
      expect(c.headers["Accept"]).toBe("application/json");
      if (["POST", "PUT", "PATCH"].includes(c.method)) {
        expect(c.headers["Content-Type"]).toBe("application/json");
      }
    }
  });

  it("smoke-checks Live Triage privacy flag and clean batch export URLs", async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ raw_text_stored: false, action: "auto_handle" }),
    });
    vi.stubGlobal("fetch", fetchMock);

    const res = await apiClient.runTriage({ text: "Check my balance", persist_ticket: false });
    expect(res.raw_text_stored).toBe(false);
    expect(fetchMock.mock.calls[0][0]).toBe("/api/v1/triage");
    expect(JSON.parse(String((fetchMock.mock.calls[0][1] as RequestInit).body))).toEqual({
      text: "Check my balance",
      persist_ticket: false,
    });

    expect(
      apiClient.batchExportUrl("b-9", "json", { action: "", team: undefined, risk_tier: "high" })
    ).toBe("/api/v1/batches/b-9/export?format=json&risk_tier=high");
    expect(apiClient.batchExportUrl("b-9", "csv", { action: "" })).toBe(
      "/api/v1/batches/b-9/export?format=csv"
    );
  });
});
