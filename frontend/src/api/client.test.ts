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
});
