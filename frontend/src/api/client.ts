import type {
  ApiErrorEnvelope,
  BatchDetailResponse,
  BatchListResponse,
  BatchSummary,
  HealthResponse,
  ModelIntelligenceSnapshot,
  OverviewResponse,
  PolicyMode,
  QueueListResponse,
  ReviewActionResponse,
  ReviewRequest,
  RoutingConfigResponse,
  TicketDetailResponse,
  TriageRequest,
  TriageResponse,
} from "./types";

export class ApiError extends Error {
  status: number;
  code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

const API_BASE = "/api/v1";

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const isFormData = init?.body instanceof FormData;
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      Accept: "application/json",
      ...(!isFormData && init?.body ? { "Content-Type": "application/json" } : {}),
      ...init?.headers,
    },
  });

  if (!res.ok) {
    let code = `http_${res.status}`;
    let message = `Request failed (${res.status}).`;
    try {
      const body = (await res.json()) as Partial<ApiErrorEnvelope>;
      if (body.error?.code) code = body.error.code;
      if (body.error?.message) message = body.error.message;
    } catch {
      // Keep default status error message.
    }
    throw new ApiError(res.status, code, message);
  }
  return (await res.json()) as T;
}

export const apiClient = {
  getHealth: () => requestJson<HealthResponse>("/health"),
  getOverview: () => requestJson<OverviewResponse>("/overview"),
  runTriage: (payload: TriageRequest) =>
    requestJson<TriageResponse>("/triage", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getRoutingConfig: () => requestJson<RoutingConfigResponse>("/config/routing"),
  updateRoutingConfig: (mode: PolicyMode, highRiskProtectionEnabled: boolean) =>
    requestJson<RoutingConfigResponse>("/config/routing", {
      method: "PUT",
      body: JSON.stringify({
        mode,
        high_risk_protection_enabled: highRiskProtectionEnabled,
      }),
    }),
  listQueue: (params: Record<string, string | number | undefined>) => {
    const qs = new URLSearchParams();
    for (const [k, v] of Object.entries(params)) {
      if (v !== undefined && v !== "") qs.set(k, String(v));
    }
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return requestJson<QueueListResponse>(`/queue${suffix}`);
  },
  getQueueTicket: (ticketId: string) => requestJson<TicketDetailResponse>(`/queue/${ticketId}`),
  submitReview: (ticketId: string, payload: ReviewRequest) =>
    requestJson<ReviewActionResponse>(`/queue/${ticketId}/review`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  uploadBatch: (file: File, textColumn: string) => {
    const form = new FormData();
    form.append("file", file);
    form.append("text_column", textColumn);
    return requestJson<BatchSummary>("/batches", { method: "POST", body: form });
  },
  listBatches: (limit = 50, offset = 0) =>
    requestJson<BatchListResponse>(`/batches?limit=${limit}&offset=${offset}`),
  getBatchDetail: (
    batchId: string,
    params?: Record<string, string | number | undefined>
  ) => {
    const qs = new URLSearchParams();
    for (const [k, v] of Object.entries(params ?? {})) {
      if (v !== undefined && v !== "") qs.set(k, String(v));
    }
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return requestJson<BatchDetailResponse>(`/batches/${batchId}${suffix}`);
  },
  batchExportUrl: (
    batchId: string,
    format: "csv" | "json",
    params?: Record<string, string | undefined>
  ) => {
    const qs = new URLSearchParams({ format });
    for (const [k, v] of Object.entries(params ?? {})) {
      if (v) qs.set(k, v);
    }
    return `${API_BASE}/batches/${batchId}/export?${qs.toString()}`;
  },
  getModelIntelligence: () =>
    requestJson<ModelIntelligenceSnapshot>("/model-intelligence"),
};
