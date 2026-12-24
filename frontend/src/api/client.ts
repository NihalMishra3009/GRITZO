import type {
  ApiErrorEnvelope,
  HealthResponse,
  OverviewResponse,
  PolicyMode,
  RoutingConfigResponse,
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
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      Accept: "application/json",
      ...(init?.body ? { "Content-Type": "application/json" } : {}),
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
};
