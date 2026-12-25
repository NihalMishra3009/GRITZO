import { apiClient } from "./client";
import type { ModelIntelligenceSnapshot } from "./types";

/**
 * Lightweight client-side cache for the STATIC Phase 1–5D validation snapshot ONLY.
 * Never cache live PostgreSQL operational endpoints (/overview, /queue, /triage,
 * /batches, /routing-config, /health).
 */
let cachedSnapshot: ModelIntelligenceSnapshot | null = null;
let inflightSnapshot: Promise<ModelIntelligenceSnapshot> | null = null;

export async function getCachedModelIntelligence(
  forceRefresh = false
): Promise<ModelIntelligenceSnapshot> {
  if (!forceRefresh && cachedSnapshot) {
    return cachedSnapshot;
  }
  if (!forceRefresh && inflightSnapshot) {
    return inflightSnapshot;
  }
  const req = apiClient
    .getModelIntelligence()
    .then((snap) => {
      cachedSnapshot = snap;
      return snap;
    })
    .finally(() => {
      inflightSnapshot = null;
    });
  inflightSnapshot = req;
  return req;
}

export function clearModelIntelligenceCache(): void {
  cachedSnapshot = null;
  inflightSnapshot = null;
}
