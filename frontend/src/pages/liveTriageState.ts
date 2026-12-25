import { ApiError } from "../api/client";
import type { TriageResponse } from "../api/types";

/**
 * Ephemeral in-memory session record pairing the submitted query string with
 * its live triage response. Never persisted to localStorage, cookies, or DB
 * when INTENTFIT_STORE_RAW_TEXT=false.
 */
export interface SessionRun {
  query: string;
  response: TriageResponse;
}

export function buildSessionRun(rawQuery: string, response: TriageResponse): SessionRun {
  return {
    query: rawQuery.trim(),
    response,
  };
}

export function upsertSessionRuns(
  prev: ReadonlyArray<SessionRun>,
  next: SessionRun,
  maxItems = 6
): SessionRun[] {
  return [
    next,
    ...prev.filter((item) => item.response.text_sha256 !== next.response.text_sha256),
  ].slice(0, maxItems);
}

export function resolveVoiceStopDecision({
  capturedTranscript,
  autoSubmitOnStop,
  isSubmitting,
}: {
  capturedTranscript: string;
  autoSubmitOnStop: boolean;
  isSubmitting: boolean;
}): { shouldSubmit: boolean; query: string } {
  const query = capturedTranscript.trim();
  if (!autoSubmitOnStop || isSubmitting || !query) {
    return { shouldSubmit: false, query: "" };
  }
  return { shouldSubmit: true, query };
}

export function formatTriageError(err: unknown): string {
  if (err instanceof ApiError) {
    return `${err.message} (HTTP ${err.status})`;
  }
  if (err instanceof Error && err.message.trim()) {
    return err.message;
  }
  return "Inference request failed. Please verify the backend is running on :8000.";
}
