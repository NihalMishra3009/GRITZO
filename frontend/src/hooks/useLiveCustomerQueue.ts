import { useCallback, useEffect, useRef, useState } from "react";

export type LiveQueueStatus = "pending" | "in_review" | "escalated" | "resolved";
export type TransitionAction = "claim" | "escalate" | "resolve";

export interface LiveQueueTimelineEntry {
  state: LiveQueueStatus;
  at: string;
  note?: string;
}

export interface LiveQueueItem {
  ticket_id: string;
  created_at: string;
  source_lang: string;
  bridge_status: "ok" | "fallback_raw" | "degraded_offline";
  predicted_intent: string;
  confidence: number;
  routing_lane: string;
  routing_target: string;
  reason_code: string;
  status: LiveQueueStatus;
  customer_summary: string | null;
  timeline?: LiveQueueTimelineEntry[];
}

export interface LiveQueueSnapshot {
  items: LiveQueueItem[];
  pending_count: number;
  total_count: number;
}

export interface UseLiveCustomerQueueResult {
  items: LiveQueueItem[];
  pendingCount: number;
  connected: boolean;
  processingId: string | null;
  error: string | null;
  transitionTicket: (
    ticketId: string,
    action: TransitionAction,
    note?: string
  ) => Promise<void>;
  clearResolved: () => Promise<void>;
  markProcessed: (ticketId: string) => Promise<void>;
  refresh: () => Promise<void>;
}

const ACTION_TO_STATUS: Record<TransitionAction, LiveQueueStatus> = {
  claim: "in_review",
  escalate: "escalated",
  resolve: "resolved",
};

export function normalizeQueueSnapshot(
  raw: Partial<LiveQueueSnapshot> | null | undefined
): LiveQueueSnapshot {
  const items = Array.isArray(raw?.items) ? raw.items : [];
  const pending_count =
    typeof raw?.pending_count === "number"
      ? raw.pending_count
      : items.filter((item) => item.status === "pending").length;
  return {
    items,
    pending_count,
    total_count: typeof raw?.total_count === "number" ? raw.total_count : items.length,
  };
}

export function transitionQueueItemOptimistic(
  items: LiveQueueItem[],
  ticketId: string,
  action: TransitionAction
): LiveQueueSnapshot {
  const nextStatus = ACTION_TO_STATUS[action];
  const nextItems = items.map((item) =>
    item.ticket_id === ticketId ? { ...item, status: nextStatus } : item
  );
  return {
    items: nextItems,
    pending_count: nextItems.filter((item) => item.status === "pending").length,
    total_count: nextItems.length,
  };
}

export function markQueueItemProcessedOptimistic(
  items: LiveQueueItem[],
  ticketId: string
): LiveQueueSnapshot {
  return transitionQueueItemOptimistic(items, ticketId, "resolve");
}

export function useLiveCustomerQueue({
  enabled = true,
  pollIntervalMs = 2000,
}: {
  enabled?: boolean;
  pollIntervalMs?: number;
} = {}): UseLiveCustomerQueueResult {
  const [items, setItems] = useState<LiveQueueItem[]>([]);
  const [pendingCount, setPendingCount] = useState(0);
  const [connected, setConnected] = useState(false);
  const [processingId, setProcessingId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const mountedRef = useRef(true);

  const applySnapshot = useCallback((raw: Partial<LiveQueueSnapshot>) => {
    if (!mountedRef.current) return;
    const normalized = normalizeQueueSnapshot(raw);
    setItems(normalized.items);
    setPendingCount(normalized.pending_count);
    setError(null);
  }, []);

  const refresh = useCallback(async () => {
    try {
      const res = await fetch("/api/voice/queue", {
        headers: { Accept: "application/json" },
        cache: "no-store",
      });
      if (!res.ok) return;
      const data = (await res.json()) as Partial<LiveQueueSnapshot>;
      applySnapshot(data);
    } catch {
      // Ignore transient poll errors during server restarts.
    }
  }, [applySnapshot]);

  const transitionTicket = useCallback(
    async (ticketId: string, action: TransitionAction, note?: string) => {
      setProcessingId(ticketId);
      setError(null);
      try {
        const res = await fetch(
          `/api/voice/queue/${encodeURIComponent(ticketId)}/transition`,
          {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              Accept: "application/json",
            },
            body: JSON.stringify({ action, note }),
          }
        );
        if (!res.ok) {
          throw new Error(`HTTP ${res.status}`);
        }
        const data = (await res.json()) as Partial<LiveQueueSnapshot>;
        applySnapshot(data);
      } catch (err) {
        setError(
          err instanceof Error
            ? `Could not update ${ticketId} (${err.message}).`
            : `Could not update ${ticketId}.`
        );
      } finally {
        if (mountedRef.current) {
          setProcessingId(null);
        }
      }
    },
    [applySnapshot]
  );

  const clearResolved = useCallback(async () => {
    setError(null);
    try {
      const res = await fetch("/api/voice/queue/clear-resolved", {
        method: "POST",
        headers: { Accept: "application/json" },
      });
      if (!res.ok) return;
      const data = (await res.json()) as Partial<LiveQueueSnapshot>;
      applySnapshot(data);
    } catch {
      // Ignore transient clear errors.
    }
  }, [applySnapshot]);

  const markProcessed = useCallback(
    async (ticketId: string) => {
      await transitionTicket(ticketId, "resolve");
    },
    [transitionTicket]
  );

  useEffect(() => {
    mountedRef.current = true;
    if (!enabled) {
      return () => {
        mountedRef.current = false;
      };
    }

    let pollTimer: number | null = null;
    let source: EventSource | null = null;

    const startPollingFallback = () => {
      if (pollTimer !== null) return;
      void refresh();
      pollTimer = window.setInterval(() => {
        void refresh();
      }, pollIntervalMs);
    };

    const stopPollingFallback = () => {
      if (pollTimer !== null) {
        window.clearInterval(pollTimer);
        pollTimer = null;
      }
    };

    if (typeof EventSource !== "undefined") {
      source = new EventSource("/api/voice/queue/stream");
      source.addEventListener("queue", (event) => {
        try {
          const parsed = JSON.parse(
            (event as MessageEvent<string>).data
          ) as Partial<LiveQueueSnapshot>;
          setConnected(true);
          stopPollingFallback();
          applySnapshot(parsed);
        } catch {
          // Ignore malformed event payloads.
        }
      });
      source.onopen = () => {
        if (mountedRef.current) {
          setConnected(true);
          stopPollingFallback();
        }
      };
      source.onerror = () => {
        if (mountedRef.current) {
          setConnected(false);
          startPollingFallback();
        }
      };
    } else {
      startPollingFallback();
    }

    return () => {
      mountedRef.current = false;
      stopPollingFallback();
      if (source) {
        source.close();
      }
    };
  }, [applySnapshot, enabled, pollIntervalMs, refresh]);

  return {
    items,
    pendingCount,
    connected,
    processingId,
    error,
    transitionTicket,
    clearResolved,
    markProcessed,
    refresh,
  };
}
