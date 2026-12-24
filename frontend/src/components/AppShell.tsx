import type { ReactNode } from "react";
import type { HealthResponse } from "../api/types";

export type NavKey =
  | "overview"
  | "triage"
  | "queue"
  | "batches"
  | "intelligence"
  | "routing";

const NAV_ITEMS: { key: NavKey; label: string; badge?: string }[] = [
  { key: "overview", label: "Overview" },
  { key: "triage", label: "Live Triage" },
  { key: "routing", label: "Routing Config" },
  { key: "queue", label: "Review Queue", badge: "6D" },
  { key: "batches", label: "Batch Processing", badge: "6D" },
  { key: "intelligence", label: "Model Intelligence", badge: "6D" },
];

export function AppShell({
  active,
  onSelect,
  health,
  children,
}: {
  active: NavKey;
  onSelect: (key: NavKey) => void;
  health: HealthResponse | null;
  children: ReactNode;
}) {
  const ready = Boolean(health?.model_loaded && health?.db_connected);

  return (
    <div className="flex min-h-screen bg-slate-50 text-slate-900">
      <aside className="flex w-64 shrink-0 flex-col border-r border-slate-200 bg-slate-900 text-slate-100">
        <div className="border-b border-slate-800 px-5 py-5">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-emerald-500 font-bold text-slate-950">
              IF
            </div>
            <div>
              <p className="text-sm font-semibold tracking-tight text-white">IntentFit</p>
              <p className="text-[11px] text-slate-400">Fintech Support Console</p>
            </div>
          </div>
        </div>

        <nav className="flex-1 space-y-1 px-3 py-4">
          {NAV_ITEMS.map((item) => {
            const isActive = item.key === active;
            return (
              <button
                key={item.key}
                type="button"
                onClick={() => onSelect(item.key)}
                className={`flex w-full items-center justify-between rounded-lg px-3 py-2 text-left text-sm font-medium transition ${
                  isActive
                    ? "bg-slate-800 text-white"
                    : "text-slate-300 hover:bg-slate-800/60 hover:text-white"
                }`}
              >
                <span>{item.label}</span>
                {item.badge && (
                  <span className="rounded bg-slate-700 px-1.5 py-0.5 text-[10px] font-medium text-slate-300">
                    {item.badge}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        <div className="space-y-2 border-t border-slate-800 px-4 py-4 text-[11px] text-slate-400">
          <div className="flex items-center gap-2">
            <span
              className={`h-2 w-2 rounded-full ${
                health === null
                  ? "bg-slate-500"
                  : ready
                    ? "bg-emerald-400"
                    : "bg-amber-400"
              }`}
            />
            <span className="text-slate-200">
              {health === null
                ? "Checking backend..."
                : ready
                  ? "Model & PostgreSQL Ready"
                  : "Backend Degraded"}
            </span>
          </div>
          {health?.active_policy_id && (
            <p className="font-mono text-[10px] text-slate-400">
              Policy: {health.active_policy_id}
            </p>
          )}
          {health?.device && (
            <p className="font-mono text-[10px] text-slate-400">
              Device: {health.device} · Offline: {health.offline_mode ? "on" : "off"}
            </p>
          )}
          <p className="text-[10px] text-slate-500">Official test.jsonl: sealed</p>
        </div>
      </aside>

      <main className="flex-1 overflow-y-auto px-8 py-7">
        <div className="mx-auto max-w-6xl">{children}</div>
      </main>
    </div>
  );
}
