import { useCallback, useEffect, useState } from "react";
import { apiClient } from "../api/client";
import type { OverviewResponse } from "../api/types";
import { ActionBadge, EvidenceBadge, RiskBadge, StatusBadge } from "../components/Badges";
import { EmptyState, ErrorBanner, LoadingState } from "../components/StateViews";

function formatPct(val: number | null): string {
  return val === null ? "—" : `${(val * 100).toFixed(1)}%`;
}

function BarBreakdown({
  title,
  counts,
  total,
}: {
  title: string;
  counts: Record<string, number>;
  total: number;
}) {
  const entries = Object.entries(counts).sort((a, b) => b[1] - a[1]);
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5">
      <h3 className="text-sm font-semibold text-slate-800">{title}</h3>
      {entries.length === 0 || total === 0 ? (
        <p className="mt-4 text-xs text-slate-500">No tickets recorded yet.</p>
      ) : (
        <div className="mt-4 space-y-3">
          {entries.map(([key, count]) => {
            const pct = total > 0 ? (count / total) * 100 : 0;
            return (
              <div key={key}>
                <div className="flex items-center justify-between text-xs">
                  <span className="font-mono text-slate-700">{key}</span>
                  <span className="tabular-nums text-slate-500">
                    {count} ({pct.toFixed(1)}%)
                  </span>
                </div>
                <div className="mt-1 h-2 rounded-full bg-slate-100">
                  <div
                    className="h-2 rounded-full bg-slate-800 transition-all"
                    style={{ width: `${Math.max(pct, count > 0 ? 2 : 0)}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

export function OverviewPage() {
  const [data, setData] = useState<OverviewResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setData(await apiClient.getOverview());
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to fetch overview.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2.5">
            <h1 className="text-xl font-semibold tracking-tight text-slate-900">
              Operational Overview
            </h1>
            <EvidenceBadge source="live_operational" />
          </div>
          <p className="mt-1 text-sm text-slate-500">
            Real-time aggregations from PostgreSQL. Experimental validation metrics live in Model
            Intelligence.
          </p>
        </div>
        <button
          type="button"
          onClick={() => void load()}
          className="rounded-lg border border-slate-300 bg-white px-3.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100"
        >
          Refresh
        </button>
      </div>

      {loading && <LoadingState label="Querying live PostgreSQL metrics..." />}
      {!loading && error && <ErrorBanner message={error} onRetry={() => void load()} />}

      {!loading && !error && data && (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-xl border border-slate-200 bg-white p-5">
              <p className="text-xs font-medium text-slate-500">Total Tickets</p>
              <p className="mt-2 text-2xl font-semibold tabular-nums text-slate-900">
                {data.total_tickets}
              </p>
              <p className="mt-1 text-[11px] text-slate-500">
                Policy: <span className="font-mono">{data.active_policy_id ?? "—"}</span>
              </p>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-5">
              <p className="text-xs font-medium text-slate-500">Auto-Routing Rate</p>
              <p className="mt-2 text-2xl font-semibold tabular-nums text-emerald-700">
                {formatPct(data.auto_routing_rate)}
              </p>
              <p className="mt-1 text-[11px] text-slate-500">
                {data.auto_handled_count} auto-handled
              </p>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-5">
              <p className="text-xs font-medium text-slate-500">Pending Human Reviews</p>
              <p className="mt-2 text-2xl font-semibold tabular-nums text-amber-700">
                {data.pending_human_reviews}
              </p>
              <p className="mt-1 text-[11px] text-slate-500">
                {data.suspected_oos_pending} suspected OOS · {data.resolved_count} resolved
              </p>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-5">
              <p className="text-xs font-medium text-slate-500">Verified Accuracy (Human)</p>
              <p className="mt-2 text-2xl font-semibold tabular-nums text-slate-900">
                {formatPct(data.human_feedback.verified_operational_accuracy)}
              </p>
              <p className="mt-1 text-[11px] text-slate-500">
                n = {data.human_feedback.evaluated_count} reviewed · model confidence is not
                accuracy
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
            <BarBreakdown
              title="By Routing Action"
              counts={data.by_routing_action}
              total={data.total_tickets}
            />
            <BarBreakdown
              title="By Risk Tier"
              counts={data.by_risk_tier}
              total={data.total_tickets}
            />
            <BarBreakdown
              title="By Support Team"
              counts={data.by_support_team}
              total={data.total_tickets}
            />
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-slate-800">Measured Latency</h3>
              <span className="text-xs text-slate-500">
                n = {data.latency_ms.sample_count} persisted predictions
              </span>
            </div>
            {data.latency_ms.sample_count === 0 ? (
              <p className="mt-3 text-xs text-slate-500">No latency samples recorded yet.</p>
            ) : (
              <div className="mt-3 flex flex-wrap gap-6 text-sm">
                <div>
                  <span className="text-xs text-slate-500">Mean: </span>
                  <span className="font-mono font-medium">{data.latency_ms.mean_ms} ms</span>
                </div>
                <div>
                  <span className="text-xs text-slate-500">p50: </span>
                  <span className="font-mono font-medium">{data.latency_ms.p50_ms} ms</span>
                </div>
                <div>
                  <span className="text-xs text-slate-500">p95: </span>
                  <span className="font-mono font-medium">{data.latency_ms.p95_ms} ms</span>
                </div>
              </div>
            )}
          </div>

          {data.recent_activity.length === 0 ? (
            <EmptyState
              title="No live tickets processed yet"
              description="Submit a query in Live Triage (with persistence enabled) to populate real PostgreSQL operational metrics."
            />
          ) : (
            <div className="overflow-hidden rounded-xl border border-slate-200 bg-white">
              <div className="border-b border-slate-200 px-5 py-3.5">
                <h3 className="text-sm font-semibold text-slate-800">Recent Ticket Activity</h3>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 text-slate-500">
                    <tr>
                      <th className="px-4 py-2.5 font-medium">Intent</th>
                      <th className="px-4 py-2.5 font-medium">Team</th>
                      <th className="px-4 py-2.5 font-medium">Risk</th>
                      <th className="px-4 py-2.5 font-medium">Action</th>
                      <th className="px-4 py-2.5 font-medium">Confidence</th>
                      <th className="px-4 py-2.5 font-medium">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {data.recent_activity.map((t) => (
                      <tr key={t.ticket_id} className="hover:bg-slate-50">
                        <td className="px-4 py-2.5 font-mono text-slate-800">
                          {t.final_intent ?? t.predicted_intent}
                        </td>
                        <td className="px-4 py-2.5 text-slate-600">
                          {t.final_team ?? t.support_team}
                        </td>
                        <td className="px-4 py-2.5">
                          <RiskBadge risk={t.risk_tier} />
                        </td>
                        <td className="px-4 py-2.5">
                          <ActionBadge action={t.routing_action} />
                        </td>
                        <td className="px-4 py-2.5 font-mono tabular-nums text-slate-700">
                          {(t.calibrated_confidence * 100).toFixed(1)}%
                        </td>
                        <td className="px-4 py-2.5">
                          <StatusBadge status={t.status} />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}
