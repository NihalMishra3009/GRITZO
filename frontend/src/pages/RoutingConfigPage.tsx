import { useCallback, useEffect, useState } from "react";
import { apiClient } from "../api/client";
import type { PolicyMode, RoutingConfigResponse } from "../api/types";
import { EvidenceBadge } from "../components/Badges";
import { ErrorBanner, LoadingState } from "../components/StateViews";

const MODES: { key: PolicyMode; title: string; target: string; desc: string }[] = [
  {
    key: "efficiency",
    title: "Efficiency",
    target: "97.5% target",
    desc: "Maximizes automation coverage while keeping human workload low.",
  },
  {
    key: "balanced",
    title: "Balanced (Default)",
    target: "98.0% target",
    desc: "Recommended trade-off between coverage, error catch, and cost.",
  },
  {
    key: "strict",
    title: "Strict",
    target: "99.0% target",
    desc: "Minimizes residual auto-routing errors at higher review volume.",
  },
];

export function RoutingConfigPage({ onUpdated }: { onUpdated?: () => void }) {
  const [data, setData] = useState<RoutingConfigResponse | null>(null);
  const [mode, setMode] = useState<PolicyMode>("balanced");
  const [highRisk, setHighRisk] = useState(false);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [savedMsg, setSavedMsg] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const cfg = await apiClient.getRoutingConfig();
      setData(cfg);
      setMode(cfg.active_mode);
      setHighRisk(cfg.high_risk_protection_enabled);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load routing config.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  async function handleSave() {
    setSaving(true);
    setError(null);
    setSavedMsg(null);
    try {
      const updated = await apiClient.updateRoutingConfig(mode, highRisk);
      setData(updated);
      setSavedMsg(
        `Applied ${updated.active_policy_id} (high-risk protection: ${
          updated.high_risk_protection_enabled ? "enabled" : "disabled"
        }) without reloading model weights.`
      );
      onUpdated?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update routing policy.");
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <div className="flex items-center gap-2.5">
          <h1 className="text-xl font-semibold tracking-tight text-slate-900">
            Routing Configuration
          </h1>
          <EvidenceBadge source="live_operational" />
        </div>
        <p className="mt-1 text-sm text-slate-500">
          Hot-swap runtime routing policies stored in PostgreSQL without reloading EXP-005 weights.
        </p>
      </div>

      {loading && <LoadingState label="Loading routing policy presets..." />}
      {!loading && error && <ErrorBanner message={error} onRetry={() => void load()} />}

      {!loading && data && (
        <>
          {savedMsg && (
            <div className="rounded-lg border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-xs font-medium text-emerald-800">
              {savedMsg}
            </div>
          )}

          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            {MODES.map((m) => {
              const preset = data.available_presets[m.key];
              const selected = mode === m.key;
              return (
                <button
                  key={m.key}
                  type="button"
                  onClick={() => setMode(m.key)}
                  className={`rounded-xl border p-5 text-left transition ${
                    selected
                      ? "border-slate-900 bg-white ring-1 ring-slate-900"
                      : "border-slate-200 bg-white hover:border-slate-400"
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="text-sm font-semibold text-slate-900">{m.title}</span>
                    <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-medium text-slate-600">
                      {m.target}
                    </span>
                  </div>
                  <p className="mt-1.5 text-xs text-slate-500">{m.desc}</p>
                  {preset && (
                    <dl className="mt-4 space-y-1 border-t border-slate-100 pt-3 font-mono text-[11px] text-slate-600">
                      <div className="flex justify-between">
                        <dt>auto_min_msp</dt>
                        <dd>{preset.auto_min_msp.toFixed(3)}</dd>
                      </div>
                      <div className="flex justify-between">
                        <dt>auto_min_margin</dt>
                        <dd>{preset.auto_min_margin.toFixed(3)}</dd>
                      </div>
                      <div className="flex justify-between">
                        <dt>oos_energy_thr</dt>
                        <dd>{preset.oos_energy_threshold.toFixed(4)}</dd>
                      </div>
                    </dl>
                  )}
                </button>
              );
            })}
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-5">
            <label className="flex cursor-pointer items-start gap-3">
              <input
                type="checkbox"
                checked={highRisk}
                onChange={(e) => setHighRisk(e.target.checked)}
                className="mt-1 rounded border-slate-300"
              />
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-sm font-semibold text-slate-900">
                    Enhanced High-Risk Protection
                  </span>
                  <span className="rounded-full bg-amber-50 px-2 py-0.5 text-[10px] font-medium text-amber-800 ring-1 ring-inset ring-amber-200">
                    Proposed — pending final blind evaluation
                  </span>
                </div>
                <p className="mt-1 text-xs text-slate-600">
                  Applies stricter thresholds for the 12 high-risk banking intents using per-field{" "}
                  <span className="font-mono">max(preset, override)</span> with{" "}
                  <span className="font-mono">
                    MSP {data.proposed_high_risk_override.high_risk_auto_min_msp.toFixed(3)} /
                    margin {data.proposed_high_risk_override.high_risk_auto_min_margin.toFixed(3)}
                  </span>
                  . Never relaxes a stricter preset such as Strict mode.
                </p>
              </div>
            </label>

            <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-4">
              <p className="font-mono text-[11px] text-slate-500">
                Active: {data.active_policy_id} (high-risk:{" "}
                {data.high_risk_protection_enabled ? "on" : "off"})
              </p>
              <button
                type="button"
                disabled={saving}
                onClick={() => void handleSave()}
                className="rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-60"
              >
                {saving ? "Applying..." : "Apply Policy"}
              </button>
            </div>
          </div>

          <div className="overflow-hidden rounded-xl border border-slate-200 bg-white">
            <div className="border-b border-slate-200 px-5 py-3.5">
              <h3 className="text-sm font-semibold text-slate-800">
                Configuration Change History
              </h3>
            </div>
            {data.history.length === 0 ? (
              <p className="px-5 py-6 text-xs text-slate-500">
                No configuration changes recorded yet (running default Balanced policy).
              </p>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 text-slate-500">
                    <tr>
                      <th className="px-4 py-2.5 font-medium">Mode</th>
                      <th className="px-4 py-2.5 font-medium">Policy ID</th>
                      <th className="px-4 py-2.5 font-medium">High-Risk Override</th>
                      <th className="px-4 py-2.5 font-medium">Applied At (UTC)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {data.history.map((h) => (
                      <tr key={h.change_id}>
                        <td className="px-4 py-2.5 font-medium capitalize">{h.mode}</td>
                        <td className="px-4 py-2.5 font-mono text-slate-700">{h.policy_id}</td>
                        <td className="px-4 py-2.5">
                          {h.high_risk_protection_enabled ? "Enabled" : "Disabled"}
                        </td>
                        <td className="px-4 py-2.5 font-mono text-slate-500">
                          {new Date(h.applied_at).toISOString().slice(0, 19).replace("T", " ")}Z
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}
