import { useCallback, useEffect, useState } from "react";
import { apiClient } from "../api/client";
import type { HealthResponse, PolicyMode, RoutingConfigResponse } from "../api/types";
import { EvidenceBadge } from "../components/common/Badges";
import { ErrorBanner, SkeletonRows } from "../components/common/StateViews";
import {
  BTN_ACCENT,
  BTN_SECONDARY,
  GLASS_CARD,
  GLASS_INSET,
} from "../components/common/uiTokens";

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

function asNumOrNull(val: unknown): number | null {
  return typeof val === "number" && Number.isFinite(val) ? val : null;
}

export function RoutingConfigPage({
  health,
  onUpdated,
}: {
  health?: HealthResponse | null;
  onUpdated?: () => void;
}) {
  const activeModel = health?.model_id ?? "EXP-005";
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

  const effMsp = asNumOrNull(data?.effective_policy.auto_min_msp);
  const effMargin = asNumOrNull(data?.effective_policy.auto_min_margin);
  const effHrMsp = asNumOrNull(data?.effective_policy.high_risk_auto_min_msp);
  const effHrMargin = asNumOrNull(data?.effective_policy.high_risk_auto_min_margin);

  const selectedPreset = data?.available_presets[mode];
  const hasPendingChanges = Boolean(
    data && (mode !== data.active_mode || highRisk !== data.high_risk_protection_enabled)
  );
  const previewHrMsp =
    highRisk && selectedPreset && data
      ? Math.max(selectedPreset.auto_min_msp, data.proposed_high_risk_override.high_risk_auto_min_msp)
      : null;
  const previewHrMargin =
    highRisk && selectedPreset && data
      ? Math.max(
          selectedPreset.auto_min_margin,
          data.proposed_high_risk_override.high_risk_auto_min_margin
        )
      : null;

  return (
    <div className="space-y-4">
      {/* Modern Glass Hero Header */}
      <div
        className={`${GLASS_CARD} flex flex-wrap items-center justify-between gap-3 px-4 py-3.5`}
      >
        <div>
          <p className="font-mono text-[10px] uppercase tracking-wider text-[#EFE3B8]/85">
            HOT-SWAPPABLE RUNTIME GOVERNANCE
          </p>
          <div className="mt-0.5 flex flex-wrap items-center gap-2.5">
            <h1 className="text-lg font-semibold tracking-tight text-slate-50">
              Routing Configuration
            </h1>
            <EvidenceBadge source="live_operational" />
          </div>
          <p className="mt-0.5 text-xs text-slate-400">
            Hot-swap runtime routing policies stored in PostgreSQL without reloading {activeModel} weights.
          </p>
        </div>
        {data && (
          <div className="flex flex-wrap items-center gap-2 font-mono text-[10.5px]">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/35 bg-emerald-500/10 px-3 py-1 text-emerald-300">
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-emerald-400" />
              {data.active_policy_id}
            </span>
            <span className="rounded-full border border-[#EFE3B8]/35 bg-[#EFE3B8]/10 px-2.5 py-1 text-[#EFE3B8]">
              HR: {data.high_risk_protection_enabled ? "max(p,o)" : "off"}
            </span>
          </div>
        )}
      </div>

      {loading && !data && <SkeletonRows rows={4} />}
      {!loading && error && <ErrorBanner message={error} onRetry={() => void load()} />}

      {data && (
        <>
          {savedMsg && (
            <div className="rounded-xl border border-emerald-500/35 bg-emerald-500/10 px-4 py-2.5 text-xs font-medium text-emerald-200">
              {savedMsg}
            </div>
          )}

          <div className="grid grid-cols-1 gap-3.5 md:grid-cols-3">
            {MODES.map((m) => {
              const preset = data.available_presets[m.key];
              const selected = mode === m.key;
              const isActive = data.active_mode === m.key;
              return (
                <button
                  key={m.key}
                  type="button"
                  onClick={() => setMode(m.key)}
                  className={`${GLASS_CARD} group relative overflow-hidden p-4 text-left transition-all duration-150 ${
                    selected
                      ? "border-[#EFE3B8]/70 bg-gradient-to-br from-[#13292F]/95 via-[#182B2E]/92 to-[#2B2619]/80 shadow-[0_0_28px_rgba(239,227,184,0.16)] ring-1 ring-[#EFE3B8]/35"
                      : "hover:border-[#365258]"
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-sm font-semibold text-slate-50">{m.title}</span>
                    <div className="flex items-center gap-1.5">
                      {isActive && (
                        <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2 py-0.5 text-[10px] font-semibold text-emerald-300 ring-1 ring-inset ring-emerald-500/30">
                          <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                          Active
                        </span>
                      )}
                      <span className="rounded-full border border-[#24383D] bg-[#081114]/90 px-2 py-0.5 font-mono text-[10px] text-[#EFE3B8]">
                        {m.target}
                      </span>
                    </div>
                  </div>
                  <p className="mt-2 text-xs leading-relaxed text-slate-400">{m.desc}</p>
                  {preset && (
                    <dl className="mt-4 space-y-2.5 border-t border-[#1E3136] pt-3 font-mono text-[11px] tabular-nums text-slate-300">
                      <div className="space-y-1">
                        <div className="flex justify-between">
                          <dt className="text-slate-400">auto_min_msp</dt>
                          <dd className="text-slate-100">{preset.auto_min_msp.toFixed(3)}</dd>
                        </div>
                        <div className="h-1.5 overflow-hidden rounded-full bg-[#081114]">
                          <div
                            className="h-full rounded-full bg-gradient-to-r from-[#2F6F63] to-[#6EE7B7]"
                            style={{ width: `${Math.min(100, preset.auto_min_msp * 100)}%` }}
                          />
                        </div>
                      </div>
                      <div className="space-y-1">
                        <div className="flex justify-between">
                          <dt className="text-slate-400">auto_min_margin</dt>
                          <dd className="text-slate-100">{preset.auto_min_margin.toFixed(3)}</dd>
                        </div>
                        <div className="h-1.5 overflow-hidden rounded-full bg-[#081114]">
                          <div
                            className="h-full rounded-full bg-gradient-to-r from-[#8F7A42] to-[#EFE3B8]"
                            style={{ width: `${Math.min(100, preset.auto_min_margin * 100)}%` }}
                          />
                        </div>
                      </div>
                      <div className="flex justify-between pt-0.5">
                        <dt className="text-slate-400">oos_energy_thr</dt>
                        <dd className="text-violet-300">{preset.oos_energy_threshold.toFixed(4)}</dd>
                      </div>
                    </dl>
                  )}
                </button>
              );
            })}
          </div>

          <div className={`${GLASS_CARD} p-4`}>
            <div className="flex items-start justify-between gap-4">
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-sm font-semibold text-slate-100">
                    Enhanced High-Risk Protection
                  </span>
                  <span className="rounded-full bg-amber-500/12 px-2 py-0.5 text-[10px] font-medium text-amber-300 ring-1 ring-inset ring-amber-500/30">
                    Proposed — pending final blind evaluation
                  </span>
                </div>
                <p className="mt-1 text-xs leading-relaxed text-slate-400">
                  Applies stricter thresholds for the 12 high-risk banking intents using per-field{" "}
                  <span className="font-mono text-slate-200">max(preset, override)</span> with{" "}
                  <span className="font-mono tabular-nums text-slate-200">
                    MSP {data.proposed_high_risk_override.high_risk_auto_min_msp.toFixed(3)} /
                    margin {data.proposed_high_risk_override.high_risk_auto_min_margin.toFixed(3)}
                  </span>
                  . Never relaxes a stricter preset such as Strict mode.
                </p>
              </div>
              <button
                type="button"
                role="switch"
                aria-checked={highRisk}
                aria-label="Enhanced High-Risk Protection"
                onClick={() => setHighRisk((prev) => !prev)}
                className={`relative mt-0.5 h-6 w-11 shrink-0 rounded-full border transition-colors ${
                  highRisk
                    ? "border-[#EFE3B8]/65 bg-[#3B331E]"
                    : "border-[#2A4046] bg-[#0B1619]"
                }`}
              >
                <span
                  className={`absolute left-0.5 top-0.5 h-4 w-4 rounded-full transition-transform ${
                    highRisk ? "translate-x-5 bg-[#EFE3B8]" : "translate-x-0 bg-slate-500"
                  }`}
                />
              </button>
            </div>

            {/* Live Diff Preview before saving */}
            {selectedPreset && (
              <div className={`${GLASS_INSET} mt-4 p-3.5`}>
                <div className="flex items-center justify-between">
                  <p className="font-mono text-[10.5px] font-semibold uppercase tracking-wider text-slate-300">
                    {hasPendingChanges ? "Pending Diff Preview" : "Effective Policy Summary"}
                  </p>
                  {hasPendingChanges && (
                    <span className="rounded-full border border-amber-400/35 bg-amber-500/12 px-2 py-0.5 font-mono text-[10px] font-medium text-amber-300">
                      Unsaved changes
                    </span>
                  )}
                </div>
                <div className="mt-2.5 grid grid-cols-1 gap-2 font-mono text-[11px] tabular-nums sm:grid-cols-4">
                  <div className="rounded-lg border border-[#1E3136] bg-[#0D191D]/80 px-3 py-2">
                    <span className="text-slate-500">auto_min_msp: </span>
                    <span className="text-slate-200">
                      {effMsp !== null ? effMsp.toFixed(3) : "—"}
                    </span>
                    {effMsp !== null && selectedPreset.auto_min_msp !== effMsp && (
                      <span className="text-emerald-300">
                        {" "}
                        → {selectedPreset.auto_min_msp.toFixed(3)}
                      </span>
                    )}
                  </div>
                  <div className="rounded-lg border border-[#1E3136] bg-[#0D191D]/80 px-3 py-2">
                    <span className="text-slate-500">auto_min_margin: </span>
                    <span className="text-slate-200">
                      {effMargin !== null ? effMargin.toFixed(3) : "—"}
                    </span>
                    {effMargin !== null && selectedPreset.auto_min_margin !== effMargin && (
                      <span className="text-emerald-300">
                        {" "}
                        → {selectedPreset.auto_min_margin.toFixed(3)}
                      </span>
                    )}
                  </div>
                  <div className="rounded-lg border border-[#1E3136] bg-[#0D191D]/80 px-3 py-2">
                    <span className="text-slate-500">hr_msp: </span>
                    <span className="text-slate-200">
                      {effHrMsp !== null ? effHrMsp.toFixed(3) : "off"}
                    </span>
                    {previewHrMsp !== effHrMsp && (
                      <span className="text-amber-300">
                        {" "}
                        → {previewHrMsp !== null ? previewHrMsp.toFixed(3) : "off"}
                      </span>
                    )}
                  </div>
                  <div className="rounded-lg border border-[#1E3136] bg-[#0D191D]/80 px-3 py-2">
                    <span className="text-slate-500">hr_margin: </span>
                    <span className="text-slate-200">
                      {effHrMargin !== null ? effHrMargin.toFixed(3) : "off"}
                    </span>
                    {previewHrMargin !== effHrMargin && (
                      <span className="text-amber-300">
                        {" "}
                        → {previewHrMargin !== null ? previewHrMargin.toFixed(3) : "off"}
                      </span>
                    )}
                  </div>
                </div>
              </div>
            )}

            <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-[#1E3136] pt-3.5">
              <p className="font-mono text-[11px] text-slate-400">
                Active: <span className="text-slate-100">{data.active_policy_id}</span> (high-risk:{" "}
                <span className="text-[#EFE3B8]">
                  {data.high_risk_protection_enabled ? "on" : "off"}
                </span>
                )
              </p>
              <div className="flex items-center gap-2">
                {hasPendingChanges && (
                  <button
                    type="button"
                    onClick={() => {
                      setMode(data.active_mode);
                      setHighRisk(data.high_risk_protection_enabled);
                    }}
                    className={`${BTN_SECONDARY} px-3.5 py-2 text-xs`}
                  >
                    Reset
                  </button>
                )}
                <button
                  type="button"
                  disabled={saving}
                  onClick={() => void handleSave()}
                  className={`${BTN_ACCENT} rounded-xl px-4 py-2 text-xs font-semibold`}
                >
                  {saving ? "Applying…" : "Apply Policy"}
                </button>
              </div>
            </div>
          </div>

          <div className={`${GLASS_CARD} perf-section overflow-hidden`}>
            <div className="border-b border-[#1E3136] px-4 py-3">
              <h3 className="font-mono text-[11px] font-semibold uppercase tracking-wider text-slate-300">
                Configuration Change History
              </h3>
            </div>
            {data.history.length === 0 ? (
              <p className="px-4 py-6 text-xs text-slate-500">
                No configuration changes recorded yet (running default Balanced policy).
              </p>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-[#081114]/90 text-[10.5px] uppercase tracking-wider text-slate-400">
                    <tr>
                      <th className="px-4 py-2.5 font-medium">Mode</th>
                      <th className="px-4 py-2.5 font-medium">Policy ID</th>
                      <th className="px-4 py-2.5 font-medium">High-Risk Override</th>
                      <th className="px-4 py-2.5 font-medium">Applied At (UTC)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1E3136]/80">
                    {data.history.map((h) => (
                      <tr key={h.change_id} className="hover:bg-[#122227]/55">
                        <td className="px-4 py-2.5 font-medium capitalize text-slate-200">
                          {h.mode}
                        </td>
                        <td className="px-4 py-2.5 font-mono text-[#EFE3B8]/85">{h.policy_id}</td>
                        <td className="px-4 py-2.5">
                          <span
                            className={`inline-flex rounded-full px-2 py-0.5 font-mono text-[10px] font-medium ${
                              h.high_risk_protection_enabled
                                ? "bg-amber-500/12 text-amber-300 ring-1 ring-inset ring-amber-500/25"
                                : "bg-slate-800/80 text-slate-400"
                            }`}
                          >
                            {h.high_risk_protection_enabled ? "Enabled" : "Disabled"}
                          </span>
                        </td>
                        <td className="px-4 py-2.5 font-mono tabular-nums text-slate-400">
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
