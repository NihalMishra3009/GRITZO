import { useCallback, useEffect, useState } from "react";
import { getCachedModelIntelligence } from "../api/uiCache";
import type { HealthResponse, ModelIntelligenceSnapshot } from "../api/types";
import { EvidenceBadge, RiskBadge } from "../components/common/Badges";
import { ErrorBanner, SkeletonRows } from "../components/common/StateViews";
import { BTN_SECONDARY, GLASS_CARD, GLASS_INSET } from "../components/common/uiTokens";

type TabKey = "experiments" | "dataset" | "calibration" | "robustness" | "routing" | "limitations";

function LossSvg({
  series,
  title,
}: {
  series: { epoch: number; train_loss: number; val_loss: number }[];
  title: string;
}) {
  if (!series.length) return null;
  const w = 360;
  const h = 160;
  const pad = 28;
  const maxLoss = Math.max(...series.flatMap((d) => [d.train_loss, d.val_loss]), 0.5);
  const xPos = (idx: number) =>
    pad + (series.length === 1 ? 0 : (idx / (series.length - 1)) * (w - pad * 2));
  const yPos = (val: number) => h - pad - (val / maxLoss) * (h - pad * 2);
  const toPath = (key: "train_loss" | "val_loss") =>
    series
      .map((d, i) => `${i === 0 ? "M" : "L"}${xPos(i).toFixed(1)},${yPos(d[key]).toFixed(1)}`)
      .join(" ");
  const valAreaPath = `${toPath("val_loss")} L${xPos(series.length - 1).toFixed(1)},${(
    h - pad
  ).toFixed(1)} L${xPos(0).toFixed(1)},${(h - pad).toFixed(1)} Z`;
  const gradId = `val-area-${title.replace(/[^a-zA-Z0-9]/g, "").toLowerCase()}`;

  return (
    <div className={`${GLASS_CARD} p-4`}>
      <div className="flex items-center justify-between">
        <p className="font-mono text-[11px] font-semibold uppercase tracking-wider text-slate-200">
          {title}
        </p>
        <div className="flex gap-4 font-mono text-[10px] text-slate-400">
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2 w-2 rounded-full bg-[#EFE3B8]" /> Train
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2 w-2 rounded-full bg-[#6EE7B7]" /> Val
          </span>
        </div>
      </div>
      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="mt-3 w-full rounded-xl border border-[#1E3136] bg-[#081114]/90 p-1"
      >
        <defs>
          <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#6EE7B7" stopOpacity="0.22" />
            <stop offset="100%" stopColor="#6EE7B7" stopOpacity="0" />
          </linearGradient>
        </defs>
        {[0.25, 0.5, 0.75, 1].map((frac) => {
          const gy = h - pad - frac * (h - pad * 2);
          return (
            <line
              key={frac}
              x1={pad}
              y1={gy}
              x2={w - pad}
              y2={gy}
              stroke="#1E3136"
              strokeDasharray="3 4"
            />
          );
        })}
        <line x1={pad} y1={h - pad} x2={w - pad} y2={h - pad} stroke="#24383D" />
        <line x1={pad} y1={pad} x2={pad} y2={h - pad} stroke="#24383D" />
        <path d={valAreaPath} fill={`url(#${gradId})`} />
        <path
          d={toPath("train_loss")}
          fill="none"
          stroke="#EFE3B8"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        <path
          d={toPath("val_loss")}
          fill="none"
          stroke="#6EE7B7"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        {series.map((d, i) => (
          <g key={d.epoch}>
            <circle cx={xPos(i)} cy={yPos(d.train_loss)} r="2.6" fill="#EFE3B8" />
            <circle cx={xPos(i)} cy={yPos(d.val_loss)} r="2.6" fill="#6EE7B7" />
            <text
              x={xPos(i)}
              y={h - 10}
              fontSize="9"
              textAnchor="middle"
              fill="#64748b"
              fontFamily="ui-monospace, monospace"
            >
              E{d.epoch}
            </text>
          </g>
        ))}
        <text x={4} y={pad + 4} fontSize="9" fill="#64748b" fontFamily="ui-monospace, monospace">
          {maxLoss.toFixed(1)}
        </text>
        <text x={8} y={h - pad} fontSize="9" fill="#64748b" fontFamily="ui-monospace, monospace">
          0
        </text>
      </svg>
    </div>
  );
}

const SEVERITY_BADGE: Record<string, string> = {
  high: "bg-rose-500/12 text-rose-300 ring-rose-500/30",
  medium: "bg-amber-500/12 text-amber-300 ring-amber-500/30",
  low: "bg-slate-800 text-slate-300 ring-slate-700",
  info: "bg-sky-500/12 text-sky-300 ring-sky-500/30",
};

export function ModelIntelligencePage({ health }: { health?: HealthResponse | null }) {
  const [snap, setSnap] = useState<ModelIntelligenceSnapshot | null>(null);
  const [tab, setTab] = useState<TabKey>("experiments");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async (forceRefresh = false) => {
    setLoading(true);
    setError(null);
    try {
      setSnap(await getCachedModelIntelligence(forceRefresh));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load model intelligence snapshot.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const tabs: { key: TabKey; label: string }[] = [
    { key: "experiments", label: "Experiments & Curves" },
    { key: "dataset", label: "Domain & Errors" },
    { key: "calibration", label: "Calibration & Signals" },
    { key: "robustness", label: "Synthetic Probes" },
    { key: "routing", label: "Routing & Latency" },
    { key: "limitations", label: "Limitations" },
  ];

  return (
    <div className="space-y-4">
      {/* Modern Glass Hero Header */}
      <div
        className={`${GLASS_CARD} flex flex-wrap items-center justify-between gap-3 px-4 py-3.5`}
      >
        <div>
          <p className="font-mono text-[10px] uppercase tracking-wider text-[#EFE3B8]/85">
            PHASE 1–5D VALIDATION EVIDENCE
          </p>
          <div className="mt-0.5 flex flex-wrap items-center gap-2.5">
            <h1 className="text-lg font-semibold tracking-tight text-slate-50">
              Model Intelligence
            </h1>
            <EvidenceBadge source="experimental_validation" />
          </div>
          <p className="mt-0.5 text-xs text-slate-400">
            Verified evidence snapshot — distinct from live PostgreSQL operational traffic.
          </p>
        </div>
        <button
          type="button"
          onClick={() => void load(true)}
          disabled={loading}
          className={`${BTN_SECONDARY} px-3 py-1.5 text-xs`}
        >
          {loading ? "Refreshing…" : "Refresh"}
        </button>
      </div>

      {loading && !snap && <SkeletonRows rows={6} />}
      {!loading && error && <ErrorBanner message={error} onRetry={() => void load(true)} />}

      {health?.model_id === "OE-CF-001" && (
        <section
          className={`${GLASS_CARD} border-[#EFE3B8]/35 bg-gradient-to-r from-[#0B1C1E]/95 to-[#122629]/90 p-4`}
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <p className="font-mono text-[10px] uppercase tracking-wider text-[#EFE3B8]">
                Active Serving Model (Promoted B1 · Zero Contract Drift)
              </p>
              <h2 className="mt-0.5 font-mono text-sm font-semibold text-slate-50">
                OE-CF-001 + CAL-OE-CF-001 (T = 1.364035) ·{" "}
                {health.active_policy_id ?? "POLICY-BALANCED-980"}
              </h2>
            </div>
            <span className="rounded-full border border-emerald-500/40 bg-emerald-500/10 px-2.5 py-0.5 font-mono text-[10px] text-emerald-300">
              EXP-005 Preserved for Rollback
            </span>
          </div>
          <div className="mt-3 grid grid-cols-2 gap-2.5 font-mono md:grid-cols-5">
            <div className={`${GLASS_INSET} p-2.5`}>
              <p className="text-[9.5px] uppercase text-slate-400">Blind Test Acc</p>
              <p className="mt-0.5 text-sm font-semibold text-emerald-300">92.76%</p>
            </div>
            <div className={`${GLASS_INSET} p-2.5`}>
              <p className="text-[9.5px] uppercase text-slate-400">Macro-F1</p>
              <p className="mt-0.5 text-sm font-semibold text-emerald-300">92.77%</p>
            </div>
            <div className={`${GLASS_INSET} p-2.5`}>
              <p className="text-[9.5px] uppercase text-slate-400">Calibrated ECE</p>
              <p className="mt-0.5 text-sm font-semibold text-[#EFE3B8]">0.0148</p>
            </div>
            <div className={`${GLASS_INSET} p-2.5`}>
              <p className="text-[9.5px] uppercase text-slate-400">Homonym Traps</p>
              <p className="mt-0.5 text-sm font-semibold text-emerald-300">0 / 8 leaked</p>
            </div>
            <div className={`${GLASS_INSET} p-2.5`}>
              <p className="text-[9.5px] uppercase text-slate-400">Auto Coverage</p>
              <p className="mt-0.5 text-sm font-semibold text-slate-100">82.24%</p>
            </div>
          </div>
          <p className="mt-2.5 text-[11px] text-slate-400">
            Historical Phase 1–5D validation tabs below document the baseline{" "}
            <span className="font-mono text-slate-300">EXP-001</span>–
            <span className="font-mono text-slate-300">EXP-005</span> experiments (
            <span className="font-mono text-slate-300">INTENTFIT_MODEL_PROFILE=exp005</span> restores
            instant fallback).
          </p>
        </section>
      )}

      {snap && (
        <>
          {/* Scannable KPI Header */}
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
            <div className={`${GLASS_CARD} p-3.5`}>
              <p className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
                Selected Model
              </p>
              <p className="mt-1 font-mono text-base font-semibold text-emerald-300">EXP-005</p>
            </div>
            <div className={`${GLASS_CARD} p-3.5`}>
              <p className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
                Val Macro-F1
              </p>
              <p className="mt-1 font-mono text-base font-semibold tabular-nums text-slate-50">
                {snap.baseline_vs_selected
                  ? `${(snap.baseline_vs_selected.selected.metrics.macro_f1 * 100).toFixed(2)}%`
                  : "—"}
              </p>
            </div>
            <div className={`${GLASS_CARD} p-3.5`}>
              <p className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
                Calibrated ECE (OOF)
              </p>
              <p className="mt-1 font-mono text-base font-semibold tabular-nums text-slate-50">
                {snap.calibration?.calibrated_oof_metrics.ece_15_bins?.toFixed(4) ?? "—"}
              </p>
            </div>
            <div className={`${GLASS_CARD} p-3.5`}>
              <p className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
                Temperature
              </p>
              <p className="mt-1 font-mono text-base font-semibold tabular-nums text-[#EFE3B8]">
                {snap.calibration ? snap.calibration.params.temperature_final.toFixed(4) : "—"}
              </p>
            </div>
            <div className={`${GLASS_CARD} p-3.5`}>
              <p className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
                Official Test Set
              </p>
              <p className="mt-1 font-mono text-xs font-semibold text-amber-300">
                {snap.official_test_set_status}
              </p>
            </div>
          </div>

          <div className={`${GLASS_INSET} px-4 py-2.5 text-xs text-slate-300`}>
            {snap.evidence_disclaimer}
          </div>

          {/* Styled Tab Bar */}
          <div className={`${GLASS_CARD} flex flex-wrap gap-1.5 p-1.5`}>
            {tabs.map((t) => (
              <button
                key={t.key}
                type="button"
                onClick={() => setTab(t.key)}
                className={`rounded-xl px-3 py-1.5 text-xs font-medium transition-all duration-150 ${
                  tab === t.key
                    ? "border border-[#EFE3B8]/55 bg-gradient-to-r from-[#172C31]/95 via-[#1B2F32]/90 to-[#2B2619]/80 text-[#FEF9E7] shadow-[0_0_18px_rgba(239,227,184,0.16)]"
                    : "border border-transparent text-slate-400 hover:border-[#24383D] hover:bg-[#0D191D]/60 hover:text-slate-100"
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>

          {tab === "experiments" && snap.baseline_vs_selected && snap.experiment_leaderboard && (
            <div key="experiments" className="page-fade-in space-y-5">
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-4">
                {[
                  [
                    "Accuracy",
                    snap.baseline_vs_selected.baseline.metrics.accuracy,
                    snap.baseline_vs_selected.selected.metrics.accuracy,
                  ],
                  [
                    "Macro-F1",
                    snap.baseline_vs_selected.baseline.metrics.macro_f1,
                    snap.baseline_vs_selected.selected.metrics.macro_f1,
                  ],
                  [
                    "Weighted-F1",
                    snap.baseline_vs_selected.baseline.metrics.weighted_f1,
                    snap.baseline_vs_selected.selected.metrics.weighted_f1,
                  ],
                ].map(([label, base, sel]) => (
                  <div
                    key={String(label)}
                    className="rounded-xl border border-[#24383D] bg-gradient-to-b from-[#0E1E22]/90 to-[#070F12]/94 shadow-[0_12px_36px_rgba(0,0,0,0.45)] backdrop-blur-md p-4"
                  >
                    <p className="text-xs text-slate-400">{label} (val.jsonl)</p>
                    <p className="mt-1 font-mono text-xl font-semibold tabular-nums text-slate-50">
                      {(Number(sel) * 100).toFixed(2)}%
                    </p>
                    <p className="mt-1 font-mono text-[11px] tabular-nums text-emerald-300">
                      Baseline: {(Number(base) * 100).toFixed(2)}% (+
                      {((Number(sel) - Number(base)) * 100).toFixed(2)} pts)
                    </p>
                  </div>
                ))}
                <div className="rounded-xl border border-[#24383D] bg-gradient-to-b from-[#0E1E22]/90 to-[#070F12]/94 shadow-[0_12px_36px_rgba(0,0,0,0.45)] backdrop-blur-md p-4">
                  <p className="text-xs text-slate-400">Errors (n = 2,001)</p>
                  <p className="mt-1 font-mono text-xl font-semibold tabular-nums text-slate-50">
                    {snap.baseline_vs_selected.selected.metrics.num_errors}
                  </p>
                  <p className="mt-1 font-mono text-[11px] tabular-nums text-emerald-300">
                    Baseline: {snap.baseline_vs_selected.baseline.metrics.num_errors} (
                    {snap.baseline_vs_selected.deltas.num_errors})
                  </p>
                </div>
              </div>

              <div className="perf-section overflow-hidden rounded-xl border border-[#24383D] bg-gradient-to-b from-[#0E1E22]/90 to-[#070F12]/94 shadow-[0_12px_36px_rgba(0,0,0,0.45)] backdrop-blur-md">
                <div className="border-b border-[#24383D] px-5 py-3 text-xs font-semibold uppercase tracking-wider text-slate-300">
                  Experiment Leaderboard (EXP-001 to EXP-006)
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-[#081114]/90 text-[10.5px] uppercase tracking-wider text-slate-400">
                      <tr>
                        <th className="px-4 py-2.5 font-medium">ID</th>
                        <th className="px-4 py-2.5 font-medium">Accuracy</th>
                        <th className="px-4 py-2.5 font-medium">Macro-F1</th>
                        <th className="px-4 py-2.5 font-medium">Val Loss</th>
                        <th className="px-4 py-2.5 font-medium">ECE</th>
                        <th className="px-4 py-2.5 font-medium">Zero-F1</th>
                        <th className="px-4 py-2.5 font-medium">Errors</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#1E3136] font-mono tabular-nums">
                      {snap.experiment_leaderboard.entries.map((e) => (
                        <tr
                          key={e.exp_id}
                          className={
                            e.exp_id === "EXP-005"
                              ? "bg-emerald-500/10 text-emerald-100"
                              : "text-slate-300 hover:bg-[#122227]/60"
                          }
                        >
                          <td className="px-4 py-2.5 font-semibold">{e.exp_id}</td>
                          <td className="px-4 py-2.5">
                            {e.accuracy != null ? `${(e.accuracy * 100).toFixed(2)}%` : "—"}
                          </td>
                          <td className="px-4 py-2.5">
                            {e.macro_f1 != null ? `${(e.macro_f1 * 100).toFixed(2)}%` : "—"}
                          </td>
                          <td className="px-4 py-2.5">{e.val_loss?.toFixed(4) ?? "—"}</td>
                          <td className="px-4 py-2.5">{e.ece_15_bins?.toFixed(4) ?? "—"}</td>
                          <td className="px-4 py-2.5">{e.zero_f1_count ?? "—"}</td>
                          <td className="px-4 py-2.5">{e.num_errors ?? "—"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {snap.training_curves && (
                <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                  <LossSvg series={snap.training_curves["EXP-001"]} title="EXP-001 Baseline Loss" />
                  <LossSvg series={snap.training_curves["EXP-005"]} title="EXP-005 Selected Loss" />
                </div>
              )}
            </div>
          )}

          {tab === "dataset" && snap.dataset_overview && (
            <div key="dataset" className="page-fade-in space-y-5">
              <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
                <div className="rounded-xl border border-[#24383D] bg-gradient-to-b from-[#0E1E22]/90 to-[#070F12]/94 shadow-[0_12px_36px_rgba(0,0,0,0.45)] backdrop-blur-md p-4">
                  <p className="text-xs text-slate-400">Official Train Rows</p>
                  <p className="mt-1 font-mono text-xl font-semibold tabular-nums text-slate-100">
                    {snap.dataset_overview.class_distribution.total_train_split_rows}
                  </p>
                </div>
                <div className="rounded-xl border border-[#24383D] bg-gradient-to-b from-[#0E1E22]/90 to-[#070F12]/94 shadow-[0_12px_36px_rgba(0,0,0,0.45)] backdrop-blur-md p-4">
                  <p className="text-xs text-slate-400">Intent Classes</p>
                  <p className="mt-1 font-mono text-xl font-semibold tabular-nums text-slate-100">
                    {snap.dataset_overview.class_distribution.num_classes}
                  </p>
                </div>
                <div className="rounded-xl border border-[#24383D] bg-gradient-to-b from-[#0E1E22]/90 to-[#070F12]/94 shadow-[0_12px_36px_rgba(0,0,0,0.45)] backdrop-blur-md p-4">
                  <p className="text-xs text-slate-400">Imbalance Ratio</p>
                  <p className="mt-1 font-mono text-xl font-semibold tabular-nums text-slate-100">
                    {snap.dataset_overview.class_distribution.imbalance_ratio_max_min.toFixed(2)}x
                  </p>
                </div>
                <div className="rounded-xl border border-[#24383D] bg-gradient-to-b from-[#0E1E22]/90 to-[#070F12]/94 shadow-[0_12px_36px_rgba(0,0,0,0.45)] backdrop-blur-md p-4">
                  <p className="text-xs text-slate-400">Max Tokens (DistilBERT)</p>
                  <p className="mt-1 font-mono text-xl font-semibold tabular-nums text-slate-100">
                    {snap.dataset_overview.lengths.distilbert_token_length?.p100 ?? "—"}
                  </p>
                </div>
              </div>

              {snap.per_intent_performance && (
                <div className="perf-section overflow-hidden rounded-xl border border-[#24383D] bg-gradient-to-b from-[#0E1E22]/90 to-[#070F12]/94 shadow-[0_12px_36px_rgba(0,0,0,0.45)] backdrop-blur-md">
                  <div className="border-b border-[#24383D] px-5 py-3 text-xs font-semibold uppercase tracking-wider text-slate-300">
                    Per-Intent F1 Comparison (Weakest 20 of 77 in EXP-005)
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-[#081114]/90 text-[10.5px] uppercase tracking-wider text-slate-400">
                        <tr>
                          <th className="px-4 py-2.5 font-medium">Intent</th>
                          <th className="px-4 py-2.5 font-medium">Team</th>
                          <th className="px-4 py-2.5 font-medium">Risk</th>
                          <th className="px-4 py-2.5 font-medium">Val n</th>
                          <th className="px-4 py-2.5 font-medium">EXP-001 F1</th>
                          <th className="px-4 py-2.5 font-medium">EXP-005 F1</th>
                          <th className="px-4 py-2.5 font-medium">Delta</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#1E3136]">
                        {snap.per_intent_performance.intents.slice(0, 20).map((r) => (
                          <tr key={r.intent} className="hover:bg-[#122227]/60">
                            <td className="px-4 py-2 font-mono text-slate-100">{r.intent}</td>
                            <td className="px-4 py-2 font-mono text-[11px] text-slate-400">
                              {r.support_team}
                            </td>
                            <td className="px-4 py-2">
                              <RiskBadge risk={r.risk_tier} />
                            </td>
                            <td className="px-4 py-2 font-mono tabular-nums text-slate-300">
                              {r.support_val}
                            </td>
                            <td className="px-4 py-2 font-mono tabular-nums text-slate-400">
                              {r.baseline_f1.toFixed(3)}
                            </td>
                            <td className="px-4 py-2 font-mono font-semibold tabular-nums text-slate-100">
                              {r.selected_f1.toFixed(3)}
                            </td>
                            <td className="px-4 py-2 font-mono tabular-nums text-emerald-300">
                              {r.f1_delta >= 0 ? "+" : ""}
                              {r.f1_delta.toFixed(3)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {snap.confusion_matrix_highlights && (
                <div className="rounded-xl border border-[#24383D] bg-gradient-to-b from-[#0E1E22]/90 to-[#070F12]/94 shadow-[0_12px_36px_rgba(0,0,0,0.45)] backdrop-blur-md p-5">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                    Top Remaining Confusion Pairs (EXP-005, val.jsonl)
                  </h3>
                  <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
                    {snap.confusion_matrix_highlights.selected_top_10_pairs.map((p) => (
                      <div
                        key={`${p.true_label}-${p.predicted_label}`}
                        className="flex items-center justify-between rounded-lg border border-[#24383D] bg-[#081114] px-3 py-2 font-mono text-[11px]"
                      >
                        <span className="truncate text-slate-300">
                          {p.true_label} → {p.predicted_label}
                        </span>
                        <span className="ml-2 font-semibold tabular-nums text-slate-100">
                          {p.count}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {tab === "calibration" && snap.calibration && snap.uncertainty_signals && (
            <div key="calibration" className="page-fade-in space-y-5">
              <div className="rounded-xl border border-[#24383D] bg-gradient-to-b from-[#0E1E22]/90 to-[#070F12]/94 shadow-[0_12px_36px_rgba(0,0,0,0.45)] backdrop-blur-md p-5">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                  Temperature Scaling (CAL-001, T ={" "}
                  {snap.calibration.params.temperature_final.toFixed(4)})
                </h3>
                <div className="mt-3 overflow-x-auto">
                  <table className="w-full text-left font-mono text-xs tabular-nums">
                    <thead className="bg-[#122227] font-sans text-[11px] uppercase tracking-wider text-slate-400">
                      <tr>
                        <th className="px-4 py-2 font-medium">Metric</th>
                        <th className="px-4 py-2 font-medium">Raw EXP-005</th>
                        <th className="px-4 py-2 font-medium">Calibrated OOF</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#1E3136]">
                      {["ece_15_bins", "mce_15_bins", "nll", "brier_score", "mean_confidence"].map(
                        (k) => (
                          <tr key={k} className="hover:bg-[#122227]/60">
                            <td className="px-4 py-2 text-slate-300">{k}</td>
                            <td className="px-4 py-2 text-slate-400">
                              {snap.calibration?.raw_metrics[k]?.toFixed(4) ?? "—"}
                            </td>
                            <td className="px-4 py-2 font-semibold text-emerald-300">
                              {snap.calibration?.calibrated_oof_metrics[k]?.toFixed(4) ?? "—"}
                            </td>
                          </tr>
                        )
                      )}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="rounded-xl border border-[#24383D] bg-gradient-to-b from-[#0E1E22]/90 to-[#070F12]/94 shadow-[0_12px_36px_rgba(0,0,0,0.45)] backdrop-blur-md p-5">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                  Uncertainty Signals (Error Detection, positive ={" "}
                  {snap.uncertainty_signals.error_count} errors)
                </h3>
                <div className="mt-3 overflow-x-auto">
                  <table className="w-full text-left font-mono text-xs tabular-nums">
                    <thead className="bg-[#122227] font-sans text-[11px] uppercase tracking-wider text-slate-400">
                      <tr>
                        <th className="px-4 py-2 font-medium">Signal</th>
                        <th className="px-4 py-2 font-medium">AUROC</th>
                        <th className="px-4 py-2 font-medium">AUPRC</th>
                        <th className="px-4 py-2 font-medium">AURC</th>
                        <th className="px-4 py-2 font-medium">Risk@80%</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#1E3136]">
                      {Object.entries(snap.uncertainty_signals.metrics).map(([name, m]) => (
                        <tr key={name} className="hover:bg-[#122227]/60">
                          <td className="px-4 py-2 text-slate-200">{name}</td>
                          <td className="px-4 py-2 text-slate-100">{m.auroc.toFixed(4)}</td>
                          <td className="px-4 py-2 text-slate-300">{m.auprc.toFixed(4)}</td>
                          <td className="px-4 py-2 text-slate-300">{m.aurc.toFixed(6)}</td>
                          <td className="px-4 py-2 text-emerald-300">
                            {m.risk_at_coverage["80pct"]?.toFixed(4) ?? "—"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}

          {tab === "robustness" && snap.robustness_probes && (
            <div key="robustness" className="page-fade-in space-y-5">
              <div className="flex items-center gap-2.5 rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-2.5 text-xs text-amber-200">
                <EvidenceBadge source="synthetic_diagnostic" />
                <span>{snap.robustness_probes.source_note}</span>
              </div>

              <div className="perf-section overflow-hidden rounded-xl border border-[#24383D] bg-gradient-to-b from-[#0E1E22]/90 to-[#070F12]/94 shadow-[0_12px_36px_rgba(0,0,0,0.45)] backdrop-blur-md">
                <div className="border-b border-[#24383D] px-5 py-3 text-xs font-semibold uppercase tracking-wider text-slate-300">
                  Category Profiles (n = {snap.robustness_probes.eval_probe_count} eval probes)
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left font-mono text-xs tabular-nums">
                    <thead className="bg-[#122227] font-sans text-[11px] uppercase tracking-wider text-slate-400">
                      <tr>
                        <th className="px-4 py-2 font-medium">Category</th>
                        <th className="px-4 py-2 font-medium">n</th>
                        <th className="px-4 py-2 font-medium">MSP Unc.</th>
                        <th className="px-4 py-2 font-medium">Margin Unc.</th>
                        <th className="px-4 py-2 font-medium">Energy</th>
                        <th className="px-4 py-2 font-medium">Task Metric</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#1E3136]">
                      {Object.entries(snap.robustness_probes.category_stats).map(([cat, st]) => (
                        <tr key={cat} className="hover:bg-[#122227]/60">
                          <td className="px-4 py-2 text-slate-200">{cat}</td>
                          <td className="px-4 py-2 text-slate-400">{st.count}</td>
                          <td className="px-4 py-2 text-slate-200">
                            {st.signals.msp_uncertainty.mean.toFixed(3)}
                          </td>
                          <td className="px-4 py-2 text-slate-200">
                            {st.signals.margin_uncertainty.mean.toFixed(3)}
                          </td>
                          <td className="px-4 py-2 text-slate-200">
                            {st.signals.energy.mean.toFixed(2)}
                          </td>
                          <td className="px-4 py-2 text-emerald-300">
                            {st.top1_accuracy != null
                              ? `Acc ${(st.top1_accuracy * 100).toFixed(1)}%`
                              : st.both_in_top2_rate != null
                                ? `Both Top-2 ${(st.both_in_top2_rate * 100).toFixed(1)}%`
                                : "—"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="rounded-xl border border-[#24383D] bg-gradient-to-b from-[#0E1E22]/90 to-[#070F12]/94 shadow-[0_12px_36px_rgba(0,0,0,0.45)] backdrop-blur-md p-5">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                  Top Overconfident OOS Failure Examples
                </h3>
                <div className="mt-3 space-y-2 text-xs">
                  {snap.robustness_probes.top_10_overconfident_oos_failures.slice(0, 5).map((f) => (
                    <div
                      key={f.probe_id}
                      className="rounded-lg border border-[#24383D] bg-[#081114] px-3.5 py-2.5"
                    >
                      <div className="flex flex-wrap justify-between gap-2">
                        <span className="font-mono text-slate-400">
                          {f.probe_id} ({f.category})
                        </span>
                        <span className="font-mono font-semibold tabular-nums text-rose-300">
                          {(f.calibrated_conf * 100).toFixed(1)}% → {f.predicted_intent}
                        </span>
                      </div>
                      <p className="mt-1 text-slate-200">{f.text}</p>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}

          {tab === "routing" && snap.routing_optimization && snap.inference_benchmark && (
            <div key="routing" className="page-fade-in space-y-5">
              <div className="perf-section overflow-hidden rounded-xl border border-[#24383D] bg-gradient-to-b from-[#0E1E22]/90 to-[#070F12]/94 shadow-[0_12px_36px_rgba(0,0,0,0.45)] backdrop-blur-md">
                <div className="border-b border-[#24383D] px-5 py-3 text-xs font-semibold uppercase tracking-wider text-slate-300">
                  5-Fold Cross-Fitted Routing Optimization (val.jsonl)
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left font-mono text-xs tabular-nums">
                    <thead className="bg-[#122227] font-sans text-[11px] uppercase tracking-wider text-slate-400">
                      <tr>
                        <th className="px-4 py-2 font-medium">Policy</th>
                        <th className="px-4 py-2 font-medium">Target</th>
                        <th className="px-4 py-2 font-medium">OOF Cov</th>
                        <th className="px-4 py-2 font-medium">Intent Acc</th>
                        <th className="px-4 py-2 font-medium">Team Acc</th>
                        <th className="px-4 py-2 font-medium">Cost/1k (Illust.)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#1E3136]">
                      {snap.routing_optimization.runs.map((r) => (
                        <tr
                          key={`${r.policy_family}-${r.target_accuracy}`}
                          className="hover:bg-[#122227]/60"
                        >
                          <td className="px-4 py-2 text-slate-200">{r.policy_family}</td>
                          <td className="px-4 py-2 text-slate-400">
                            {(r.target_accuracy * 100).toFixed(1)}%
                          </td>
                          <td className="px-4 py-2 text-slate-200">
                            {((r.oof_metrics.auto_coverage ?? 0) * 100).toFixed(1)}%
                          </td>
                          <td className="px-4 py-2 text-emerald-300">
                            {((r.oof_metrics.auto_intent_accuracy ?? 0) * 100).toFixed(2)}%
                          </td>
                          <td className="px-4 py-2 text-slate-200">
                            {((r.oof_metrics.auto_team_accuracy ?? 0) * 100).toFixed(2)}%
                          </td>
                          <td className="px-4 py-2 text-slate-300">
                            {r.oof_metrics.illustrative_cost_per_1000?.toFixed(1) ?? "—"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="rounded-xl border border-[#24383D] bg-gradient-to-b from-[#0E1E22]/90 to-[#070F12]/94 shadow-[0_12px_36px_rgba(0,0,0,0.45)] backdrop-blur-md p-5">
                <div className="flex items-center gap-2">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                    Runtime Inference Benchmark ({snap.inference_benchmark.benchmark.device})
                  </h3>
                  <EvidenceBadge source="runtime_benchmark" />
                </div>
                <div className="mt-3 flex flex-wrap gap-6 font-mono text-xs tabular-nums text-slate-200">
                  <span>
                    Single p50: {snap.inference_benchmark.benchmark.single_latency_ms.p50} ms
                  </span>
                  <span>
                    Single p95: {snap.inference_benchmark.benchmark.single_latency_ms.p95} ms
                  </span>
                  <span>
                    Batch(16): {snap.inference_benchmark.benchmark.batch_per_query_ms} ms/query
                  </span>
                  <span className="text-emerald-300">
                    Consistency: {snap.inference_benchmark.benchmark.consistency.intent_matches}/
                    {snap.inference_benchmark.benchmark.consistency.queries_compared} exact
                  </span>
                </div>
              </div>
            </div>
          )}

          {tab === "limitations" && (
            <div key="limitations" className="page-fade-in grid grid-cols-1 gap-3 md:grid-cols-2">
              {snap.limitations.map((lim) => {
                const sevCls =
                  SEVERITY_BADGE[lim.severity.toLowerCase()] ??
                  "bg-slate-800 text-slate-300 ring-slate-700";
                return (
                  <div
                    key={lim.id}
                    className="rounded-xl border border-[#24383D] bg-gradient-to-b from-[#0E1E22]/90 to-[#070F12]/94 shadow-[0_12px_36px_rgba(0,0,0,0.45)] backdrop-blur-md p-4"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-xs font-semibold text-slate-100">
                        {lim.id}
                      </span>
                      <span
                        className={`rounded-md px-2 py-0.5 text-[10px] font-semibold uppercase ring-1 ring-inset ${sevCls}`}
                      >
                        {lim.severity}
                      </span>
                    </div>
                    <p className="mt-2 text-xs leading-relaxed text-slate-300">{lim.summary}</p>
                  </div>
                );
              })}
            </div>
          )}
        </>
      )}
    </div>
  );
}
