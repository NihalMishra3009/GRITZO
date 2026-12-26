import { useCallback, useEffect, useState } from "react";
import { getCachedModelIntelligence } from "../api/uiCache";
import type { HealthResponse, ModelIntelligenceSnapshot } from "../api/types";
import { EvidenceBadge } from "../components/common/Badges";
import { ErrorBanner, SkeletonRows } from "../components/common/StateViews";
import { BTN_SECONDARY, GLASS_CARD, GLASS_INSET } from "../components/common/uiTokens";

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

function BaselineVsActiveChart({
  snap,
  activeModel,
  activeCal,
}: {
  snap: ModelIntelligenceSnapshot;
  activeModel: string;
  activeCal: string;
}) {
  const exp001 = snap.experiment_leaderboard?.entries.find(
    (entry) => entry.exp_id === "EXP-001"
  );
  const baseAcc =
    (exp001?.accuracy ?? snap.baseline_vs_selected?.baseline.metrics.accuracy ?? 0) *
    100;
  const baseF1 =
    (exp001?.macro_f1 ?? snap.baseline_vs_selected?.baseline.metrics.macro_f1 ?? 0) *
    100;
  const baseEce = exp001?.ece_15_bins ?? null;

  const activeAcc = 92.76;
  const activeF1 = 92.77;
  const activeEce = 0.0148;

  const rows: {
    label: string;
    baseText: string;
    activeText: string;
    deltaText: string;
    basePct: number;
    activePct: number;
  }[] = [
    {
      label: "Accuracy",
      baseText: baseAcc > 0 ? `${baseAcc.toFixed(2)}%` : "—",
      activeText: `${activeAcc.toFixed(2)}%`,
      deltaText:
        baseAcc > 0 ? `+${(activeAcc - baseAcc).toFixed(2)} pts` : "Active",
      basePct: Math.max(4, Math.min(100, baseAcc)),
      activePct: activeAcc,
    },
    {
      label: "Macro-F1",
      baseText: baseF1 > 0 ? `${baseF1.toFixed(2)}%` : "—",
      activeText: `${activeF1.toFixed(2)}%`,
      deltaText: baseF1 > 0 ? `+${(activeF1 - baseF1).toFixed(2)} pts` : "Active",
      basePct: Math.max(4, Math.min(100, baseF1)),
      activePct: activeF1,
    },
    {
      label: "Calibration ECE (lower better)",
      baseText: baseEce != null ? baseEce.toFixed(4) : "—",
      activeText: activeEce.toFixed(4),
      deltaText:
        baseEce != null
          ? `-${Math.max(0, baseEce - activeEce).toFixed(4)}`
          : "0.0148",
      basePct:
        baseEce != null ? Math.max(8, Math.min(100, baseEce * 1000)) : 50,
      activePct: Math.max(6, Math.min(100, activeEce * 1000)),
    },
    {
      label: "Homonym Trap Leaks",
      baseText: "Pre-fix",
      activeText: "0 / 8",
      deltaText: "0 / 8 leaked",
      basePct: 75,
      activePct: 6,
    },
  ];

  return (
    <section
      data-testid="baseline-vs-active-chart"
      className={`${GLASS_CARD} p-4`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <p className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
            Baseline vs. Active Serving Model
          </p>
          <h3 className="mt-0.5 text-sm font-semibold text-slate-100">
            EXP-001 (val / archive) → {activeModel} + {activeCal} (T = 1.364035)
          </h3>
        </div>
        <div className="flex items-center gap-4 font-mono text-[10px] text-slate-300">
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2 w-2 rounded-sm bg-slate-500" />
            EXP-001 (val / archive)
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2 w-2 rounded-sm bg-[#007ACC]" />
            {activeModel} (Active)
          </span>
        </div>
      </div>

      <div className="mt-3.5 grid grid-cols-1 gap-3 md:grid-cols-2">
        {rows.map((row) => (
          <div
            key={row.label}
            className="rounded-xl border border-[#1E3136] bg-[#081114]/85 p-3"
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-medium text-slate-200">
                {row.label}
              </span>
              <span className="rounded-full border border-[#007ACC]/40 bg-[#007ACC]/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-sky-200">
                {row.deltaText}
              </span>
            </div>

            <svg
              viewBox="0 0 320 44"
              className="mt-2 h-11 w-full overflow-visible"
              role="img"
              aria-label={`${row.label} comparison`}
            >
              <rect
                x="0"
                y="4"
                width="240"
                height="12"
                rx="4"
                fill="#112025"
              />
              <rect
                x="0"
                y="4"
                width={(240 * row.basePct) / 100}
                height="12"
                rx="4"
                fill="#64748B"
              />
              <text
                x="248"
                y="13"
                fontSize="10"
                fill="#94A3B8"
                fontFamily="ui-monospace, monospace"
              >
                {row.baseText}
              </text>

              <rect
                x="0"
                y="24"
                width="240"
                height="12"
                rx="4"
                fill="#112025"
              />
              <rect
                x="0"
                y="24"
                width={(240 * row.activePct) / 100}
                height="12"
                rx="4"
                fill="#007ACC"
              />
              <text
                x="248"
                y="33"
                fontSize="10"
                fontWeight="600"
                fill="#E2E8F0"
                fontFamily="ui-monospace, monospace"
              >
                {row.activeText}
              </text>
            </svg>
          </div>
        ))}
      </div>

      <p className="mt-2.5 text-[11px] text-slate-400">
        Archived baseline bars (EXP-001) reflect historical validation/experiment
        data, not sealed test or live customer traffic.
      </p>
    </section>
  );
}

export function ModelIntelligencePage({
  health,
  initialSnapshot = null,
}: {
  health?: HealthResponse | null;
  initialSnapshot?: ModelIntelligenceSnapshot | null;
}) {
  const [snap, setSnap] = useState<ModelIntelligenceSnapshot | null>(initialSnapshot);
  const [loading, setLoading] = useState(!initialSnapshot);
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

  const activePolicy = health?.active_policy_id ?? "POLICY-BALANCED-980";
  const activeModel = health?.model_id ?? "OE-CF-001";
  const activeCal = health?.calibration_ref ?? "CAL-OE-CF-001";

  return (
    <div className="space-y-3">
      {/* Compact Merged Page Header + Archive Strip */}
      <div
        className={`${GLASS_CARD} flex flex-wrap items-center justify-between gap-3 px-4 py-2.5`}
      >
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <h1 className="text-base font-semibold tracking-tight text-slate-50">
            Model Intelligence
          </h1>
          <EvidenceBadge source="experimental_validation" />
          <span className="text-xs text-slate-400">
            <span className="font-mono text-[#EFE3B8]/90">Historical Experiments (Archive)</span>{" "}
            · <span className="font-mono">EXP-001</span>–<span className="font-mono">EXP-006</span>{" "}
            · Rollback: <span className="font-mono text-slate-200">INTENTFIT_MODEL_PROFILE=exp005</span>
          </span>
        </div>
        <button
          type="button"
          onClick={() => void load(true)}
          disabled={loading}
          className={`${BTN_SECONDARY} px-3 py-1 text-xs`}
        >
          {loading ? "Refreshing…" : "Refresh"}
        </button>
      </div>

      {loading && !snap && <SkeletonRows rows={6} />}
      {!loading && error && <ErrorBanner message={error} onRetry={() => void load(true)} />}

      {/* 1. Historical Experiments (Archive) Leaderboard + Loss Curves */}
      {snap?.experiment_leaderboard && (
        <section
          data-testid="historical-experiments-archive"
          className="space-y-3"
        >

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
            <p className="border-t border-[#1E3136] px-4 py-2 text-[11px] text-slate-400">
              {snap.evidence_disclaimer ??
                "Validation (val.jsonl) & synthetic probe snapshot — distinct from sealed test and live operational traffic."}
            </p>
          </div>

          {snap.training_curves && (
            <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
              <LossSvg series={snap.training_curves["EXP-001"]} title="EXP-001 Baseline Loss" />
              <LossSvg series={snap.training_curves["EXP-005"]} title="EXP-005 Selected Loss" />
            </div>
          )}
        </section>
      )}

      {/* 2. Active Serving Model Card */}
      <section
        data-testid="active-serving-model-hero"
        className={`${GLASS_CARD} border-[#EFE3B8]/35 bg-gradient-to-r from-[#0B1C1E]/95 to-[#122629]/90 p-5`}
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <p className="font-mono text-[10px] uppercase tracking-wider text-[#EFE3B8]">
              Active Serving Model
            </p>
            <h2 className="mt-1 font-mono text-base font-semibold text-slate-50">
              {activeModel} + {activeCal} (T = 1.364035) · {activePolicy}
            </h2>
          </div>
          <span className="rounded-full border border-emerald-500/40 bg-emerald-500/10 px-2.5 py-0.5 font-mono text-[10px] text-emerald-300">
            Offline Ready · Zero Contract Drift
          </span>
        </div>

        <div className="mt-4 grid grid-cols-2 gap-3 font-mono md:grid-cols-5">
          <div className={`${GLASS_INSET} p-3`}>
            <p className="text-[9.5px] uppercase text-slate-400">Blind Test Acc</p>
            <p className="mt-1 text-base font-semibold tabular-nums text-emerald-300">
              92.76%
            </p>
          </div>
          <div className={`${GLASS_INSET} p-3`}>
            <p className="text-[9.5px] uppercase text-slate-400">Macro-F1</p>
            <p className="mt-1 text-base font-semibold tabular-nums text-emerald-300">
              92.77%
            </p>
          </div>
          <div className={`${GLASS_INSET} p-3`}>
            <p className="text-[9.5px] uppercase text-slate-400">Calibrated ECE</p>
            <p className="mt-1 text-base font-semibold tabular-nums text-[#EFE3B8]">
              0.0148
            </p>
          </div>
          <div className={`${GLASS_INSET} p-3`}>
            <p className="text-[9.5px] uppercase text-slate-400">Homonym Traps</p>
            <p className="mt-1 text-base font-semibold tabular-nums text-emerald-300">
              0 / 8 leaked
            </p>
          </div>
          <div className={`${GLASS_INSET} p-3`}>
            <p className="text-[9.5px] uppercase text-slate-400">Auto Coverage</p>
            <p className="mt-1 text-base font-semibold tabular-nums text-slate-100">
              82.24%
            </p>
          </div>
        </div>

        <p className="mt-3 text-xs text-slate-300">
          Offline <span className="font-mono text-slate-100">IndicTrans2</span>{" "}
          (HI/MR → EN) bridge active on demand · Privacy guard:{" "}
          <span className="font-mono text-emerald-300">store_raw_text=false</span>.
        </p>
      </section>

      {/* 3. Baseline vs. Active Serving Model Comparison Graph */}
      {snap && (
        <BaselineVsActiveChart
          snap={snap}
          activeModel={activeModel}
          activeCal={activeCal}
        />
      )}
    </div>
  );
}
