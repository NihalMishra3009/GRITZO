import { useCallback, useEffect, useState } from "react";
import { apiClient } from "../api/client";
import type { ModelIntelligenceSnapshot } from "../api/types";
import { EvidenceBadge, RiskBadge } from "../components/Badges";
import { ErrorBanner, LoadingState } from "../components/StateViews";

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
  const h = 150;
  const pad = 28;
  const maxLoss = Math.max(...series.flatMap((d) => [d.train_loss, d.val_loss]), 0.5);
  const xPos = (idx: number) =>
    pad + (series.length === 1 ? 0 : (idx / (series.length - 1)) * (w - pad * 2));
  const yPos = (val: number) => h - pad - (val / maxLoss) * (h - pad * 2);
  const toPath = (key: "train_loss" | "val_loss") =>
    series.map((d, i) => `${i === 0 ? "M" : "L"}${xPos(i).toFixed(1)},${yPos(d[key]).toFixed(1)}`).join(" ");

  return (
    <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
      <p className="text-xs font-semibold text-slate-800">{title}</p>
      <svg viewBox={`0 0 ${w} ${h}`} className="mt-2 w-full">
        <line x1={pad} y1={h - pad} x2={w - pad} y2={h - pad} stroke="#cbd5e1" />
        <line x1={pad} y1={pad} x2={pad} y2={h - pad} stroke="#cbd5e1" />
        <path d={toPath("train_loss")} fill="none" stroke="#2563eb" strokeWidth="2" />
        <path d={toPath("val_loss")} fill="none" stroke="#dc2626" strokeWidth="2" />
        {series.map((d, i) => (
          <text
            key={d.epoch}
            x={xPos(i)}
            y={h - 10}
            fontSize="9"
            textAnchor="middle"
            fill="#64748b"
          >
            E{d.epoch}
          </text>
        ))}
        <text x={4} y={pad + 4} fontSize="9" fill="#64748b">
          {maxLoss.toFixed(1)}
        </text>
        <text x={8} y={h - pad} fontSize="9" fill="#64748b">
          0
        </text>
      </svg>
      <div className="mt-1 flex gap-4 text-[10px] text-slate-600">
        <span className="flex items-center gap-1">
          <span className="inline-block h-2 w-2 rounded-full bg-blue-600" /> Train Loss
        </span>
        <span className="flex items-center gap-1">
          <span className="inline-block h-2 w-2 rounded-full bg-red-600" /> Val Loss
        </span>
      </div>
    </div>
  );
}

export function ModelIntelligencePage() {
  const [snap, setSnap] = useState<ModelIntelligenceSnapshot | null>(null);
  const [tab, setTab] = useState<TabKey>("experiments");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setSnap(await apiClient.getModelIntelligence());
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
    { key: "dataset", label: "Dataset & Intents" },
    { key: "calibration", label: "Calibration & Signals" },
    { key: "robustness", label: "Synthetic Probes" },
    { key: "routing", label: "Routing & Latency" },
    { key: "limitations", label: "Limitations" },
  ];

  return (
    <div className="space-y-6">
      <div>
        <div className="flex flex-wrap items-center gap-2.5">
          <h1 className="text-xl font-semibold tracking-tight text-slate-900">
            Model Intelligence
          </h1>
          <EvidenceBadge source="experimental_validation" />
        </div>
        <p className="mt-1 text-sm text-slate-500">
          Verified Phase 1–5D evidence snapshot. Distinct from live PostgreSQL operational traffic.
        </p>
      </div>

      {loading && <LoadingState label="Loading versioned evidence snapshot..." />}
      {!loading && error && <ErrorBanner message={error} onRetry={() => void load()} />}

      {!loading && snap && (
        <>
          <div className="rounded-lg border border-indigo-200 bg-indigo-50 px-4 py-2.5 text-xs text-indigo-900">
            {snap.evidence_disclaimer} Official test split status:{" "}
            <span className="font-mono font-semibold">{snap.official_test_set_status}</span>.
          </div>

          <div className="flex flex-wrap gap-1.5 border-b border-slate-200 pb-2">
            {tabs.map((t) => (
              <button
                key={t.key}
                type="button"
                onClick={() => setTab(t.key)}
                className={`rounded-lg px-3 py-1.5 text-xs font-medium ${
                  tab === t.key
                    ? "bg-slate-900 text-white"
                    : "bg-white text-slate-600 ring-1 ring-inset ring-slate-200 hover:bg-slate-100"
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>

          {tab === "experiments" && snap.baseline_vs_selected && snap.experiment_leaderboard && (
            <div className="space-y-5">
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-4">
                {[
                  ["Accuracy", snap.baseline_vs_selected.baseline.metrics.accuracy, snap.baseline_vs_selected.selected.metrics.accuracy],
                  ["Macro-F1", snap.baseline_vs_selected.baseline.metrics.macro_f1, snap.baseline_vs_selected.selected.metrics.macro_f1],
                  ["Weighted-F1", snap.baseline_vs_selected.baseline.metrics.weighted_f1, snap.baseline_vs_selected.selected.metrics.weighted_f1],
                ].map(([label, base, sel]) => (
                  <div key={String(label)} className="rounded-xl border border-slate-200 bg-white p-4">
                    <p className="text-xs text-slate-500">{label} (val.jsonl)</p>
                    <p className="mt-1 font-mono text-xl font-semibold text-slate-900">
                      {(Number(sel) * 100).toFixed(2)}%
                    </p>
                    <p className="mt-1 font-mono text-[11px] text-emerald-700">
                      Baseline: {(Number(base) * 100).toFixed(2)}% (+
                      {((Number(sel) - Number(base)) * 100).toFixed(2)} pts)
                    </p>
                  </div>
                ))}
                <div className="rounded-xl border border-slate-200 bg-white p-4">
                  <p className="text-xs text-slate-500">Errors (n = 2,001)</p>
                  <p className="mt-1 font-mono text-xl font-semibold text-slate-900">
                    {snap.baseline_vs_selected.selected.metrics.num_errors}
                  </p>
                  <p className="mt-1 font-mono text-[11px] text-emerald-700">
                    Baseline: {snap.baseline_vs_selected.baseline.metrics.num_errors} (
                    {snap.baseline_vs_selected.deltas.num_errors})
                  </p>
                </div>
              </div>

              <div className="overflow-hidden rounded-xl border border-slate-200 bg-white">
                <div className="border-b border-slate-200 px-5 py-3 text-sm font-semibold text-slate-800">
                  Experiment Leaderboard (EXP-001 to EXP-006)
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-slate-50 text-slate-500">
                      <tr>
                        <th className="px-4 py-2 font-medium">ID</th>
                        <th className="px-4 py-2 font-medium">Accuracy</th>
                        <th className="px-4 py-2 font-medium">Macro-F1</th>
                        <th className="px-4 py-2 font-medium">Val Loss</th>
                        <th className="px-4 py-2 font-medium">ECE</th>
                        <th className="px-4 py-2 font-medium">Zero-F1</th>
                        <th className="px-4 py-2 font-medium">Errors</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono">
                      {snap.experiment_leaderboard.entries.map((e) => (
                        <tr key={e.exp_id} className={e.exp_id === "EXP-005" ? "bg-emerald-50/50" : ""}>
                          <td className="px-4 py-2 font-semibold">{e.exp_id}</td>
                          <td className="px-4 py-2">
                            {e.accuracy != null ? `${(e.accuracy * 100).toFixed(2)}%` : "—"}
                          </td>
                          <td className="px-4 py-2">
                            {e.macro_f1 != null ? `${(e.macro_f1 * 100).toFixed(2)}%` : "—"}
                          </td>
                          <td className="px-4 py-2">{e.val_loss?.toFixed(4) ?? "—"}</td>
                          <td className="px-4 py-2">{e.ece_15_bins?.toFixed(4) ?? "—"}</td>
                          <td className="px-4 py-2">{e.zero_f1_count ?? "—"}</td>
                          <td className="px-4 py-2">{e.num_errors ?? "—"}</td>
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
            <div className="space-y-5">
              <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
                <div className="rounded-xl border border-slate-200 bg-white p-4">
                  <p className="text-xs text-slate-500">Official Train Rows</p>
                  <p className="mt-1 font-mono text-xl font-semibold">
                    {snap.dataset_overview.class_distribution.total_train_split_rows}
                  </p>
                </div>
                <div className="rounded-xl border border-slate-200 bg-white p-4">
                  <p className="text-xs text-slate-500">Intent Classes</p>
                  <p className="mt-1 font-mono text-xl font-semibold">
                    {snap.dataset_overview.class_distribution.num_classes}
                  </p>
                </div>
                <div className="rounded-xl border border-slate-200 bg-white p-4">
                  <p className="text-xs text-slate-500">Imbalance Ratio</p>
                  <p className="mt-1 font-mono text-xl font-semibold">
                    {snap.dataset_overview.class_distribution.imbalance_ratio_max_min.toFixed(2)}x
                  </p>
                </div>
                <div className="rounded-xl border border-slate-200 bg-white p-4">
                  <p className="text-xs text-slate-500">Max Tokens (DistilBERT)</p>
                  <p className="mt-1 font-mono text-xl font-semibold">
                    {snap.dataset_overview.lengths.distilbert_token_length?.p100 ?? "—"}
                  </p>
                </div>
              </div>

              {snap.per_intent_performance && (
                <div className="overflow-hidden rounded-xl border border-slate-200 bg-white">
                  <div className="border-b border-slate-200 px-5 py-3 text-sm font-semibold text-slate-800">
                    Per-Intent F1 Comparison (Weakest 20 of 77 in EXP-005)
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-slate-50 text-slate-500">
                        <tr>
                          <th className="px-4 py-2 font-medium">Intent</th>
                          <th className="px-4 py-2 font-medium">Team</th>
                          <th className="px-4 py-2 font-medium">Risk</th>
                          <th className="px-4 py-2 font-medium">Val n</th>
                          <th className="px-4 py-2 font-medium">EXP-001 F1</th>
                          <th className="px-4 py-2 font-medium">EXP-005 F1</th>
                          <th className="px-4 py-2 font-medium">Delta</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {snap.per_intent_performance.intents.slice(0, 20).map((r) => (
                          <tr key={r.intent}>
                            <td className="px-4 py-2 font-mono">{r.intent}</td>
                            <td className="px-4 py-2 font-mono text-[11px] text-slate-600">{r.support_team}</td>
                            <td className="px-4 py-2"><RiskBadge risk={r.risk_tier} /></td>
                            <td className="px-4 py-2 font-mono">{r.support_val}</td>
                            <td className="px-4 py-2 font-mono">{r.baseline_f1.toFixed(3)}</td>
                            <td className="px-4 py-2 font-mono font-semibold">{r.selected_f1.toFixed(3)}</td>
                            <td className="px-4 py-2 font-mono text-emerald-700">
                              {r.f1_delta >= 0 ? "+" : ""}{r.f1_delta.toFixed(3)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {snap.confusion_matrix_highlights && (
                <div className="rounded-xl border border-slate-200 bg-white p-5">
                  <h3 className="text-sm font-semibold text-slate-800">
                    Top Remaining Confusion Pairs (EXP-005, val.jsonl)
                  </h3>
                  <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
                    {snap.confusion_matrix_highlights.selected_top_10_pairs.map((p) => (
                      <div
                        key={`${p.true_label}-${p.predicted_label}`}
                        className="flex items-center justify-between rounded bg-slate-50 px-3 py-2 font-mono text-[11px]"
                      >
                        <span className="truncate">
                          {p.true_label} → {p.predicted_label}
                        </span>
                        <span className="ml-2 font-semibold text-slate-800">{p.count}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {tab === "calibration" && snap.calibration && snap.uncertainty_signals && (
            <div className="space-y-5">
              <div className="rounded-xl border border-slate-200 bg-white p-5">
                <h3 className="text-sm font-semibold text-slate-800">
                  Temperature Scaling (CAL-001, T = {snap.calibration.params.temperature_final.toFixed(4)})
                </h3>
                <div className="mt-3 overflow-x-auto">
                  <table className="w-full text-left text-xs font-mono">
                    <thead className="bg-slate-50 text-slate-500 font-sans">
                      <tr>
                        <th className="px-4 py-2 font-medium">Metric</th>
                        <th className="px-4 py-2 font-medium">Raw EXP-005</th>
                        <th className="px-4 py-2 font-medium">Calibrated OOF</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {["ece_15_bins", "mce_15_bins", "nll", "brier_score", "mean_confidence"].map((k) => (
                        <tr key={k}>
                          <td className="px-4 py-2">{k}</td>
                          <td className="px-4 py-2">{snap.calibration?.raw_metrics[k]?.toFixed(4) ?? "—"}</td>
                          <td className="px-4 py-2 font-semibold text-emerald-700">
                            {snap.calibration?.calibrated_oof_metrics[k]?.toFixed(4) ?? "—"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="rounded-xl border border-slate-200 bg-white p-5">
                <h3 className="text-sm font-semibold text-slate-800">
                  Uncertainty Signals (Error Detection, positive = {snap.uncertainty_signals.error_count} errors)
                </h3>
                <div className="mt-3 overflow-x-auto">
                  <table className="w-full text-left text-xs font-mono">
                    <thead className="bg-slate-50 text-slate-500 font-sans">
                      <tr>
                        <th className="px-4 py-2 font-medium">Signal</th>
                        <th className="px-4 py-2 font-medium">AUROC</th>
                        <th className="px-4 py-2 font-medium">AUPRC</th>
                        <th className="px-4 py-2 font-medium">AURC</th>
                        <th className="px-4 py-2 font-medium">Risk@80%</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {Object.entries(snap.uncertainty_signals.metrics).map(([name, m]) => (
                        <tr key={name}>
                          <td className="px-4 py-2">{name}</td>
                          <td className="px-4 py-2">{m.auroc.toFixed(4)}</td>
                          <td className="px-4 py-2">{m.auprc.toFixed(4)}</td>
                          <td className="px-4 py-2">{m.aurc.toFixed(6)}</td>
                          <td className="px-4 py-2">{m.risk_at_coverage["80pct"]?.toFixed(4) ?? "—"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}

          {tab === "robustness" && snap.robustness_probes && (
            <div className="space-y-5">
              <div className="flex items-center gap-2 rounded-lg border border-amber-200 bg-amber-50 px-4 py-2.5 text-xs text-amber-900">
                <EvidenceBadge source="synthetic_diagnostic" />
                <span>{snap.robustness_probes.source_note}</span>
              </div>

              <div className="overflow-hidden rounded-xl border border-slate-200 bg-white">
                <div className="border-b border-slate-200 px-5 py-3 text-sm font-semibold text-slate-800">
                  Category Profiles (n = {snap.robustness_probes.eval_probe_count} eval probes)
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs font-mono">
                    <thead className="bg-slate-50 text-slate-500 font-sans">
                      <tr>
                        <th className="px-4 py-2 font-medium">Category</th>
                        <th className="px-4 py-2 font-medium">n</th>
                        <th className="px-4 py-2 font-medium">MSP Unc.</th>
                        <th className="px-4 py-2 font-medium">Margin Unc.</th>
                        <th className="px-4 py-2 font-medium">Energy</th>
                        <th className="px-4 py-2 font-medium">Task Metric</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {Object.entries(snap.robustness_probes.category_stats).map(([cat, st]) => (
                        <tr key={cat}>
                          <td className="px-4 py-2">{cat}</td>
                          <td className="px-4 py-2">{st.count}</td>
                          <td className="px-4 py-2">{st.signals.msp_uncertainty.mean.toFixed(3)}</td>
                          <td className="px-4 py-2">{st.signals.margin_uncertainty.mean.toFixed(3)}</td>
                          <td className="px-4 py-2">{st.signals.energy.mean.toFixed(2)}</td>
                          <td className="px-4 py-2">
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

              <div className="rounded-xl border border-slate-200 bg-white p-5">
                <h3 className="text-sm font-semibold text-slate-800">
                  Top Overconfident OOS Failure Examples
                </h3>
                <div className="mt-3 space-y-2 text-xs">
                  {snap.robustness_probes.top_10_overconfident_oos_failures.slice(0, 5).map((f) => (
                    <div key={f.probe_id} className="rounded bg-slate-50 px-3 py-2">
                      <div className="flex flex-wrap justify-between gap-2">
                        <span className="font-mono text-slate-500">{f.probe_id} ({f.category})</span>
                        <span className="font-mono font-semibold text-rose-700">
                          {(f.calibrated_conf * 100).toFixed(1)}% → {f.predicted_intent}
                        </span>
                      </div>
                      <p className="mt-1 text-slate-700">{f.text}</p>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}

          {tab === "routing" && snap.routing_optimization && snap.inference_benchmark && (
            <div className="space-y-5">
              <div className="overflow-hidden rounded-xl border border-slate-200 bg-white">
                <div className="border-b border-slate-200 px-5 py-3 text-sm font-semibold text-slate-800">
                  5-Fold Cross-Fitted Routing Optimization (val.jsonl)
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs font-mono">
                    <thead className="bg-slate-50 text-slate-500 font-sans">
                      <tr>
                        <th className="px-4 py-2 font-medium">Policy</th>
                        <th className="px-4 py-2 font-medium">Target</th>
                        <th className="px-4 py-2 font-medium">OOF Cov</th>
                        <th className="px-4 py-2 font-medium">Intent Acc</th>
                        <th className="px-4 py-2 font-medium">Team Acc</th>
                        <th className="px-4 py-2 font-medium">Cost/1k (Illust.)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {snap.routing_optimization.runs.map((r) => (
                        <tr key={`${r.policy_family}-${r.target_accuracy}`}>
                          <td className="px-4 py-2">{r.policy_family}</td>
                          <td className="px-4 py-2">{(r.target_accuracy * 100).toFixed(1)}%</td>
                          <td className="px-4 py-2">{((r.oof_metrics.auto_coverage ?? 0) * 100).toFixed(1)}%</td>
                          <td className="px-4 py-2">{((r.oof_metrics.auto_intent_accuracy ?? 0) * 100).toFixed(2)}%</td>
                          <td className="px-4 py-2">{((r.oof_metrics.auto_team_accuracy ?? 0) * 100).toFixed(2)}%</td>
                          <td className="px-4 py-2">{r.oof_metrics.illustrative_cost_per_1000?.toFixed(1) ?? "—"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="rounded-xl border border-slate-200 bg-white p-5">
                <div className="flex items-center gap-2">
                  <h3 className="text-sm font-semibold text-slate-800">
                    Runtime Inference Benchmark ({snap.inference_benchmark.benchmark.device})
                  </h3>
                  <EvidenceBadge source="runtime_benchmark" />
                </div>
                <div className="mt-3 flex flex-wrap gap-6 font-mono text-xs text-slate-700">
                  <span>Single p50: {snap.inference_benchmark.benchmark.single_latency_ms.p50} ms</span>
                  <span>Single p95: {snap.inference_benchmark.benchmark.single_latency_ms.p95} ms</span>
                  <span>Batch(16): {snap.inference_benchmark.benchmark.batch_per_query_ms} ms/query</span>
                  <span>
                    Consistency: {snap.inference_benchmark.benchmark.consistency.intent_matches}/
                    {snap.inference_benchmark.benchmark.consistency.queries_compared} exact
                  </span>
                </div>
              </div>
            </div>
          )}

          {tab === "limitations" && (
            <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
              {snap.limitations.map((lim) => (
                <div key={lim.id} className="rounded-xl border border-slate-200 bg-white p-4">
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-xs font-semibold text-slate-800">{lim.id}</span>
                    <span className="rounded bg-slate-100 px-2 py-0.5 text-[10px] font-medium uppercase text-slate-600">
                      {lim.severity}
                    </span>
                  </div>
                  <p className="mt-2 text-xs text-slate-600">{lim.summary}</p>
                </div>
              ))}
            </div>
          )}
        </>
      )}
    </div>
  );
}
