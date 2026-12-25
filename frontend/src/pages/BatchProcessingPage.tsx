import { type FormEvent, useCallback, useEffect, useState } from "react";
import { apiClient } from "../api/client";
import type { BatchDetailResponse, BatchListResponse, HealthResponse } from "../api/types";
import { ActionBadge, EvidenceBadge, RiskBadge, StatusBadge } from "../components/common/Badges";
import { EmptyState, ErrorBanner, SkeletonRows } from "../components/common/StateViews";
import {
  BTN_ACCENT,
  BTN_SECONDARY,
  GLASS_CARD,
  GLASS_INSET,
} from "../components/common/uiTokens";
import { loadAppSettings } from "../hooks/useAppSettings";

const CONTROL_CLS =
  "rounded-xl border border-[#2A4046] bg-[#081114]/90 px-3 py-1.5 text-xs text-slate-200 placeholder-slate-500 transition-colors focus:border-[#EFE3B8]/55 focus:outline-none";

const DIST_ACCENT: Record<string, string> = {
  auto_handle: "from-[#2F6F63] to-[#6EE7B7]",
  clarify_with_top_k: "from-[#8F7A42] to-[#EFE3B8]",
  human_escalate: "from-[#8C3346] to-[#FDA4AF]",
  suspected_oos_review: "from-[#5A488C] to-[#C4B5FD]",
  high: "from-[#8C3346] to-[#FDA4AF]",
  medium: "from-[#8F7A42] to-[#EFE3B8]",
  low: "from-[#2F6F63] to-[#6EE7B7]",
};

export function BatchProcessingPage({
  health,
  onUploaded,
}: {
  health?: HealthResponse | null;
  onUploaded?: () => void;
}) {
  const activeModel = health?.model_id ?? "EXP-005";
  const activeCal =
    health?.calibration_ref ?? (activeModel === "OE-CF-001" ? "CAL-OE-CF-001" : "CAL-001");
  const [batches, setBatches] = useState<BatchListResponse | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<BatchDetailResponse | null>(null);

  const [file, setFile] = useState<File | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [textColumn, setTextColumn] = useState(() => loadAppSettings().defaultCsvTextColumn || "text");
  const [uploading, setUploading] = useState(false);

  const [actionFilter, setActionFilter] = useState("");
  const [teamFilter, setTeamFilter] = useState("");
  const [riskFilter, setRiskFilter] = useState("");

  const [loading, setLoading] = useState(true);
  const [detailLoading, setDetailLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);

  const loadBatches = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setBatches(await apiClient.listBatches());
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load batch history.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadBatches();
  }, [loadBatches]);

  const loadDetail = useCallback(
    async (batchId: string) => {
      setSelectedId(batchId);
      setDetailLoading(true);
      setError(null);
      try {
        setDetail(
          await apiClient.getBatchDetail(batchId, {
            action: actionFilter || undefined,
            team: teamFilter || undefined,
            risk_tier: riskFilter || undefined,
            limit: 100,
          })
        );
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load batch detail.");
      } finally {
        setDetailLoading(false);
      }
    },
    [actionFilter, teamFilter, riskFilter]
  );

  useEffect(() => {
    if (selectedId) void loadDetail(selectedId);
  }, [selectedId, loadDetail]);

  async function handleUpload(e: FormEvent) {
    e.preventDefault();
    if (!file) {
      setError("Select a .csv or .json file first.");
      return;
    }
    const lower = file.name.toLowerCase();
    if (!lower.endsWith(".csv") && !lower.endsWith(".json")) {
      setError("Only .csv and .json files are supported.");
      return;
    }
    if (file.size > 5 * 1024 * 1024) {
      setError("File exceeds the 5 MiB limit.");
      return;
    }
    setUploading(true);
    setError(null);
    setSuccess(null);
    try {
      const created = await apiClient.uploadBatch(file, textColumn.trim() || "text");
      setSuccess(
        `Processed ${created.processed_rows}/${created.total_rows} rows (${created.failed_rows} failed) using ${created.policy_id}.`
      );
      setFile(null);
      await loadBatches();
      await loadDetail(created.batch_id);
      onUploaded?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Batch upload failed.");
    } finally {
      setUploading(false);
    }
  }

  return (
    <div className="space-y-4">
      {/* Modern Glass Hero Header */}
      <div
        className={`${GLASS_CARD} flex flex-wrap items-center justify-between gap-3 px-4 py-3.5`}
      >
        <div>
          <p className="font-mono text-[10px] uppercase tracking-wider text-[#EFE3B8]/85">
            CHUNKED SINGLETON INFERENCE
          </p>
          <div className="mt-0.5 flex flex-wrap items-center gap-2.5">
            <h1 className="text-lg font-semibold tracking-tight text-slate-50">
              Batch Processing
            </h1>
            <EvidenceBadge source="live_operational" />
          </div>
          <p className="mt-0.5 text-xs text-slate-400">
            Upload CSV or JSON to run chunked {activeModel} + {activeCal} inference with SHA-256 redaction.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-1.5 font-mono text-[10px]">
          <span className="rounded-full border border-[#24383D] bg-[#081114]/90 px-2.5 py-1 text-slate-300">
            ≤ 5 MiB
          </span>
          <span className="rounded-full border border-[#24383D] bg-[#081114]/90 px-2.5 py-1 text-slate-300">
            ≤ 1,000 rows
          </span>
          <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-emerald-300">
            SHA-256 Only
          </span>
        </div>
      </div>

      {/* Modern Glass Drag-and-Drop Upload Zone */}
      <form
        onSubmit={(e) => void handleUpload(e)}
        onDragOver={(e) => {
          e.preventDefault();
          if (!dragOver) setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          const dropped = e.dataTransfer.files?.[0] ?? null;
          if (dropped) setFile(dropped);
        }}
        className={`${GLASS_CARD} relative overflow-hidden p-4 transition-colors duration-150 ${
          dragOver
            ? "border-[#EFE3B8]/70 shadow-[0_0_28px_rgba(239,227,184,0.16)]"
            : "border-dashed border-[#2F4B52]"
        }`}
      >
        <div
          aria-hidden="true"
          className="orb-grid-backdrop pointer-events-none absolute inset-0 opacity-45"
        />
        <div className="relative z-[1] flex flex-wrap items-end gap-4">
          <div className="min-w-[260px] flex-1">
            <label
              htmlFor="batch-file"
              className="flex items-center gap-2 text-xs font-medium text-slate-200"
            >
              <span className="flex h-6 w-6 items-center justify-center rounded-lg border border-[#EFE3B8]/35 bg-[#EFE3B8]/10 text-[#EFE3B8]">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" className="h-3.5 w-3.5">
                  <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                  <polyline points="17 8 12 3 7 8" />
                  <line x1="12" x2="12" y1="3" y2="15" />
                </svg>
              </span>
              Drop or select batch file (.csv or .json)
            </label>
            <input
              id="batch-file"
              type="file"
              accept=".csv,.json"
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              className="mt-2.5 block w-full text-xs text-slate-300 file:mr-3 file:rounded-xl file:border file:border-[#2F4B52] file:bg-gradient-to-b file:from-[#162B31] file:to-[#0A161A] file:px-3.5 file:py-1.5 file:text-xs file:font-medium file:text-slate-100 file:transition-colors hover:file:border-[#EFE3B8]/55"
            />
            {file && (
              <div className="mt-2 inline-flex items-center gap-2 rounded-full border border-emerald-500/35 bg-emerald-500/10 px-2.5 py-0.5 font-mono text-[10.5px] tabular-nums text-emerald-300">
                <span>
                  {file.name} ({(file.size / 1024).toFixed(1)} KiB)
                </span>
                <button
                  type="button"
                  onClick={() => setFile(null)}
                  aria-label="Remove selected file"
                  className="rounded-full px-1 text-slate-300 transition hover:text-[#EFE3B8]"
                >
                  ×
                </button>
              </div>
            )}
          </div>
          <div className="w-48">
            <label htmlFor="batch-col" className="block text-xs font-medium text-slate-200">
              Message column/key
            </label>
            <input
              id="batch-col"
              type="text"
              value={textColumn}
              onChange={(e) => setTextColumn(e.target.value)}
              className={`mt-2.5 w-full font-mono ${CONTROL_CLS}`}
            />
          </div>
          <button
            type="submit"
            disabled={uploading}
            className={`${BTN_ACCENT} rounded-xl px-4 py-2 text-xs font-semibold`}
          >
            {uploading ? "Processing batch…" : "Upload & Run Batch"}
          </button>
        </div>
      </form>

      {error && <ErrorBanner message={error} onRetry={() => void loadBatches()} />}
      {success && (
        <div className="rounded-xl border border-emerald-500/35 bg-emerald-500/10 px-4 py-2.5 text-xs font-medium text-emerald-200">
          {success}
        </div>
      )}

      {/* Batch History */}
      <div className={`${GLASS_CARD} perf-section overflow-hidden`}>
        <div className="flex items-center justify-between border-b border-[#1E3136] px-4 py-3">
          <h3 className="font-mono text-[11px] font-semibold uppercase tracking-wider text-slate-300">
            Batch History
          </h3>
          <button
            type="button"
            onClick={() => void loadBatches()}
            className={`${BTN_SECONDARY} px-3 py-1 text-xs`}
          >
            Refresh
          </button>
        </div>
        {loading && !batches ? (
          <div className="p-4">
            <SkeletonRows rows={4} />
          </div>
        ) : !batches || batches.items.length === 0 ? (
          <div className="p-5">
            <EmptyState
              title="No batches processed yet"
              description={`Upload a CSV or JSON file above to run batched ${activeModel} inference.`}
            />
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-[#081114]/90 text-[10.5px] uppercase tracking-wider text-slate-400">
                <tr>
                  <th className="px-4 py-2.5 font-medium">File</th>
                  <th className="px-4 py-2.5 font-medium">Rows (OK / Failed)</th>
                  <th className="px-4 py-2.5 font-medium">Policy</th>
                  <th className="px-4 py-2.5 font-medium">Avg Latency</th>
                  <th className="px-4 py-2.5 font-medium">Status</th>
                  <th className="px-4 py-2.5 font-medium">Created (UTC)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1E3136]/80">
                {batches.items.map((b) => {
                  const isSel = b.batch_id === selectedId;
                  return (
                    <tr
                      key={b.batch_id}
                      onClick={() => void loadDetail(b.batch_id)}
                      className={`cursor-pointer transition-colors ${
                        isSel
                          ? "bg-gradient-to-r from-[#172C31]/90 via-[#1B2F32]/85 to-[#28251A]/65 shadow-[inset_2px_0_0_#EFE3B8]"
                          : "hover:bg-[#122227]/55"
                      }`}
                    >
                      <td className="px-4 py-2.5 font-mono text-slate-100">{b.source_filename}</td>
                      <td className="px-4 py-2.5 font-mono tabular-nums text-slate-300">
                        {b.total_rows} ({b.processed_rows} /{" "}
                        <span className={b.failed_rows > 0 ? "font-semibold text-rose-300" : ""}>
                          {b.failed_rows}
                        </span>
                        )
                      </td>
                      <td className="px-4 py-2.5 font-mono text-[#EFE3B8]/85">{b.policy_id}</td>
                      <td className="px-4 py-2.5 font-mono tabular-nums text-slate-300">
                        {b.batch_metadata.avg_ms_per_query != null
                          ? `${b.batch_metadata.avg_ms_per_query} ms/row`
                          : "—"}
                      </td>
                      <td className="px-4 py-2.5">
                        <span className="inline-flex rounded-full border border-[#24383D] bg-[#081114]/80 px-2 py-0.5 font-mono text-[10px] capitalize text-slate-200">
                          {b.status}
                        </span>
                      </td>
                      <td className="px-4 py-2.5 font-mono text-[11px] tabular-nums text-slate-400">
                        {b.created_at.slice(0, 19).replace("T", " ")}Z
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {detailLoading && !detail && <SkeletonRows rows={5} />}

      {detail && (
        <div className={`${GLASS_CARD} perf-section space-y-4 p-4`}>
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#1E3136] pb-3">
            <div>
              <h3 className="text-sm font-semibold text-slate-100">
                Batch Results:{" "}
                <span className="font-mono text-emerald-300">{detail.batch.source_filename}</span>
              </h3>
              <p className="mt-0.5 font-mono text-[11px] text-slate-500">{detail.batch.batch_id}</p>
            </div>
            <div className="flex flex-wrap gap-2">
              <a
                href={apiClient.batchExportUrl(detail.batch.batch_id, "csv", {
                  action: actionFilter || undefined,
                  team: teamFilter || undefined,
                  risk_tier: riskFilter || undefined,
                })}
                className={`${BTN_SECONDARY} px-3.5 py-1.5 text-xs`}
              >
                Export CSV (Safe)
              </a>
              <a
                href={apiClient.batchExportUrl(detail.batch.batch_id, "json", {
                  action: actionFilter || undefined,
                  team: teamFilter || undefined,
                  risk_tier: riskFilter || undefined,
                })}
                className={`${BTN_SECONDARY} px-3.5 py-1.5 text-xs`}
              >
                Export JSON
              </a>
            </div>
          </div>

          {/* Batch Summary KPIs */}
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div className={`${GLASS_INSET} p-3`}>
              <p className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
                Total Rows
              </p>
              <p className="mt-1 font-mono text-xl font-semibold tabular-nums text-slate-50">
                {detail.batch.total_rows}
              </p>
            </div>
            <div className={`${GLASS_INSET} p-3`}>
              <p className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
                Processed
              </p>
              <p className="mt-1 font-mono text-xl font-semibold tabular-nums text-emerald-300">
                {detail.batch.processed_rows}
              </p>
            </div>
            <div className={`${GLASS_INSET} p-3`}>
              <p className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
                Failed
              </p>
              <p
                className={`mt-1 font-mono text-xl font-semibold tabular-nums ${
                  detail.batch.failed_rows > 0 ? "text-rose-300" : "text-slate-100"
                }`}
              >
                {detail.batch.failed_rows}
              </p>
            </div>
            <div className={`${GLASS_INSET} p-3`}>
              <p className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
                Avg / Row
              </p>
              <p className="mt-1 font-mono text-xl font-semibold tabular-nums text-[#EFE3B8]">
                {detail.batch.batch_metadata.avg_ms_per_query != null
                  ? `${detail.batch.batch_metadata.avg_ms_per_query} ms`
                  : "—"}
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            {(
              [
                ["Routing Distribution", detail.batch.batch_metadata.by_routing_action],
                ["Risk Distribution", detail.batch.batch_metadata.by_risk_tier],
                ["Team Distribution", detail.batch.batch_metadata.by_support_team],
              ] as const
            ).map(([label, counts]) => {
              const entries = Object.entries(counts ?? {});
              const totalCount = entries.reduce((sum, [, v]) => sum + Number(v), 0) || 1;
              return (
                <div key={label} className={`${GLASS_INSET} p-3.5`}>
                  <p className="font-mono text-[10.5px] font-semibold uppercase tracking-wider text-slate-300">
                    {label}
                  </p>
                  <div className="mt-2.5 space-y-2 font-mono text-[11px] tabular-nums">
                    {entries.map(([k, v]) => {
                      const pct = Math.max(0, Math.min(100, (Number(v) / totalCount) * 100));
                      const grad = DIST_ACCENT[k] ?? "from-[#23454C] to-[#8FB8BE]";
                      return (
                        <div key={k} className="space-y-1">
                          <div className="flex justify-between gap-2 text-slate-400">
                            <span className="truncate">{k}</span>
                            <span className="shrink-0 text-slate-100">{v}</span>
                          </div>
                          <div className="h-1.5 overflow-hidden rounded-full bg-[#0D191D]">
                            <div
                              className={`h-full rounded-full bg-gradient-to-r ${grad}`}
                              style={{ width: `${Math.max(3, pct)}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>

          {detail.batch.batch_metadata.row_errors &&
            detail.batch.batch_metadata.row_errors.length > 0 && (
              <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-3.5 text-xs text-amber-200">
                <p className="font-semibold">
                  Per-record validation errors ({detail.batch.batch_metadata.row_errors.length})
                </p>
                <ul className="mt-1.5 list-inside list-disc space-y-0.5 font-mono text-[11px]">
                  {detail.batch.batch_metadata.row_errors.map((re) => (
                    <li key={`${re.row}-${re.error}`}>
                      Row {re.row}: {re.error}
                    </li>
                  ))}
                </ul>
              </div>
            )}

          <div className="flex flex-wrap gap-2">
            <select
              value={actionFilter}
              onChange={(e) => setActionFilter(e.target.value)}
              className={CONTROL_CLS}
            >
              <option value="">All actions</option>
              <option value="auto_handle">auto_handle</option>
              <option value="clarify_with_top_k">clarify_with_top_k</option>
              <option value="human_escalate">human_escalate</option>
              <option value="suspected_oos_review">suspected_oos_review</option>
            </select>
            <select
              value={riskFilter}
              onChange={(e) => setRiskFilter(e.target.value)}
              className={CONTROL_CLS}
            >
              <option value="">All risks</option>
              <option value="high">high</option>
              <option value="medium">medium</option>
              <option value="low">low</option>
            </select>
            <input
              type="text"
              value={teamFilter}
              onChange={(e) => setTeamFilter(e.target.value)}
              placeholder="Filter team (exact)..."
              className={CONTROL_CLS}
            />
          </div>

          <div className="overflow-x-auto rounded-xl border border-[#24383D] bg-[#081114]/65">
            <table className="w-full text-left text-xs">
              <thead className="bg-[#081114] text-[10.5px] uppercase tracking-wider text-slate-400">
                <tr>
                  <th className="px-3.5 py-2.5 font-medium">Intent</th>
                  <th className="px-3.5 py-2.5 font-medium">Team</th>
                  <th className="px-3.5 py-2.5 font-medium">Risk</th>
                  <th className="px-3.5 py-2.5 font-medium">Action</th>
                  <th className="px-3.5 py-2.5 font-medium">Conf.</th>
                  <th className="px-3.5 py-2.5 font-medium">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1E3136]/80">
                {detail.items.map((t) => (
                  <tr key={t.ticket_id} className="hover:bg-[#122227]/55">
                    <td className="px-3.5 py-2.5 font-mono text-slate-100">{t.predicted_intent}</td>
                    <td className="px-3.5 py-2.5 font-mono text-slate-400">{t.support_team}</td>
                    <td className="px-3.5 py-2.5">
                      <RiskBadge risk={t.risk_tier} />
                    </td>
                    <td className="px-3.5 py-2.5">
                      <ActionBadge action={t.routing_action} />
                    </td>
                    <td className="px-3.5 py-2.5 font-mono tabular-nums text-slate-200">
                      {(t.calibrated_confidence * 100).toFixed(1)}%
                    </td>
                    <td className="px-3.5 py-2.5">
                      <StatusBadge status={t.status} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
