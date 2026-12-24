import { type FormEvent, useCallback, useEffect, useState } from "react";
import { apiClient } from "../api/client";
import type { BatchDetailResponse, BatchListResponse } from "../api/types";
import { ActionBadge, EvidenceBadge, RiskBadge, StatusBadge } from "../components/Badges";
import { EmptyState, ErrorBanner, LoadingState } from "../components/StateViews";

export function BatchProcessingPage({ onUploaded }: { onUploaded?: () => void }) {
  const [batches, setBatches] = useState<BatchListResponse | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<BatchDetailResponse | null>(null);

  const [file, setFile] = useState<File | null>(null);
  const [textColumn, setTextColumn] = useState("text");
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
    <div className="space-y-6">
      <div>
        <div className="flex items-center gap-2.5">
          <h1 className="text-xl font-semibold tracking-tight text-slate-900">Batch Processing</h1>
          <EvidenceBadge source="live_operational" />
        </div>
        <p className="mt-1 text-sm text-slate-500">
          Upload CSV or JSON (max 5 MiB, 1,000 rows). Runs chunked singleton inference and stores
          SHA-256 metadata only by default.
        </p>
      </div>

      <form
        onSubmit={(e) => void handleUpload(e)}
        className="flex flex-wrap items-end gap-4 rounded-xl border border-slate-200 bg-white p-5"
      >
        <div className="min-w-[240px] flex-1">
          <label htmlFor="batch-file" className="block text-xs font-medium text-slate-700">
            Batch file (.csv or .json)
          </label>
          <input
            id="batch-file"
            type="file"
            accept=".csv,.json"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            className="mt-1.5 block w-full text-xs text-slate-600 file:mr-3 file:rounded-md file:border file:border-slate-300 file:bg-slate-50 file:px-3 file:py-1.5 file:text-xs file:font-medium"
          />
        </div>
        <div className="w-40">
          <label htmlFor="batch-col" className="block text-xs font-medium text-slate-700">
            Message column/key
          </label>
          <input
            id="batch-col"
            type="text"
            value={textColumn}
            onChange={(e) => setTextColumn(e.target.value)}
            className="mt-1.5 w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
          />
        </div>
        <button
          type="submit"
          disabled={uploading}
          className="rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-60"
        >
          {uploading ? "Processing batch..." : "Upload & Run Batch"}
        </button>
      </form>

      {error && <ErrorBanner message={error} onRetry={() => void loadBatches()} />}
      {success && (
        <div className="rounded-lg border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-xs font-medium text-emerald-800">
          {success}
        </div>
      )}

      <div className="rounded-xl border border-slate-200 bg-white">
        <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3.5">
          <h3 className="text-sm font-semibold text-slate-800">Batch History</h3>
          <button
            type="button"
            onClick={() => void loadBatches()}
            className="rounded border border-slate-300 px-2.5 py-1 text-xs text-slate-600 hover:bg-slate-50"
          >
            Refresh
          </button>
        </div>
        {loading ? (
          <div className="p-4">
            <LoadingState label="Loading batch history..." />
          </div>
        ) : !batches || batches.items.length === 0 ? (
          <div className="p-5">
            <EmptyState
              title="No batches processed yet"
              description="Upload a CSV or JSON file above to run batched EXP-005 inference."
            />
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-500">
                <tr>
                  <th className="px-4 py-2.5 font-medium">File</th>
                  <th className="px-4 py-2.5 font-medium">Rows (OK / Failed)</th>
                  <th className="px-4 py-2.5 font-medium">Policy</th>
                  <th className="px-4 py-2.5 font-medium">Avg Latency</th>
                  <th className="px-4 py-2.5 font-medium">Status</th>
                  <th className="px-4 py-2.5 font-medium">Created (UTC)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {batches.items.map((b) => (
                  <tr
                    key={b.batch_id}
                    onClick={() => void loadDetail(b.batch_id)}
                    className={`cursor-pointer ${
                      b.batch_id === selectedId ? "bg-slate-100" : "hover:bg-slate-50"
                    }`}
                  >
                    <td className="px-4 py-2.5 font-mono text-slate-800">{b.source_filename}</td>
                    <td className="px-4 py-2.5 tabular-nums">
                      {b.total_rows} ({b.processed_rows} /{" "}
                      <span className={b.failed_rows > 0 ? "text-rose-700 font-medium" : ""}>
                        {b.failed_rows}
                      </span>
                      )
                    </td>
                    <td className="px-4 py-2.5 font-mono text-slate-600">{b.policy_id}</td>
                    <td className="px-4 py-2.5 font-mono text-slate-600">
                      {b.batch_metadata.avg_ms_per_query != null
                        ? `${b.batch_metadata.avg_ms_per_query} ms/row`
                        : "—"}
                    </td>
                    <td className="px-4 py-2.5 capitalize">{b.status}</td>
                    <td className="px-4 py-2.5 font-mono text-[11px] text-slate-500">
                      {b.created_at.slice(0, 19).replace("T", " ")}Z
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {detailLoading && <LoadingState label="Loading batch results..." />}

      {!detailLoading && detail && (
        <div className="space-y-4 rounded-xl border border-slate-200 bg-white p-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Batch Results: <span className="font-mono">{detail.batch.source_filename}</span>
              </h3>
              <p className="font-mono text-[11px] text-slate-500">{detail.batch.batch_id}</p>
            </div>
            <div className="flex flex-wrap gap-2">
              <a
                href={apiClient.batchExportUrl(detail.batch.batch_id, "csv", {
                  action: actionFilter || undefined,
                  team: teamFilter || undefined,
                  risk_tier: riskFilter || undefined,
                })}
                className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                Export CSV (Safe)
              </a>
              <a
                href={apiClient.batchExportUrl(detail.batch.batch_id, "json", {
                  action: actionFilter || undefined,
                  team: teamFilter || undefined,
                  risk_tier: riskFilter || undefined,
                })}
                className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                Export JSON
              </a>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            {(
              [
                ["Routing Distribution", detail.batch.batch_metadata.by_routing_action],
                ["Risk Distribution", detail.batch.batch_metadata.by_risk_tier],
                ["Team Distribution", detail.batch.batch_metadata.by_support_team],
              ] as const
            ).map(([label, counts]) => (
              <div key={label} className="rounded-lg bg-slate-50 p-3">
                <p className="text-[11px] font-semibold text-slate-700">{label}</p>
                <div className="mt-2 space-y-1 font-mono text-[11px] text-slate-600">
                  {Object.entries(counts ?? {}).map(([k, v]) => (
                    <div key={k} className="flex justify-between">
                      <span>{k}</span>
                      <span>{v}</span>
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </div>

          {detail.batch.batch_metadata.row_errors &&
            detail.batch.batch_metadata.row_errors.length > 0 && (
              <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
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
              className="rounded-lg border border-slate-300 px-2.5 py-1 text-xs"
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
              className="rounded-lg border border-slate-300 px-2.5 py-1 text-xs"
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
              className="rounded-lg border border-slate-300 px-2.5 py-1 text-xs"
            />
          </div>

          <div className="overflow-x-auto rounded-lg border border-slate-200">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-500">
                <tr>
                  <th className="px-3 py-2 font-medium">Intent</th>
                  <th className="px-3 py-2 font-medium">Team</th>
                  <th className="px-3 py-2 font-medium">Risk</th>
                  <th className="px-3 py-2 font-medium">Action</th>
                  <th className="px-3 py-2 font-medium">Conf.</th>
                  <th className="px-3 py-2 font-medium">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {detail.items.map((t) => (
                  <tr key={t.ticket_id}>
                    <td className="px-3 py-2 font-mono">{t.predicted_intent}</td>
                    <td className="px-3 py-2 font-mono text-slate-600">{t.support_team}</td>
                    <td className="px-3 py-2">
                      <RiskBadge risk={t.risk_tier} />
                    </td>
                    <td className="px-3 py-2">
                      <ActionBadge action={t.routing_action} />
                    </td>
                    <td className="px-3 py-2 font-mono tabular-nums">
                      {(t.calibrated_confidence * 100).toFixed(1)}%
                    </td>
                    <td className="px-3 py-2">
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
