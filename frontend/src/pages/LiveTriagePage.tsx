import { type FormEvent, useState } from "react";
import { apiClient } from "../api/client";
import type { TriageResponse } from "../api/types";
import { ActionBadge, EvidenceBadge, RiskBadge, StatusBadge } from "../components/Badges";
import { ErrorBanner } from "../components/StateViews";

const SYNTHETIC_SAMPLES = [
  {
    label: "Clean in-scope",
    text: "My new debit card arrived today, how do I activate it?",
  },
  {
    label: "High-risk fraud",
    text: "I noticed a card payment I do not recognize on my statement.",
  },
  {
    label: "Typo / informal",
    text: "atm ate my crd pls help me get it bck",
  },
  {
    label: "Unrelated OOS",
    text: "Can you recommend a good Italian restaurant near the airport?",
  },
];

export function LiveTriagePage({ onTriaged }: { onTriaged?: () => void }) {
  const [text, setText] = useState("");
  const [persistTicket, setPersistTicket] = useState(true);
  const [result, setResult] = useState<TriageResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    const trimmed = text.trim();
    if (!trimmed) {
      setError("Please enter a customer message.");
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      const res = await apiClient.runTriage({ text: trimmed, persist_ticket: persistTicket });
      setResult(res);
      onTriaged?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Inference request failed.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <div className="flex items-center gap-2.5">
          <h1 className="text-xl font-semibold tracking-tight text-slate-900">Live Triage</h1>
          <EvidenceBadge source="live_operational" />
        </div>
        <p className="mt-1 text-sm text-slate-500">
          Run real offline EXP-005 + CAL-001 inference. Raw messages are never stored by default
          (SHA-256 digest and counts only).
        </p>
      </div>

      <form
        onSubmit={(e) => void handleSubmit(e)}
        className="space-y-4 rounded-xl border border-slate-200 bg-white p-5"
      >
        <div>
          <label htmlFor="triage-input" className="block text-xs font-medium text-slate-700">
            Customer support message
          </label>
          <textarea
            id="triage-input"
            rows={3}
            maxLength={2000}
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Enter a banking customer query to classify and route..."
            className="mt-1.5 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-slate-600 focus:outline-none focus:ring-1 focus:ring-slate-600"
          />
          <div className="mt-2 flex flex-wrap items-center gap-2">
            <span className="text-[11px] text-slate-400">Synthetic demo examples:</span>
            {SYNTHETIC_SAMPLES.map((s) => (
              <button
                key={s.label}
                type="button"
                onClick={() => setText(s.text)}
                className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-[11px] font-medium text-slate-600 hover:bg-slate-100"
              >
                {s.label}
              </button>
            ))}
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-3">
          <label className="flex items-center gap-2 text-xs text-slate-600">
            <input
              type="checkbox"
              checked={persistTicket}
              onChange={(e) => setPersistTicket(e.target.checked)}
              className="rounded border-slate-300"
            />
            Persist routing decision to PostgreSQL
          </label>
          <button
            type="submit"
            disabled={submitting}
            className="rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-60"
          >
            {submitting ? "Running inference..." : "Classify & Route"}
          </button>
        </div>
      </form>

      {error && <ErrorBanner message={error} />}

      {result && (
        <div className="space-y-4">
          <div className="rounded-xl border border-slate-200 bg-white p-5">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <p className="text-xs font-medium text-slate-500">Predicted Intent</p>
                <p className="mt-1 font-mono text-lg font-semibold text-slate-900">
                  {result.predicted_intent}
                </p>
                <p className="mt-1 text-xs text-slate-600">
                  Team: <span className="font-mono font-medium">{result.support_team}</span>
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <ActionBadge action={result.action} />
                <RiskBadge risk={result.risk_tier} />
                <StatusBadge status={result.status} />
              </div>
            </div>

            <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
              <div className="rounded-lg bg-slate-50 p-3">
                <p className="text-[11px] text-slate-500">Calibrated Confidence</p>
                <p className="mt-0.5 font-mono text-base font-semibold tabular-nums text-slate-900">
                  {(result.calibrated_confidence * 100).toFixed(2)}%
                </p>
              </div>
              <div className="rounded-lg bg-slate-50 p-3">
                <p className="text-[11px] text-slate-500">Top-1 / Top-2 Margin</p>
                <p className="mt-0.5 font-mono text-base font-semibold tabular-nums text-slate-900">
                  {(result.top1_top2_margin * 100).toFixed(2)}%
                </p>
              </div>
              <div className="rounded-lg bg-slate-50 p-3">
                <p className="text-[11px] text-slate-500">Norm. Entropy</p>
                <p className="mt-0.5 font-mono text-base font-semibold tabular-nums text-slate-900">
                  {result.uncertainty_signals.normalized_entropy.toFixed(4)}
                </p>
              </div>
              <div className="rounded-lg bg-slate-50 p-3">
                <p className="text-[11px] text-slate-500">Free Energy (T={result.temperature.toFixed(2)})</p>
                <p className="mt-0.5 font-mono text-base font-semibold tabular-nums text-slate-900">
                  {result.uncertainty_signals.energy.toFixed(3)}
                </p>
              </div>
            </div>

            <div className="mt-4 rounded-lg border border-slate-200 bg-slate-50 px-4 py-3 text-xs text-slate-700">
              <p>
                <span className="font-semibold text-slate-900">Decision explanation: </span>
                {result.explanation}
              </p>
              <p className="mt-1 text-[11px] text-slate-500">
                Reason code: <span className="font-mono">{result.reason_code}</span> · Policy:{" "}
                <span className="font-mono">{result.policy_id}</span> · Latency:{" "}
                <span className="font-mono">
                  {result.latency_ms !== null ? `${result.latency_ms} ms` : "—"}
                </span>{" "}
                · Ticket ID:{" "}
                <span className="font-mono">{result.ticket_id ?? "not persisted"}</span>
              </p>
            </div>
            <p className="mt-2.5 text-[11px] text-slate-500">
              Privacy: raw text stored ={" "}
              <span className="font-mono">{String(result.raw_text_stored)}</span> · SHA-256:{" "}
              <span className="font-mono">{result.text_sha256.slice(0, 16)}…</span>
            </p>
            <p className="mt-1 text-[11px] italic text-slate-400">{result.limitation_note}</p>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-5">
            <h3 className="text-sm font-semibold text-slate-800">Top-3 Candidate Intents</h3>
            <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-3">
              {result.top_k_candidates.map((cand, idx) => (
                <div
                  key={cand.intent}
                  className="rounded-lg border border-slate-200 bg-slate-50 p-3.5"
                >
                  <div className="flex items-center justify-between text-[11px] text-slate-500">
                    <span>Rank #{idx + 1}</span>
                    <span className="font-mono font-semibold text-slate-800">
                      {(cand.probability * 100).toFixed(2)}%
                    </span>
                  </div>
                  <p className="mt-1 font-mono text-xs font-medium text-slate-900">{cand.intent}</p>
                  <div className="mt-2 flex items-center justify-between gap-2">
                    <span className="truncate font-mono text-[10px] text-slate-500">
                      {cand.support_team}
                    </span>
                    <RiskBadge risk={cand.risk_tier} />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
