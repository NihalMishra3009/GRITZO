import type { EvidenceSource, RiskTier, RoutingAction, TicketStatus } from "../api/types";

const ACTION_STYLES: Record<RoutingAction, { label: string; cls: string }> = {
  auto_handle: {
    label: "Auto-Handle",
    cls: "bg-emerald-50 text-emerald-800 ring-emerald-200",
  },
  clarify_with_top_k: {
    label: "Clarify (Top-3)",
    cls: "bg-amber-50 text-amber-800 ring-amber-200",
  },
  human_escalate: {
    label: "Human Escalate",
    cls: "bg-blue-50 text-blue-800 ring-blue-200",
  },
  suspected_oos_review: {
    label: "Suspected OOS Review",
    cls: "bg-rose-50 text-rose-800 ring-rose-200",
  },
};

const RISK_STYLES: Record<RiskTier, string> = {
  low: "bg-slate-100 text-slate-700 ring-slate-200",
  medium: "bg-amber-50 text-amber-700 ring-amber-200",
  high: "bg-rose-50 text-rose-700 ring-rose-200",
};

const EVIDENCE_LABELS: Record<EvidenceSource, { label: string; cls: string }> = {
  live_operational: {
    label: "Live PostgreSQL",
    cls: "bg-emerald-50 text-emerald-700 ring-emerald-200",
  },
  experimental_validation: {
    label: "Experimental (val.jsonl)",
    cls: "bg-indigo-50 text-indigo-700 ring-indigo-200",
  },
  synthetic_diagnostic: {
    label: "Synthetic Probes",
    cls: "bg-amber-50 text-amber-700 ring-amber-200",
  },
  runtime_benchmark: {
    label: "Runtime Benchmark",
    cls: "bg-slate-100 text-slate-700 ring-slate-200",
  },
};

export function ActionBadge({ action }: { action: RoutingAction }) {
  const meta = ACTION_STYLES[action];
  return (
    <span className={`inline-flex items-center rounded-md px-2 py-0.5 text-xs font-medium ring-1 ring-inset ${meta.cls}`}>
      {meta.label}
    </span>
  );
}

export function RiskBadge({ risk }: { risk: RiskTier }) {
  return (
    <span className={`inline-flex items-center rounded-md px-2 py-0.5 text-xs font-medium capitalize ring-1 ring-inset ${RISK_STYLES[risk]}`}>
      {risk} risk
    </span>
  );
}

export function StatusBadge({ status }: { status: TicketStatus }) {
  return (
    <span className="inline-flex items-center rounded-md bg-slate-100 px-2 py-0.5 font-mono text-[11px] text-slate-700 ring-1 ring-inset ring-slate-200">
      {status}
    </span>
  );
}

export function EvidenceBadge({ source }: { source: EvidenceSource }) {
  const meta = EVIDENCE_LABELS[source];
  return (
    <span className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-[11px] font-medium ring-1 ring-inset ${meta.cls}`}>
      {meta.label}
    </span>
  );
}
