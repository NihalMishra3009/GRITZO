import type { EvidenceSource, RiskTier, RoutingAction, TicketStatus } from "../../api/types";

const ACTION_STYLES: Record<RoutingAction, { label: string; cls: string }> = {
  auto_handle: {
    label: "Auto-Handle",
    cls: "bg-emerald-500/12 text-emerald-300 ring-emerald-500/30",
  },
  clarify_with_top_k: {
    label: "Clarify (Top-3)",
    cls: "bg-amber-500/12 text-amber-300 ring-amber-500/30",
  },
  human_escalate: {
    label: "Human Escalate",
    cls: "bg-rose-500/12 text-rose-300 ring-rose-500/30",
  },
  suspected_oos_review: {
    label: "Suspected OOS Review",
    cls: "bg-violet-500/12 text-violet-300 ring-violet-500/30",
  },
};

const RISK_STYLES: Record<RiskTier, string> = {
  low: "bg-slate-800/80 text-slate-300 ring-slate-700/80",
  medium: "bg-amber-500/10 text-amber-300 ring-amber-500/25",
  high: "bg-rose-500/12 text-rose-300 ring-rose-500/30",
};

const STATUS_STYLES: Record<TicketStatus, string> = {
  auto_handled: "bg-emerald-500/10 text-emerald-300 ring-emerald-500/25",
  pending_clarification: "bg-amber-500/10 text-amber-300 ring-amber-500/25",
  pending_human_review: "bg-rose-500/10 text-rose-300 ring-rose-500/25",
  pending_oos_review: "bg-violet-500/10 text-violet-300 ring-violet-500/25",
  confirmed: "bg-emerald-500/10 text-emerald-200 ring-emerald-500/25",
  corrected: "bg-sky-500/10 text-sky-300 ring-sky-500/25",
  reassigned: "bg-indigo-500/10 text-indigo-300 ring-indigo-500/25",
  resolved: "bg-slate-800 text-slate-300 ring-slate-700",
};

const EVIDENCE_LABELS: Record<EvidenceSource, { label: string; cls: string }> = {
  live_operational: {
    label: "Live PostgreSQL",
    cls: "bg-emerald-500/10 text-emerald-300 ring-emerald-500/25",
  },
  experimental_validation: {
    label: "Experimental (val.jsonl)",
    cls: "bg-indigo-500/12 text-indigo-300 ring-indigo-500/30",
  },
  synthetic_diagnostic: {
    label: "Synthetic Probes",
    cls: "bg-amber-500/10 text-amber-300 ring-amber-500/25",
  },
  runtime_benchmark: {
    label: "Runtime Benchmark",
    cls: "bg-slate-800 text-slate-300 ring-slate-700",
  },
};

export function ActionBadge({ action }: { action: RoutingAction }) {
  const meta = ACTION_STYLES[action] ?? ACTION_STYLES.human_escalate;
  return (
    <span
      className={`inline-flex items-center rounded-md px-2 py-0.5 text-[11px] font-medium ring-1 ring-inset ${meta.cls}`}
    >
      {meta.label}
    </span>
  );
}

export function RiskBadge({ risk }: { risk: RiskTier }) {
  return (
    <span
      className={`inline-flex items-center rounded-md px-2 py-0.5 text-[11px] font-medium capitalize ring-1 ring-inset ${
        RISK_STYLES[risk] ?? RISK_STYLES.low
      }`}
    >
      {risk} risk
    </span>
  );
}

export function StatusBadge({ status }: { status: TicketStatus }) {
  return (
    <span
      className={`inline-flex items-center rounded-md px-2 py-0.5 font-mono text-[11px] ring-1 ring-inset ${
        STATUS_STYLES[status] ?? "bg-slate-800 text-slate-300 ring-slate-700"
      }`}
    >
      {status}
    </span>
  );
}

export function EvidenceBadge({ source }: { source: EvidenceSource }) {
  const meta = EVIDENCE_LABELS[source];
  return (
    <span
      className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-[11px] font-medium ring-1 ring-inset ${meta.cls}`}
    >
      {meta.label}
    </span>
  );
}

export function isDevanagariTranslated(
  result: { bridge_active?: boolean; translated_from_script?: string | null } | null | undefined
): boolean {
  return Boolean(result?.bridge_active && result?.translated_from_script === "devanagari");
}

export function TranslatedBridgeBadge({
  result,
}: {
  result: { bridge_active?: boolean; translated_from_script?: string | null } | null | undefined;
}) {
  if (!isDevanagariTranslated(result)) {
    return null;
  }
  return (
    <span className="inline-flex items-center rounded-md bg-sky-500/12 px-2 py-0.5 font-mono text-[11px] font-medium text-sky-200 ring-1 ring-inset ring-sky-400/35">
      Translated (HI/MR -&gt; EN)
    </span>
  );
}
