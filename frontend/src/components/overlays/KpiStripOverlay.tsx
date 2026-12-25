import { memo } from "react";
import { createPortal } from "react-dom";
import { BTN_SECONDARY, GLASS_INSET, Z_INDEX } from "../common/uiTokens";

export interface KpiCardItem {
  label: string;
  value: string;
  tone: string;
  sub?: string;
}

export const KpiStripOverlay = memo(function KpiStripOverlay({
  open,
  items,
  policyId,
  totalTickets,
  onClose,
}: {
  open: boolean;
  items: KpiCardItem[];
  policyId: string;
  totalTickets: number;
  onClose: () => void;
}) {
  if (!open || typeof document === "undefined") return null;

  return createPortal(
    <div className={`fixed inset-0 ${Z_INDEX.drawer} flex items-start justify-center p-4 pt-16 sm:p-6 sm:pt-20`}>
      <div
        aria-hidden="true"
        onClick={onClose}
        className="drawer-fade-in fixed inset-0 bg-black/48"
      />

      <div
        role="dialog"
        aria-modal="true"
        aria-label="Operational KPI Strip"
        className="drawer-slide-in relative z-10 flex max-h-[calc(100dvh-5.5rem)] w-full max-w-[min(56rem,calc(100vw-2rem))] min-h-0 flex-col overflow-hidden rounded-2xl border border-[#304A50]/80 bg-gradient-to-b from-[#13262B]/96 via-[#0C191D]/97 to-[#070F11]/98 shadow-[0_28px_80px_rgba(0,0,0,0.72)] backdrop-blur-md"
      >
        <div className="flex shrink-0 items-center justify-between gap-3 border-b border-[#24383D] px-5 py-3.5">
          <div>
            <p className="font-mono text-[10px] uppercase tracking-wider text-[#EFE3B8]/85">
              Live Operational KPI Strip · {policyId}
            </p>
            <h2 className="mt-0.5 text-sm font-semibold text-slate-50">
              Runtime Coverage, Latency &amp; Human Verification
            </h2>
          </div>
          <div className="flex items-center gap-2">
            <span className="rounded-lg border border-[#24383D] bg-[#081114] px-2 py-0.5 font-mono text-[10px] tabular-nums text-slate-400">
              n = {totalTickets}
            </span>
            <button
              type="button"
              onClick={onClose}
              aria-label="Close KPI overlay"
              className={`${BTN_SECONDARY} flex h-7 w-7 items-center justify-center rounded-lg text-sm leading-none`}
            >
              ×
            </button>
          </div>
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto p-5">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {items.map((k) => (
              <div key={k.label} className={`${GLASS_INSET} px-4 py-3.5`}>
                <p className="text-[10px] uppercase tracking-wider text-slate-400">{k.label}</p>
                <p className={`mt-1.5 font-mono text-xl font-semibold tabular-nums ${k.tone}`}>
                  {k.value}
                </p>
                {k.sub && <p className="mt-1 font-mono text-[9.5px] text-slate-500">{k.sub}</p>}
              </div>
            ))}
          </div>
        </div>

        <div className="flex shrink-0 items-center justify-between border-t border-[#1E3136] bg-[#060C0E]/92 px-5 py-2.5 font-mono text-[9.5px] text-slate-500">
          <span>Source: live PostgreSQL · /api/v1/overview</span>
          <span>Press Esc to close</span>
        </div>
      </div>
    </div>,
    document.body
  );
});
