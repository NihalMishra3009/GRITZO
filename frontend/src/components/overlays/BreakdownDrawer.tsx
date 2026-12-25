import { memo } from "react";
import { createPortal } from "react-dom";
import { BTN_SECONDARY, Z_INDEX } from "../common/uiTokens";

const BAR_COLORS: Record<string, string> = {
  auto_handle: "bg-gradient-to-r from-[#2F6F63] to-[#6EE7B7]",
  clarify_with_top_k: "bg-gradient-to-r from-[#6B5A2E] to-[#EFE3B8]",
  human_escalate: "bg-gradient-to-r from-[#7C3A45] to-[#FDA4AF]",
  suspected_oos_review: "bg-gradient-to-r from-[#4C3F7A] to-[#C4B5FD]",
  low: "bg-gradient-to-r from-[#2C464D] to-[#7AA2A9]",
  medium: "bg-gradient-to-r from-[#6B5A2E] to-[#EFE3B8]",
  high: "bg-gradient-to-r from-[#7C3A45] to-[#FDA4AF]",
};

export const BreakdownDrawer = memo(function BreakdownDrawer({
  open,
  title,
  subtitle,
  counts,
  total,
  onClose,
}: {
  open: boolean;
  title: string;
  subtitle: string;
  counts: Record<string, number>;
  total: number;
  onClose: () => void;
}) {
  if (!open || typeof document === "undefined") return null;

  const entries = Object.entries(counts).sort((a, b) => b[1] - a[1]);

  return createPortal(
    <div className={`fixed inset-0 ${Z_INDEX.drawer} flex items-start justify-end p-4 pt-16 sm:p-6 sm:pt-16`}>
      <div
        aria-hidden="true"
        onClick={onClose}
        className="drawer-fade-in fixed inset-0 bg-black/48"
      />

      <div
        role="dialog"
        aria-modal="true"
        aria-label={title}
        className="drawer-slide-in relative z-10 flex max-h-[calc(100dvh-5.5rem)] w-full max-w-[min(28rem,calc(100vw-2rem))] min-h-0 flex-col overflow-hidden rounded-2xl border border-[#304A50]/80 bg-gradient-to-b from-[#13262B]/96 via-[#0C191D]/97 to-[#070F11]/98 shadow-[0_28px_80px_rgba(0,0,0,0.72)] backdrop-blur-md"
      >
        <div className="flex shrink-0 items-center justify-between gap-3 border-b border-[#24383D] px-5 py-3.5">
          <div>
            <p className="font-mono text-[10px] uppercase tracking-wider text-[#EFE3B8]/85">
              {subtitle}
            </p>
            <h2 className="mt-0.5 text-sm font-semibold text-slate-50">{title}</h2>
          </div>
          <div className="flex items-center gap-2">
            <span className="rounded-lg border border-[#24383D] bg-[#081114] px-2 py-0.5 font-mono text-[10px] tabular-nums text-slate-400">
              n = {total}
            </span>
            <button
              type="button"
              onClick={onClose}
              aria-label="Close breakdown drawer"
              className={`${BTN_SECONDARY} flex h-7 w-7 items-center justify-center rounded-lg text-sm leading-none`}
            >
              ×
            </button>
          </div>
        </div>

        <div className="min-h-0 flex-1 space-y-3 overflow-y-auto p-5">
          {entries.length === 0 || total === 0 ? (
            <p className="py-4 text-center text-xs text-slate-500">
              No live PostgreSQL tickets recorded yet.
            </p>
          ) : (
            entries.map(([key, count]) => {
              const pct = total > 0 ? (count / total) * 100 : 0;
              return (
                <div
                  key={key}
                  className="rounded-xl border border-[#1E3136] bg-[#081114]/88 px-3.5 py-2.5"
                >
                  <div className="flex items-center justify-between text-xs">
                    <span className="truncate font-mono text-[11px] text-slate-100">{key}</span>
                    <span className="ml-2 shrink-0 font-mono text-[11px] tabular-nums text-slate-300">
                      {count} <span className="text-slate-500">({pct.toFixed(1)}%)</span>
                    </span>
                  </div>
                  <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-[#040708] ring-1 ring-inset ring-[#1E3136]">
                    <div
                      className={`h-full rounded-full transition-[width] duration-300 ${
                        BAR_COLORS[key] ?? "bg-gradient-to-r from-[#23454C] to-[#8FB8BE]"
                      }`}
                      style={{ width: `${Math.max(pct, count > 0 ? 2 : 0)}%` }}
                    />
                  </div>
                </div>
              );
            })
          )}
        </div>

        <div className="flex shrink-0 items-center justify-between border-t border-[#1E3136] bg-[#060C0E]/92 px-5 py-2.5 font-mono text-[9.5px] text-slate-500">
          <span>Source: live PostgreSQL · tickets</span>
          <span>Press Esc to close</span>
        </div>
      </div>
    </div>,
    document.body
  );
});
