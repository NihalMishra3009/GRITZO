import { type ReactNode, useEffect, useRef, useState } from "react";

export type NavKey =
  | "overview"
  | "triage"
  | "queue"
  | "batches"
  | "intelligence"
  | "routing"
  | "settings";

function NavIcon({ kind, className }: { kind: NavKey; className?: string }) {
  const cls = className ?? "h-4 w-4 shrink-0";
  switch (kind) {
    case "overview":
      return (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" className={cls}>
          <rect x="3" y="3" width="7" height="7" rx="1.5" />
          <rect x="14" y="3" width="7" height="7" rx="1.5" />
          <rect x="3" y="14" width="7" height="7" rx="1.5" />
          <rect x="14" y="14" width="7" height="7" rx="1.5" />
        </svg>
      );
    case "triage":
      return (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" className={cls}>
          <path d="M13 2 4 14h7l-1 8 9-12h-7l1-8Z" />
        </svg>
      );
    case "queue":
      return (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" className={cls}>
          <path d="M22 12h-6l-2 3h-4l-2-3H2" />
          <path d="M5.45 5.11 2 12v6a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-6l-3.45-6.89A2 2 0 0 0 16.76 4H7.24a2 2 0 0 0-1.79 1.11Z" />
        </svg>
      );
    case "batches":
      return (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" className={cls}>
          <path d="m12 2 9 4.9-9 4.9-9-4.9L12 2Z" />
          <path d="m3 12 9 4.9 9-4.9" />
          <path d="m3 17.1 9 4.9 9-4.9" />
        </svg>
      );
    case "intelligence":
      return (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" className={cls}>
          <rect x="6" y="6" width="12" height="12" rx="2" />
          <path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 15h3M1 9h3M1 15h3" />
          <path d="m9.5 14 2-2 1.5 1.5 2-3" />
        </svg>
      );
    case "routing":
      return (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" className={cls}>
          <line x1="4" y1="6" x2="20" y2="6" />
          <circle cx="9" cy="6" r="2" />
          <line x1="4" y1="12" x2="20" y2="12" />
          <circle cx="15" cy="12" r="2" />
          <line x1="4" y1="18" x2="20" y2="18" />
          <circle cx="10" cy="18" r="2" />
        </svg>
      );
    case "settings":
      return (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" className={cls}>
          <circle cx="12" cy="12" r="3" />
          <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.604.852.997 1.51 1H21a2 2 0 0 1 0 4h-.09c-.658.003-1.25.396-1.51 1Z" />
        </svg>
      );
  }
}

const NAV_ITEMS: { key: NavKey; label: string }[] = [
  { key: "overview", label: "Operational Overview" },
  { key: "triage", label: "Live Triage" },
  { key: "queue", label: "Review Queue" },
  { key: "batches", label: "Batch Processing" },
  { key: "intelligence", label: "Model Intelligence" },
  { key: "routing", label: "Routing Configuration" },
];

export function AppShell({
  active,
  onSelect,
  onOpenCustomerPortal,
  liveQueuePendingCount = 0,
  children,
}: {
  active: NavKey;
  onSelect: (key: NavKey) => void;
  onOpenCustomerPortal?: () => void;
  liveQueuePendingCount?: number;
  children: ReactNode;
}) {
  const [expanded, setExpanded] = useState(false);
  const closeTimerRef = useRef<number | null>(null);

  const handleEnter = () => {
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
    setExpanded(true);
  };

  const handleLeave = () => {
    closeTimerRef.current = window.setTimeout(() => {
      setExpanded(false);
      closeTimerRef.current = null;
    }, 80);
  };

  useEffect(() => {
    return () => {
      if (closeTimerRef.current !== null) window.clearTimeout(closeTimerRef.current);
    };
  }, []);

  return (
    <div className="relative flex h-dvh min-h-dvh w-full overflow-hidden text-slate-100">
      {/* Smooth hover-synced frosted glass rail — strict z-20 chrome layer */}
      <aside
        onMouseEnter={handleEnter}
        onMouseLeave={handleLeave}
        className={`fixed bottom-0 left-0 top-0 z-20 isolate flex flex-col overflow-hidden rounded-tr-3xl rounded-br-3xl border-y border-r border-[#2C454B]/70 bg-gradient-to-b from-[#0E1E22]/90 via-[#081316]/92 to-[#050B0D]/95 backdrop-blur-md transition-[width,box-shadow] duration-200 ease-[cubic-bezier(0.22,1,0.36,1)] ${
          expanded
            ? "w-[216px] shadow-[18px_0_48px_rgba(0,0,0,0.68)]"
            : "w-[65px] shadow-[6px_0_24px_rgba(0,0,0,0.35)]"
        }`}
      >
        <div className="flex items-center border-b border-[#24383D]/75 px-[14px] py-3.5">
          <button
            type="button"
            onClick={() => onSelect("overview")}
            className="flex min-w-0 items-center gap-3 rounded-xl text-left"
          >
            <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-[#EFE3B8]/40 bg-gradient-to-br from-[#193036]/90 to-[#0B171A]/90 font-mono text-xs font-bold text-[#EFE3B8] shadow-[0_0_16px_rgba(239,227,184,0.12)]">
              GZ
            </span>
            <div
              className={`min-w-0 overflow-hidden whitespace-nowrap transition-[opacity,transform] duration-200 ease-[cubic-bezier(0.22,1,0.36,1)] ${
                expanded ? "translate-x-0 opacity-100" : "-translate-x-1.5 opacity-0"
              }`}
            >
              <p className="truncate text-xs font-semibold tracking-wide text-slate-50">
                GRITZO
              </p>
              <p className="truncate font-mono text-[10px] text-[#EFE3B8]/80">
                PS-02 CONSOLE
              </p>
            </div>
          </button>
        </div>

        <nav
          className="flex-1 space-y-1.5 overflow-x-hidden overflow-y-auto px-[10px] py-4"
          aria-label="Primary navigation"
        >
          {NAV_ITEMS.map((item) => {
            const isActive = item.key === active;
            return (
              <button
                key={item.key}
                type="button"
                onClick={() => onSelect(item.key)}
                title={!expanded ? item.label : undefined}
                className={`group flex w-full items-center gap-3 overflow-hidden whitespace-nowrap rounded-xl p-[7px] text-left text-xs font-medium transition-colors duration-200 ${
                  isActive
                    ? "border border-[#EFE3B8]/45 bg-gradient-to-r from-[#172C31]/90 via-[#1B2F32]/85 to-[#28251A]/70 text-[#FEF9E7] shadow-[0_6px_20px_rgba(0,0,0,0.35),0_0_18px_rgba(239,227,184,0.14)]"
                    : "border border-[#1E3136]/60 bg-[#0B1619]/45 text-slate-300 hover:border-[#304A50]/85 hover:bg-[#122227]/75 hover:text-slate-50"
                }`}
              >
                <span
                  className={`flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border transition-colors duration-200 ${
                    isActive
                      ? "border-[#EFE3B8]/40 bg-[#EFE3B8]/12 text-[#EFE3B8]"
                      : "border-[#24383D]/80 bg-[#081114]/70 text-slate-400 group-hover:border-[#365258] group-hover:text-slate-200"
                  }`}
                >
                  <NavIcon kind={item.key} className="h-3.5 w-3.5" />
                </span>
                <span
                  className={`min-w-0 flex-1 truncate transition-[opacity,transform] duration-200 ease-[cubic-bezier(0.22,1,0.36,1)] ${
                    expanded ? "translate-x-0 opacity-100" : "-translate-x-1.5 opacity-0"
                  }`}
                >
                  {item.label}
                </span>
                {item.key === "triage" && liveQueuePendingCount > 0 && (
                  <span
                    data-testid="nav-live-queue-badge"
                    className="ml-auto shrink-0 rounded-full border border-[#EFE3B8]/45 bg-[#EFE3B8]/15 px-1.5 py-0.5 font-mono text-[10px] font-semibold tabular-nums text-[#FEF9E7]"
                  >
                    {liveQueuePendingCount}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        <div className="space-y-1.5 border-t border-[#24383D]/75 px-[10px] py-3">
          {onOpenCustomerPortal && (
            <button
              type="button"
              onClick={onOpenCustomerPortal}
              title={!expanded ? "Customer Portal (/customer)" : undefined}
              className="group flex w-full items-center gap-3 overflow-hidden whitespace-nowrap rounded-xl border border-[#1E3136]/60 bg-[#0B1619]/45 p-[7px] text-left text-xs font-medium text-slate-300 transition-colors duration-200 hover:border-[#EFE3B8]/45 hover:bg-[#122227]/75 hover:text-[#FEF9E7]"
            >
              <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-[#24383D]/80 bg-[#081114]/70 text-slate-400 transition-colors duration-200 group-hover:border-[#EFE3B8]/40 group-hover:text-[#EFE3B8]">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" className="h-3.5 w-3.5">
                  <path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2" />
                  <circle cx="9" cy="7" r="4" />
                  <path d="M22 21v-2a4 4 0 0 0-3-3.87" />
                  <path d="M16 3.13a4 4 0 0 1 0 7.75" />
                </svg>
              </span>
              <span
                className={`min-w-0 truncate transition-[opacity,transform] duration-200 ease-[cubic-bezier(0.22,1,0.36,1)] ${
                  expanded ? "translate-x-0 opacity-100" : "-translate-x-1.5 opacity-0"
                }`}
              >
                Customer Portal
              </span>
            </button>
          )}
          <button
            type="button"
            onClick={() => onSelect("settings")}
            title={!expanded ? "Settings" : undefined}
            className={`group flex w-full items-center gap-3 overflow-hidden whitespace-nowrap rounded-xl p-[7px] text-left text-xs font-medium transition-colors duration-200 ${
              active === "settings"
                ? "border border-[#EFE3B8]/45 bg-gradient-to-r from-[#172C31]/90 via-[#1B2F32]/85 to-[#28251A]/70 text-[#FEF9E7] shadow-[0_6px_20px_rgba(0,0,0,0.35),0_0_18px_rgba(239,227,184,0.14)]"
                : "border border-[#1E3136]/60 bg-[#0B1619]/45 text-slate-300 hover:border-[#304A50]/85 hover:bg-[#122227]/75 hover:text-slate-50"
            }`}
          >
            <span
              className={`flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border transition-all duration-200 ${
                active === "settings"
                  ? "border-[#EFE3B8]/40 bg-[#EFE3B8]/12 text-[#EFE3B8]"
                  : "border-[#24383D]/80 bg-[#081114]/70 text-slate-400 group-hover:rotate-45 group-hover:border-[#365258] group-hover:text-slate-200"
              }`}
            >
              <NavIcon kind="settings" className="h-3.5 w-3.5" />
            </span>
            <span
              className={`min-w-0 truncate transition-[opacity,transform] duration-200 ease-[cubic-bezier(0.22,1,0.36,1)] ${
                expanded ? "translate-x-0 opacity-100" : "-translate-x-1.5 opacity-0"
              }`}
            >
              Settings
            </span>
          </button>
        </div>
      </aside>

      {/* Main Content Area smoothly synced with compact sidebar width */}
      <div
        className={`flex min-w-0 flex-1 flex-col overflow-y-auto overscroll-contain transition-[padding-left] duration-200 ease-[cubic-bezier(0.22,1,0.36,1)] ${
          expanded ? "pl-[216px]" : "pl-[65px]"
        }`}
      >
        <main className="relative z-10 flex min-h-0 w-full flex-1 flex-col px-3.5 py-2.5">
          <div className="flex min-h-0 w-full flex-1 flex-col">{children}</div>
        </main>
      </div>
    </div>
  );
}
