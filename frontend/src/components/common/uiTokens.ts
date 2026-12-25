/**
 * Shared dark-glass semantic tokens and strict z-index scale for IntentFit (PS-02).
 * Obsidian-teal surfaces + champagne-gold highlights + restrained semantic accents.
 */
export const Z_INDEX = {
  bg: "z-0",
  content: "z-10",
  chrome: "z-20",
  popover: "z-30",
  drawer: "z-40",
  modal: "z-50",
} as const;

export const GLASS_CARD =
  "rounded-2xl border border-[#304A50]/65 bg-gradient-to-b from-[#162C31]/90 via-[#0E1E22]/94 to-[#091316]/96 shadow-[0_24px_60px_rgba(0,0,0,0.58)] backdrop-blur-md";

export const GLASS_INSET = "rounded-xl border border-[#24383D] bg-[#081114]/88";

export const BTN_SECONDARY =
  "rounded-xl border border-[#24383D] bg-gradient-to-b from-[#122227]/95 to-[#081114]/98 text-xs font-medium text-slate-200 transition-colors duration-150 hover:border-[#EFE3B8]/45 hover:text-[#EFE3B8] focus:outline-none focus-visible:ring-1 focus-visible:ring-[#EFE3B8]/55 disabled:opacity-45";

export const BTN_ACCENT =
  "rounded-xl border border-[#EFE3B8]/45 bg-gradient-to-r from-[#122227] via-[#1C2F33] to-[#2F2D21] text-xs font-semibold text-[#FEF9E7] shadow-[0_0_18px_rgba(239,227,184,0.14)] transition-colors duration-150 hover:border-[#EFE3B8]/75 hover:to-[#3A3727] focus:outline-none focus-visible:ring-1 focus-visible:ring-[#EFE3B8]/65 disabled:opacity-50";

export const TEXT_DISPLAY = "font-sans tracking-[-0.02em] text-[#E6F1F0]";

export const TEXT_EYEBROW =
  "font-mono text-[10px] font-medium uppercase tracking-[0.08em] text-[#EFE3B8]/85";

export const TEXT_METRIC = "font-mono tabular-nums tracking-[-0.01em] text-[#E6F1F0]";

export const TEXT_BODY = "font-sans text-[#E6F1F0]/90";

export const BTN_PILL_BASE =
  "inline-flex items-center gap-1.5 rounded-xl border px-2.5 py-1 font-mono text-[10px] font-medium tabular-nums transition-colors duration-150 focus:outline-none focus-visible:ring-1 focus-visible:ring-[#EFE3B8]/55";

export const BTN_PILL_IDLE =
  "border-[#24383D] bg-[#0A1518]/92 text-slate-300 hover:border-[#36545B] hover:text-[#EFE3B8]";

export const BTN_PILL_ACTIVE =
  "border-[#EFE3B8]/55 bg-gradient-to-r from-[#14272B]/96 to-[#28251A]/92 text-[#FEF9E7] shadow-[0_0_14px_rgba(239,227,184,0.14)]";

export const INPUT_BAR_DARK =
  "flex items-center gap-2 rounded-xl border border-[#2C474E]/85 bg-[#060E10]/94 px-3 py-1.5 shadow-[inset_0_1px_0_rgba(255,255,255,0.03)] transition-colors duration-150 focus-within:border-[#EFE3B8]/55 focus-within:shadow-[0_0_18px_rgba(239,227,184,0.12)]";
