import { memo, useEffect, useState } from "react";
import { useOverlayManager } from "./OverlayContext";
import { BTN_SECONDARY, Z_INDEX } from "../common/uiTokens";

const QUICK_PROMPTS = [
  { label: "Activate card", text: "My new debit card arrived today, how do I activate it?" },
  { label: "Fraud alert", text: "I noticed a card payment I do not recognize on my statement." },
  { label: "Apple Pay", text: "Can I add my card to Apple Pay on my iPhone?" },
  { label: "OOS trap", text: "i want an apple" },
];

export const DatasetExplainer = memo(function DatasetExplainer({
  intentName,
  modelId,
  calibrationRef,
  temperature,
  onQuickPrompt,
  defaultOpen = false,
}: {
  intentName?: string | null;
  modelId?: string | null;
  calibrationRef?: string | null;
  temperature?: number | null;
  onQuickPrompt?: (text: string) => void;
  defaultOpen?: boolean;
}) {
  const { navEpoch } = useOverlayManager();
  const [open, setOpen] = useState(defaultOpen);
  const resolvedModel = modelId || "EXP-005";
  const resolvedCal =
    calibrationRef || (resolvedModel === "OE-CF-001" ? "CAL-OE-CF-001" : "CAL-001");
  const resolvedTemp =
    typeof temperature === "number" && Number.isFinite(temperature)
      ? temperature.toFixed(4)
      : resolvedModel === "OE-CF-001"
        ? "1.3640"
        : "1.2542";

  useEffect(() => {
    setOpen(defaultOpen);
  }, [navEpoch, defaultOpen]);

  return (
    <div className={`relative ${open ? Z_INDEX.popover : ""} overflow-hidden rounded-xl border border-[#24383D] bg-[#081114]/90`}>
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className="flex w-full items-center justify-between gap-2 px-3 py-2 text-left transition-colors duration-150 hover:bg-[#0F1E22]/75"
      >
        <span className="flex items-center gap-2">
          <span className="h-1.5 w-1.5 rounded-full bg-[#EFE3B8]" />
          <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-slate-200">
            Dataset &amp; Split Context
          </span>
        </span>
        <span className="flex items-center gap-1.5 font-mono text-[9.5px] text-slate-400">
          <span>PolyAI/banking77</span>
          <span
            className={`inline-block transition-transform duration-200 ${
              open ? "rotate-180 text-[#EFE3B8]" : ""
            }`}
          >
            ▾
          </span>
        </span>
      </button>

      {open && (
        <div className="page-fade-in space-y-2.5 border-t border-[#1E3136] px-3 py-2.5 text-[10.5px] leading-relaxed text-slate-300">
          <div className="grid grid-cols-2 gap-1.5 font-mono text-[9.5px]">
            <div className="rounded-lg border border-[#1E3136] bg-[#060C0E] px-2 py-1.5">
              <p className="text-slate-500">TAXONOMY</p>
              <p className="mt-0.5 text-slate-100">77 intents · 7 teams</p>
            </div>
            <div className="rounded-lg border border-[#1E3136] bg-[#060C0E] px-2 py-1.5">
              <p className="text-slate-500">CALIBRATION</p>
              <p className="mt-0.5 text-[#6EE7B7]">
                {resolvedCal} (T={resolvedTemp})
              </p>
            </div>
          </div>

          <div className="space-y-1">
            <p className="font-mono text-[9.5px] uppercase tracking-wider text-slate-400">
              Split Governance
            </p>
            <p className="text-[10.5px] text-slate-300">
              Model <span className="font-mono text-slate-100">{resolvedModel}</span> uses{" "}
              <span className="font-mono text-[#6EE7B7]">train.jsonl</span> &amp;{" "}
              <span className="font-mono text-[#EFE3B8]">val.jsonl</span>. Official{" "}
              <span className="font-mono text-rose-300">test.jsonl (3,080 rows)</span> remains
              sealed and untouched.
            </p>
          </div>

          <div className="space-y-1">
            <p className="font-mono text-[9.5px] uppercase tracking-wider text-slate-400">
              Routing Triggers{intentName ? ` · ${intentName}` : ""}
            </p>
            <p className="text-[10.5px] text-slate-400">
              Gates evaluate calibrated confidence, Top-1/Top-2 margin, energy vs{" "}
              <span className="font-mono text-violet-300">q98 (-4.30)</span>, and{" "}
              <span className="font-mono text-[#EFE3B8]">max(preset, override)</span> for high-risk
              intents. Raw ticket text is never stored when{" "}
              <span className="font-mono text-emerald-300">STORE_RAW_TEXT=false</span>.
            </p>
          </div>

          {onQuickPrompt && (
            <div className="space-y-1.5 border-t border-[#1E3136] pt-2">
              <p className="font-mono text-[9.5px] uppercase tracking-wider text-slate-400">
                Quick-Send Prompts
              </p>
              <div className="flex flex-wrap gap-1">
                {QUICK_PROMPTS.map((q) => (
                  <button
                    key={q.label}
                    type="button"
                    onClick={() => onQuickPrompt(q.text)}
                    className={`${BTN_SECONDARY} px-2 py-0.5 text-[9.5px]`}
                  >
                    {q.label}
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
});
