import { memo, useEffect, useState } from "react";
import type { HealthResponse } from "../api/types";

const BOOT_STEPS = [
  { id: "pg", label: "PostgreSQL Sync", detail: "store_raw_text=false · SHA-256 only" },
  { id: "lanes", label: "5 Metric Lanes", detail: "Live · Pending · High-Risk · OOS · BANKING77" },
  { id: "topo", label: "Semicircular Topology", detail: "OE-CF-001 + CAL-OE-CF-001 · T = 1.364035" },
  { id: "routes", label: "13 /api/v1 Routes", detail: "POLICY-BALANCED-980 · Offline Ready" },
] as const;

export const BootSplash = memo(function BootSplash({
  health,
  onComplete,
}: {
  health: HealthResponse | null;
  onComplete: () => void;
}) {
  const [stage, setStage] = useState(1);
  const [fading, setFading] = useState(false);

  const reducedMotion =
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const dismiss = () => {
    setFading(true);
    window.setTimeout(onComplete, reducedMotion ? 80 : 300);
  };

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") dismiss();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (reducedMotion) {
      setStage(4);
      const t = window.setTimeout(() => {
        setFading(true);
        window.setTimeout(onComplete, 80);
      }, 280);
      return () => window.clearTimeout(t);
    }

    const t1 = window.setTimeout(() => setStage(2), 220);
    const t2 = window.setTimeout(() => setStage(3), 460);
    const t3 = window.setTimeout(() => setStage(4), 720);
    const maxWait = window.setTimeout(() => {
      setFading(true);
      window.setTimeout(onComplete, 300);
    }, health ? 1120 : 1750);

    return () => {
      window.clearTimeout(t1);
      window.clearTimeout(t2);
      window.clearTimeout(t3);
      window.clearTimeout(maxWait);
    };
  }, [health, onComplete, reducedMotion]);

  const modelTitle = health?.model_id
    ? `${health.model_id} + ${health.calibration_ref ?? "CAL-OE-CF-001"}`
    : "OE-CF-001 + CAL-OE-CF-001";
  const policyTitle = health?.active_policy_id ?? "POLICY-BALANCED-980";
  const pct = Math.round((stage / 4) * 100);

  return (
    <div
      role="status"
      aria-label="Initializing Gritzo Console"
      className={`fixed inset-0 z-50 flex flex-col items-center justify-center overflow-hidden bg-[#040708] px-4 transition-opacity duration-300 ${
        fading ? "pointer-events-none opacity-0" : "opacity-100"
      }`}
    >
      {/* Monochrome obsidian-teal blueprint grid + radial glow */}
      <div
        aria-hidden="true"
        className="orb-grid-backdrop pointer-events-none absolute inset-4 rounded-2xl border border-[#24383D]/45"
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 bg-[radial-gradient(circle_at_50%_44%,rgba(28,58,64,0.34)_0%,rgba(9,19,22,0.48)_38%,rgba(4,7,8,0.92)_76%)]"
      />

      {/* Fine ivory filaments & concentric orbital ripples */}
      <svg
        aria-hidden="true"
        viewBox="0 0 800 520"
        className="pointer-events-none absolute h-[520px] w-[800px] max-w-[96vw] opacity-80"
      >
        <circle
          cx="400"
          cy="210"
          r="84"
          fill="none"
          stroke="rgba(226, 232, 240, 0.14)"
          strokeWidth="0.9"
        />
        <circle
          cx="400"
          cy="210"
          r="116"
          fill="none"
          stroke="rgba(229, 220, 197, 0.1)"
          strokeWidth="0.75"
        />
        <circle
          cx="400"
          cy="210"
          r="152"
          fill="none"
          stroke="rgba(226, 232, 240, 0.06)"
          strokeWidth="0.7"
        />
        <path
          d="M 400 210 C 310 210, 250 325, 165 365"
          fill="none"
          stroke="rgba(229, 220, 197, 0.28)"
          strokeWidth="0.9"
        />
        <path
          d="M 400 210 C 340 250, 315 325, 315 365"
          fill="none"
          stroke="rgba(226, 232, 240, 0.24)"
          strokeWidth="0.9"
        />
        <path
          d="M 400 210 C 460 250, 485 325, 485 365"
          fill="none"
          stroke="rgba(226, 232, 240, 0.24)"
          strokeWidth="0.9"
        />
        <path
          d="M 400 210 C 490 210, 550 325, 635 365"
          fill="none"
          stroke="rgba(229, 220, 197, 0.28)"
          strokeWidth="0.9"
        />
      </svg>

      {/* Center Core Orb */}
      <div className="relative z-10 flex flex-col items-center">
        <div className="relative flex h-32 w-32 items-center justify-center rounded-full border border-slate-200/20 bg-[radial-gradient(circle_at_38%_34%,rgba(229,220,197,0.34),rgba(34,76,84,0.62)_46%,rgba(7,15,18,0.96)_84%)] shadow-[0_0_54px_rgba(143,184,190,0.22)]">
          <div className="h-20 w-20 rounded-full border border-[#E5DCC5]/25 bg-[radial-gradient(circle_at_45%_42%,rgba(248,250,252,0.24),rgba(16,38,44,0.8)_72%)]" />
          <span className="sr-only">Gritzo Core Orb</span>
        </div>

        <p className="mt-4 font-mono text-[10.5px] uppercase tracking-[0.22em] text-[#E5DCC5]/90">
          {policyTitle}
        </p>
        <h1 className="mt-1 font-sans text-base font-semibold tracking-tight text-slate-50">
          {modelTitle}
        </h1>

        {/* Compact Progress Rail */}
        <div className="mt-3 flex items-center gap-2.5">
          <div className="h-1 w-44 overflow-hidden rounded-full bg-[#0A1519] ring-1 ring-inset ring-[#24383D]">
            <div
              className="h-full rounded-full bg-gradient-to-r from-[#8FB8BE] to-[#E5DCC5] transition-[width] duration-300"
              style={{ width: `${pct}%` }}
            />
          </div>
          <span className="font-mono text-[10px] tabular-nums text-slate-400">{pct}%</span>
        </div>
      </div>

      {/* 4 Glass Status HUD Cards */}
      <div className="relative z-10 mt-8 grid w-full max-w-3xl grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
        {BOOT_STEPS.map((step, idx) => {
          const done = stage > idx;
          return (
            <div
              key={step.id}
              className={`rounded-xl border px-3.5 py-2.5 backdrop-blur-md transition-all duration-200 ${
                done
                  ? "border-slate-200/20 bg-[#0B171B]/86 shadow-[0_8px_24px_rgba(0,0,0,0.4)]"
                  : "border-[#1E3136]/60 bg-[#060C0E]/68 opacity-65"
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono text-[10px] font-medium text-slate-100">
                  {step.label}
                </span>
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    done ? "bg-[#E5DCC5] shadow-[0_0_8px_rgba(229,220,197,0.7)]" : "bg-slate-600"
                  }`}
                />
              </div>
              <p className="mt-1 truncate font-mono text-[9px] text-slate-400">{step.detail}</p>
            </div>
          );
        })}
      </div>

      {/* Skip / Enter Console */}
      <button
        type="button"
        onClick={dismiss}
        className="relative z-10 mt-6 rounded-xl border border-[#24383D] bg-[#091418]/88 px-3.5 py-1.5 font-mono text-[10.5px] text-slate-300 backdrop-blur-md transition hover:border-[#E5DCC5]/45 hover:text-[#FEF9E7]"
      >
        Enter Console · Esc
      </button>
    </div>
  );
});
