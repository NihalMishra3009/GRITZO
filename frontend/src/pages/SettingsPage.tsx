import { useCallback, useEffect, useState } from "react";
import type { HealthResponse } from "../api/types";
import { clearModelIntelligenceCache } from "../api/uiCache";
import {
  BTN_ACCENT,
  BTN_PILL_ACTIVE,
  BTN_PILL_BASE,
  BTN_PILL_IDLE,
  BTN_SECONDARY,
  GLASS_CARD,
  GLASS_INSET,
} from "../components/common/uiTokens";
import {
  type OverviewRefreshSec,
  type SpeechLangOption,
  useAppSettings,
} from "../hooks/useAppSettings";
import type { AgentTone } from "../hooks/useVoiceAgent";

interface AudioDeviceItem {
  deviceId: string;
  label: string;
}

interface VoiceStatusPayload {
  elevenlabs_configured: boolean;
  default_voice_id: string;
  model_id: string;
  tones: string[];
}

const LANG_OPTIONS: { value: SpeechLangOption; label: string }[] = [
  { value: "hi-IN", label: "Hindi (Devanagari · hi-IN)" },
  { value: "mr-IN", label: "Marathi (Devanagari · mr-IN)" },
  { value: "en-IN", label: "English (India · en-IN)" },
  { value: "en-US", label: "English (US · en-US)" },
  { value: "en-GB", label: "English (UK · en-GB)" },
];

const TONE_OPTIONS: { value: AgentTone; label: string; hint: string }[] = [
  { value: "concise", label: "Concise", hint: "Short routing summary" },
  { value: "operational", label: "Ops", hint: "Includes raw intent & action IDs" },
  { value: "support", label: "Support", hint: "Polite customer-facing phrasing" },
];

const REFRESH_OPTIONS: { value: OverviewRefreshSec; label: string }[] = [
  { value: 0, label: "Manual" },
  { value: 15, label: "15s" },
  { value: 30, label: "30s" },
  { value: 60, label: "60s" },
];

const SELECT_CLS =
  "w-full rounded-xl border border-[#2A4046] bg-[#081114] px-3 py-2 font-mono text-xs text-slate-100 focus:border-[#EFE3B8]/55 focus:outline-none";

function ToggleRow({
  label,
  description,
  checked,
  onChange,
}: {
  label: string;
  description: string;
  checked: boolean;
  onChange: (next: boolean) => void;
}) {
  return (
    <div className="flex items-start justify-between gap-3 rounded-xl border border-[#1E3136] bg-[#081114]/70 px-3.5 py-2.5">
      <div className="min-w-0">
        <p className="text-xs font-medium text-slate-100">{label}</p>
        <p className="mt-0.5 text-[11px] leading-snug text-slate-400">{description}</p>
      </div>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        aria-label={label}
        onClick={() => onChange(!checked)}
        className={`relative mt-0.5 h-5 w-9 shrink-0 rounded-full border transition-colors ${
          checked
            ? "border-[#6EE7B7]/60 bg-[#1B4A40]"
            : "border-[#2A4046] bg-[#0B1619]"
        }`}
      >
        <span
          className={`absolute left-0.5 top-0.5 h-3.5 w-3.5 rounded-full transition-transform ${
            checked ? "translate-x-4 bg-[#6EE7B7]" : "translate-x-0 bg-slate-500"
          }`}
        />
      </button>
    </div>
  );
}

export function SettingsPage({
  health,
  onRefreshHealth,
  onOpenRouting,
}: {
  health: HealthResponse | null;
  onRefreshHealth: () => void;
  onOpenRouting: () => void;
}) {
  const { settings, updateSettings, resetSettings } = useAppSettings();
  const [devices, setDevices] = useState<AudioDeviceItem[]>([]);
  const [browserVoices, setBrowserVoices] = useState<
    { name: string; lang: string; voiceURI: string }[]
  >([]);
  const [micNotice, setMicNotice] = useState<string | null>(null);
  const [voiceStatus, setVoiceStatus] = useState<VoiceStatusPayload | null>(null);
  const [cacheNotice, setCacheNotice] = useState<string | null>(null);
  const [savedNotice, setSavedNotice] = useState<string | null>(null);

  const flashSaved = useCallback((msg = "Saved locally") => {
    setSavedNotice(msg);
    window.setTimeout(() => {
      setSavedNotice((prev) => (prev === msg ? null : prev));
    }, 1800);
  }, []);

  const handleUpdate = useCallback(
    (patch: Parameters<typeof updateSettings>[0]) => {
      updateSettings(patch);
      flashSaved();
    },
    [updateSettings, flashSaved]
  );

  const loadDevices = useCallback(async () => {
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.enumerateDevices) {
      setMicNotice("Audio device listing is unavailable in this browser.");
      return;
    }
    try {
      const all = await navigator.mediaDevices.enumerateDevices();
      const inputs = all
        .filter((d) => d.kind === "audioinput")
        .map((d, idx) => ({
          deviceId: d.deviceId,
          label: d.label.trim() || `Microphone ${idx + 1}`,
        }));
      setDevices(inputs);
    } catch {
      setMicNotice("Unable to enumerate microphone devices.");
    }
  }, []);

  const handleGrantAndRefreshMic = useCallback(async () => {
    setMicNotice(null);
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
      setMicNotice("Microphone API is unavailable in this browser.");
      return;
    }
    let stream: MediaStream | null = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      await loadDevices();
      setMicNotice("Microphone list refreshed.");
    } catch {
      setMicNotice("Microphone permission denied or no input device found.");
    } finally {
      if (stream) {
        for (const track of stream.getTracks()) {
          try {
            track.stop();
          } catch {
            // ignore track stop failures
          }
        }
      }
    }
  }, [loadDevices]);

  useEffect(() => {
    void loadDevices();
    let active = true;
    fetch("/api/voice/status", { headers: { Accept: "application/json" } })
      .then((res) => (res.ok ? (res.json() as Promise<VoiceStatusPayload>) : null))
      .then((data) => {
        if (active && data) setVoiceStatus(data);
      })
      .catch(() => {
        if (active) setVoiceStatus(null);
      });

    let cleanupVoices: (() => void) | undefined;
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      const synth = window.speechSynthesis;
      const syncVoices = () => {
        try {
          const list = typeof synth.getVoices === "function" ? synth.getVoices() : [];
          setBrowserVoices(list.map((v) => ({ name: v.name, lang: v.lang, voiceURI: v.voiceURI })));
        } catch {
          // ignore voice enumeration errors
        }
      };
      syncVoices();
      const canListen = typeof synth.addEventListener === "function";
      if (canListen) {
        synth.addEventListener("voiceschanged", syncVoices);
        cleanupVoices = () => synth.removeEventListener("voiceschanged", syncVoices);
      } else {
        synth.onvoiceschanged = syncVoices;
        cleanupVoices = () => {
          if (synth.onvoiceschanged === syncVoices) synth.onvoiceschanged = null;
        };
      }
    }

    return () => {
      active = false;
      cleanupVoices?.();
    };
  }, [loadDevices]);

  const handleClearCache = () => {
    clearModelIntelligenceCache();
    setCacheNotice("Model Intelligence snapshot cache cleared.");
    window.setTimeout(() => {
      setCacheNotice((prev) =>
        prev === "Model Intelligence snapshot cache cleared." ? null : prev
      );
    }, 2400);
  };

  const handleReset = () => {
    resetSettings();
    flashSaved("Defaults restored");
  };

  return (
    <div className="space-y-4">
      {/* Header Bar */}
      <div
        className={`${GLASS_CARD} flex flex-wrap items-center justify-between gap-3 px-4 py-3`}
      >
        <div>
          <p className="font-mono text-[10px] uppercase tracking-wider text-[#EFE3B8]/85">
            CONSOLE PREFERENCES & GUARDRAILS
          </p>
          <h1 className="mt-0.5 text-lg font-semibold text-slate-50">Settings</h1>
          <p className="mt-0.5 text-xs text-slate-400">
            Configure microphone, ElevenLabs voice agent, triage defaults, and motion preferences.
            Stored locally in your browser — never exposes API keys.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <span className="rounded-full border border-[#24383D] bg-[#081114]/90 px-3 py-1 font-mono text-[10.5px] text-emerald-300">
            {savedNotice ?? "Saved locally"}
          </span>
          <button
            type="button"
            onClick={handleReset}
            className={`${BTN_SECONDARY} px-3 py-1.5 text-xs`}
          >
            Reset Defaults
          </button>
        </div>
      </div>

      {/* 2-Column Bento Settings Grid */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {/* Card 1: Voice & Microphone (STT) */}
        <section className={`${GLASS_CARD} space-y-3.5 p-4`}>
          <div className="flex items-center justify-between gap-2 border-b border-[#1E3136] pb-2.5">
            <div>
              <h2 className="text-sm font-semibold text-slate-50">Voice & Microphone (STT)</h2>
              <p className="text-[11px] text-slate-400">
                Accent locale, preferred input device, and adaptive voice capture behavior.
              </p>
            </div>
            <button
              type="button"
              onClick={() => void handleGrantAndRefreshMic()}
              className={`${BTN_SECONDARY} shrink-0 px-2.5 py-1 text-[11px]`}
            >
              Refresh / Grant Mic
            </button>
          </div>

          <div className="space-y-2.5">
            <label className="block space-y-1">
              <span className="font-mono text-[10.5px] uppercase tracking-wider text-slate-400">
                Speech Recognition Language
              </span>
              <select
                value={settings.speechLang}
                onChange={(e) =>
                  handleUpdate({ speechLang: e.target.value as SpeechLangOption })
                }
                className={SELECT_CLS}
              >
                {LANG_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </label>

            <label className="block space-y-1">
              <span className="font-mono text-[10.5px] uppercase tracking-wider text-slate-400">
                Preferred Microphone Input
              </span>
              <select
                value={settings.preferredMicDeviceId}
                onChange={(e) => handleUpdate({ preferredMicDeviceId: e.target.value })}
                className={SELECT_CLS}
              >
                <option value="">System Default Microphone</option>
                {devices.map((d) => (
                  <option key={d.deviceId} value={d.deviceId}>
                    {d.label}
                  </option>
                ))}
              </select>
            </label>

            {micNotice && (
              <p className="rounded-lg border border-[#24383D] bg-[#081114] px-2.5 py-1.5 font-mono text-[10.5px] text-amber-200/90">
                {micNotice}
              </p>
            )}

            <ToggleRow
              label="Auto-submit when stopping orb voice"
              description="Immediately send captured STT text to /api/v1/triage when clicking the listening orb."
              checked={settings.voiceAutoSubmitOnOrbStop}
              onChange={(next) => handleUpdate({ voiceAutoSubmitOnOrbStop: next })}
            />
          </div>
        </section>

        {/* Card 2: Live Voice Agent (ElevenLabs TTS) */}
        <section className={`${GLASS_CARD} space-y-3.5 p-4`}>
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1E3136] pb-2.5">
            <div>
              <h2 className="text-sm font-semibold text-slate-50">
                Live Voice Agent (ElevenLabs TTS)
              </h2>
              <p className="text-[11px] text-slate-400">
                Server-side synthesis status — API keys remain strictly on the backend.
              </p>
            </div>
            <span
              className={`rounded-full border px-2.5 py-0.5 font-mono text-[10px] ${
                voiceStatus?.elevenlabs_configured
                  ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                  : "border-[#EFE3B8]/35 bg-[#EFE3B8]/10 text-[#EFE3B8]"
              }`}
            >
              {voiceStatus?.elevenlabs_configured
                ? "ElevenLabs Configured"
                : "Browser Voice Fallback"}
            </span>
          </div>

          <div className={`${GLASS_INSET} grid grid-cols-2 gap-3 p-3 font-mono text-[11px]`}>
            <div>
              <p className="text-[10px] uppercase tracking-wider text-slate-500">Model ID</p>
              <p className="mt-0.5 truncate text-slate-100">
                {voiceStatus?.model_id ?? "Unavailable"}
              </p>
            </div>
            <div>
              <p className="text-[10px] uppercase tracking-wider text-slate-500">Default Voice ID</p>
              <p className="mt-0.5 truncate text-slate-100">
                {voiceStatus?.default_voice_id ?? "Unavailable"}
              </p>
            </div>
          </div>

          <div className="space-y-1.5">
            <label className="block space-y-1">
              <span className="font-mono text-[10.5px] uppercase tracking-wider text-slate-400">
                Browser Voice Output
              </span>
              <select
                aria-label="Browser Voice Output"
                value={settings.preferredVoiceName}
                onChange={(e) => handleUpdate({ preferredVoiceName: e.target.value })}
                className={SELECT_CLS}
              >
                <option value="">Auto (Clear Female Voice)</option>
                {browserVoices.map((v) => (
                  <option key={v.voiceURI} value={v.voiceURI}>
                    {v.name} ({v.lang})
                  </option>
                ))}
              </select>
            </label>
          </div>

          <div className="space-y-1.5">
            <span className="font-mono text-[10.5px] uppercase tracking-wider text-slate-400">
              Spoken Reply Tone
            </span>
            <div className="grid grid-cols-3 gap-2">
              {TONE_OPTIONS.map((t) => {
                const active = settings.voiceAgentTone === t.value;
                return (
                  <button
                    key={t.value}
                    type="button"
                    aria-pressed={active}
                    onClick={() => handleUpdate({ voiceAgentTone: t.value })}
                    className={`rounded-xl border px-2.5 py-2 text-left transition ${
                      active
                        ? "border-[#EFE3B8]/60 bg-[#EFE3B8]/12 text-[#FEF9E7]"
                        : "border-[#24383D] bg-[#081114]/75 text-slate-300 hover:border-[#365258]"
                    }`}
                  >
                    <p className="font-mono text-xs font-semibold">{t.label}</p>
                    <p className="mt-0.5 text-[10px] text-slate-400">{t.hint}</p>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="space-y-2">
            <ToggleRow
              label="Auto-speak grounded triage replies"
              description="Automatically synthesize or show a grounded voice reply after each Live Triage run."
              checked={settings.voiceAutoSpeak}
              onChange={(next) => handleUpdate({ voiceAutoSpeak: next })}
            />
            <ToggleRow
              label="Mute voice audio output"
              description="Keep grounded replies text-only without ElevenLabs or browser speech."
              checked={settings.voiceAgentMuted}
              onChange={(next) => handleUpdate({ voiceAgentMuted: next })}
            />
          </div>
        </section>

        {/* Card 3: Triage & Batch Defaults */}
        <section className={`${GLASS_CARD} space-y-3.5 p-4`}>
          <div className="border-b border-[#1E3136] pb-2.5">
            <h2 className="text-sm font-semibold text-slate-50">Triage & Batch Defaults</h2>
            <p className="text-[11px] text-slate-400">
              Default persistence, inspector layout, and CSV column mapping.
            </p>
          </div>

          <div className="space-y-2.5">
            <ToggleRow
              label="Persist Live Triage decisions to PostgreSQL"
              description="Pre-checks the Log PG toggle on Live Triage (raw text remains unstored)."
              checked={settings.defaultPersistTicket}
              onChange={(next) => handleUpdate({ defaultPersistTicket: next })}
            />
            <ToggleRow
              label="Show Live Triage inspector panel by default"
              description="Opens the right-hand telemetry & explanation rail automatically."
              checked={settings.defaultShowInspector}
              onChange={(next) => handleUpdate({ defaultShowInspector: next })}
            />

            <label className="block space-y-1">
              <span className="font-mono text-[10.5px] uppercase tracking-wider text-slate-400">
                Default CSV Message Column / Key
              </span>
              <input
                type="text"
                value={settings.defaultCsvTextColumn}
                maxLength={64}
                onChange={(e) => handleUpdate({ defaultCsvTextColumn: e.target.value })}
                placeholder="text"
                className={SELECT_CLS}
              />
            </label>
          </div>
        </section>

        {/* Card 4: Visuals, Motion & Cache */}
        <section className={`${GLASS_CARD} space-y-3.5 p-4`}>
          <div className="border-b border-[#1E3136] pb-2.5">
            <h2 className="text-sm font-semibold text-slate-50">Visuals, Motion & Cache</h2>
            <p className="text-[11px] text-slate-400">
              Accessibility motion override, refresh cadence, and static snapshot cache control.
            </p>
          </div>

          <div className="space-y-3">
            <div className="space-y-1.5">
              <span className="font-mono text-[10.5px] uppercase tracking-wider text-slate-400">
                Overview Auto-Sync Interval
              </span>
              <div className="flex flex-wrap gap-1.5">
                {REFRESH_OPTIONS.map((opt) => {
                  const active = settings.autoRefreshOverviewSec === opt.value;
                  return (
                    <button
                      key={opt.value}
                      type="button"
                      aria-pressed={active}
                      onClick={() => handleUpdate({ autoRefreshOverviewSec: opt.value })}
                      className={`${BTN_PILL_BASE} ${active ? BTN_PILL_ACTIVE : BTN_PILL_IDLE}`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </div>

            <ToggleRow
              label="Reduce orb animation motion"
              description="Locks the Live Triage and Overview orb rings to calm static rendering."
              checked={settings.reduceOrbMotion}
              onChange={(next) => handleUpdate({ reduceOrbMotion: next })}
            />

            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#1E3136] bg-[#081114]/70 px-3.5 py-2.5">
              <div>
                <p className="text-xs font-medium text-slate-100">Model Intelligence Cache</p>
                <p className="mt-0.5 text-[11px] text-slate-400">
                  Clear cached static validation metrics to force a fresh reload.
                </p>
              </div>
              <button
                type="button"
                onClick={handleClearCache}
                className={`${BTN_SECONDARY} shrink-0 px-3 py-1.5 text-[11px]`}
              >
                Clear Cache
              </button>
            </div>
            {cacheNotice && (
              <p className="font-mono text-[10.5px] text-emerald-300">{cacheNotice}</p>
            )}
          </div>
        </section>
      </div>

      {/* Card 5: Read-Only Locked Runtime, Privacy & Guardrails */}
      <section className={`${GLASS_CARD} space-y-3 p-4`}>
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1E3136] pb-2.5">
          <div>
            <h2 className="text-sm font-semibold text-slate-50">
              Locked Runtime, Privacy & Guardrails (Read-Only)
            </h2>
            <p className="text-[11px] text-slate-400">
              Server-enforced PS-02 locks that cannot be weakened from browser settings.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={onRefreshHealth}
              className={`${BTN_SECONDARY} px-3 py-1.5 text-xs`}
            >
              Re-check Health
            </button>
            <button
              type="button"
              onClick={onOpenRouting}
              className={`${BTN_ACCENT} rounded-xl px-3 py-1.5 text-xs font-medium`}
            >
              Open Routing Configuration →
            </button>
          </div>
        </div>

        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          <div className={`${GLASS_INSET} p-3 font-mono`}>
            <p className="text-[10px] uppercase tracking-wider text-slate-500">Model & Cal</p>
            <p className="mt-1 text-xs font-semibold text-slate-100">
              {health?.model_id ?? "—"} + {health?.calibration_ref ?? "—"}
            </p>
            <p className="mt-0.5 text-[10px] text-slate-400">
              {health?.model_id === "OE-CF-001" ? "T = 1.364035" : "T = 1.254235"}
            </p>
          </div>
          <div className={`${GLASS_INSET} p-3 font-mono`}>
            <p className="text-[10px] uppercase tracking-wider text-slate-500">Active Policy</p>
            <p className="mt-1 truncate text-xs font-semibold text-[#EFE3B8]">
              {health?.active_policy_id ?? "—"}
            </p>
            <p className="mt-0.5 text-[10px] text-slate-400">
              HR override: {health?.high_risk_protection_enabled ? "enabled" : "off"}
            </p>
          </div>
          <div className={`${GLASS_INSET} p-3 font-mono`}>
            <p className="text-[10px] uppercase tracking-wider text-slate-500">Runtime</p>
            <p className="mt-1 text-xs font-semibold text-slate-100">
              {health?.device ?? "—"} · {health?.offline_mode ? "offline" : "online"}
            </p>
            <p className="mt-0.5 text-[10px] text-slate-400">
              DB: {health?.db_connected ? "connected" : "disconnected"}
            </p>
          </div>
          <div className={`${GLASS_INSET} p-3 font-mono`}>
            <p className="text-[10px] uppercase tracking-wider text-slate-500">Privacy & Split</p>
            <p className="mt-1 text-xs font-semibold text-emerald-300">
              store_raw_text = {health ? String(health.store_raw_text) : "false"}
            </p>
            <p className="mt-0.5 text-[10px] text-slate-400">test.jsonl sealed (3,080)</p>
          </div>
        </div>
      </section>
    </div>
  );
}
