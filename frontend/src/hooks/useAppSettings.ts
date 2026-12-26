import { useCallback, useEffect, useState } from "react";
import type { AgentTone } from "./useVoiceAgent";
import { resolveDefaultSpeechLang } from "./useVoiceTriage";

export type SpeechLangOption = "hi-IN" | "mr-IN" | "en-IN" | "en-US" | "en-GB";
export type OverviewRefreshSec = 0 | 15 | 30 | 60;

export interface AppSettings {
  speechLang: SpeechLangOption;
  preferredMicDeviceId: string;
  preferredVoiceName: string;
  voiceAgentTone: AgentTone;
  voiceAgentMuted: boolean;
  voiceAutoSpeak: boolean;
  voiceAutoSubmitOnOrbStop: boolean;
  defaultPersistTicket: boolean;
  defaultShowInspector: boolean;
  defaultCsvTextColumn: string;
  reduceOrbMotion: boolean;
  autoRefreshOverviewSec: OverviewRefreshSec;
}

const STORAGE_KEY = "intentfit.console.settings.v1";
const CHANGE_EVENT = "intentfit:settings-changed";

function coerceSpeechLang(raw: unknown): SpeechLangOption {
  if (
    raw === "hi-IN" ||
    raw === "mr-IN" ||
    raw === "en-IN" ||
    raw === "en-US" ||
    raw === "en-GB"
  ) {
    return raw;
  }
  return "en-US";
}

function coerceTone(raw: unknown): AgentTone {
  if (raw === "concise" || raw === "operational" || raw === "support") return raw;
  return "concise";
}

function coerceRefreshSec(raw: unknown): OverviewRefreshSec {
  if (raw === 0 || raw === 15 || raw === 30 || raw === 60) return raw;
  return 15;
}

export const DEFAULT_APP_SETTINGS: AppSettings = {
  speechLang: coerceSpeechLang(resolveDefaultSpeechLang()),
  preferredMicDeviceId: "",
  preferredVoiceName: "",
  voiceAgentTone: "concise",
  voiceAgentMuted: false,
  voiceAutoSpeak: true,
  voiceAutoSubmitOnOrbStop: true,
  defaultPersistTicket: true,
  defaultShowInspector: true,
  defaultCsvTextColumn: "text",
  reduceOrbMotion: false,
  autoRefreshOverviewSec: 15,
};

function sanitizeSettings(raw: Partial<Record<keyof AppSettings, unknown>>): AppSettings {
  const csvCol =
    typeof raw.defaultCsvTextColumn === "string" && raw.defaultCsvTextColumn.trim()
      ? raw.defaultCsvTextColumn.trim().slice(0, 64)
      : DEFAULT_APP_SETTINGS.defaultCsvTextColumn;

  return {
    speechLang: raw.speechLang !== undefined ? coerceSpeechLang(raw.speechLang) : DEFAULT_APP_SETTINGS.speechLang,
    preferredMicDeviceId:
      typeof raw.preferredMicDeviceId === "string"
        ? raw.preferredMicDeviceId
        : DEFAULT_APP_SETTINGS.preferredMicDeviceId,
    preferredVoiceName:
      typeof raw.preferredVoiceName === "string"
        ? raw.preferredVoiceName
        : DEFAULT_APP_SETTINGS.preferredVoiceName,
    voiceAgentTone:
      raw.voiceAgentTone !== undefined ? coerceTone(raw.voiceAgentTone) : DEFAULT_APP_SETTINGS.voiceAgentTone,
    voiceAgentMuted:
      typeof raw.voiceAgentMuted === "boolean"
        ? raw.voiceAgentMuted
        : DEFAULT_APP_SETTINGS.voiceAgentMuted,
    voiceAutoSpeak:
      typeof raw.voiceAutoSpeak === "boolean"
        ? raw.voiceAutoSpeak
        : DEFAULT_APP_SETTINGS.voiceAutoSpeak,
    voiceAutoSubmitOnOrbStop:
      typeof raw.voiceAutoSubmitOnOrbStop === "boolean"
        ? raw.voiceAutoSubmitOnOrbStop
        : DEFAULT_APP_SETTINGS.voiceAutoSubmitOnOrbStop,
    defaultPersistTicket:
      typeof raw.defaultPersistTicket === "boolean"
        ? raw.defaultPersistTicket
        : DEFAULT_APP_SETTINGS.defaultPersistTicket,
    defaultShowInspector:
      typeof raw.defaultShowInspector === "boolean"
        ? raw.defaultShowInspector
        : DEFAULT_APP_SETTINGS.defaultShowInspector,
    defaultCsvTextColumn: csvCol,
    reduceOrbMotion:
      typeof raw.reduceOrbMotion === "boolean"
        ? raw.reduceOrbMotion
        : DEFAULT_APP_SETTINGS.reduceOrbMotion,
    autoRefreshOverviewSec:
      raw.autoRefreshOverviewSec !== undefined
        ? coerceRefreshSec(raw.autoRefreshOverviewSec)
        : DEFAULT_APP_SETTINGS.autoRefreshOverviewSec,
  };
}

export function loadAppSettings(): AppSettings {
  if (typeof window === "undefined") return { ...DEFAULT_APP_SETTINGS };
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return { ...DEFAULT_APP_SETTINGS };
    const parsed = JSON.parse(raw) as unknown;
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      return { ...DEFAULT_APP_SETTINGS };
    }
    return sanitizeSettings(parsed as Partial<Record<keyof AppSettings, unknown>>);
  } catch {
    return { ...DEFAULT_APP_SETTINGS };
  }
}

export function saveAppSettings(next: AppSettings): AppSettings {
  const sanitized = sanitizeSettings(next as unknown as Partial<Record<keyof AppSettings, unknown>>);
  if (typeof window !== "undefined") {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(sanitized));
    } catch {
      // Ignore quota / restricted storage errors
    }
    window.dispatchEvent(new CustomEvent<AppSettings>(CHANGE_EVENT, { detail: sanitized }));
  }
  return sanitized;
}

export function resetAppSettings(): AppSettings {
  const fresh = { ...DEFAULT_APP_SETTINGS };
  if (typeof window !== "undefined") {
    try {
      window.localStorage.removeItem(STORAGE_KEY);
    } catch {
      // Ignore restricted storage errors
    }
    window.dispatchEvent(new CustomEvent<AppSettings>(CHANGE_EVENT, { detail: fresh }));
  }
  return fresh;
}

export function useAppSettings() {
  const [settings, setSettings] = useState<AppSettings>(() => loadAppSettings());

  useEffect(() => {
    const onCustom = (e: Event) => {
      const detail = (e as CustomEvent<AppSettings>).detail;
      setSettings(detail ? sanitizeSettings(detail as unknown as Partial<Record<keyof AppSettings, unknown>>) : loadAppSettings());
    };
    const onStorage = (e: StorageEvent) => {
      if (e.key === STORAGE_KEY || e.key === null) {
        setSettings(loadAppSettings());
      }
    };
    window.addEventListener(CHANGE_EVENT, onCustom);
    window.addEventListener("storage", onStorage);
    return () => {
      window.removeEventListener(CHANGE_EVENT, onCustom);
      window.removeEventListener("storage", onStorage);
    };
  }, []);

  const updateSettings = useCallback((patch: Partial<AppSettings>) => {
    setSettings((prev) => saveAppSettings({ ...prev, ...patch }));
  }, []);

  const resetSettings = useCallback(() => {
    setSettings(resetAppSettings());
  }, []);

  return { settings, updateSettings, resetSettings };
}
