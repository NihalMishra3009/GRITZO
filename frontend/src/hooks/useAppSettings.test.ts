import { beforeEach, describe, expect, it } from "vitest";
import {
  DEFAULT_APP_SETTINGS,
  loadAppSettings,
  resetAppSettings,
  saveAppSettings,
} from "./useAppSettings";

function createMemoryStorage(): Storage {
  const map = new Map<string, string>();
  return {
    get length() {
      return map.size;
    },
    clear: () => map.clear(),
    getItem: (key: string) => map.get(key) ?? null,
    key: (idx: number) => Array.from(map.keys())[idx] ?? null,
    removeItem: (key: string) => {
      map.delete(key);
    },
    setItem: (key: string, value: string) => {
      map.set(key, value);
    },
  };
}

describe("useAppSettings storage helpers", () => {
  beforeEach(() => {
    const store = createMemoryStorage();
    if (typeof window === "undefined") {
      Object.defineProperty(globalThis, "window", {
        value: {
          localStorage: store,
          dispatchEvent: () => true,
        },
        configurable: true,
      });
    } else {
      Object.defineProperty(window, "localStorage", {
        value: store,
        configurable: true,
      });
    }
  });

  it("loads defaults when storage is empty", () => {
    expect(loadAppSettings()).toEqual(DEFAULT_APP_SETTINGS);
  });

  it("merges partial persisted settings safely", () => {
    window.localStorage.setItem(
      "intentfit.console.settings.v1",
      JSON.stringify({ voiceAgentTone: "operational", defaultCsvTextColumn: "message" })
    );
    const loaded = loadAppSettings();
    expect(loaded.voiceAgentTone).toBe("operational");
    expect(loaded.defaultCsvTextColumn).toBe("message");
    expect(loaded.defaultPersistTicket).toBe(DEFAULT_APP_SETTINGS.defaultPersistTicket);
  });

  it("falls back to defaults on invalid JSON", () => {
    window.localStorage.setItem("intentfit.console.settings.v1", "{bad-json");
    expect(loadAppSettings()).toEqual(DEFAULT_APP_SETTINGS);
  });

  it("persists and resets settings cleanly", () => {
    saveAppSettings({
      ...DEFAULT_APP_SETTINGS,
      preferredVoiceName: "Microsoft Aria Online (Natural) - English (United States)",
      reduceOrbMotion: true,
      autoRefreshOverviewSec: 30,
    });
    expect(loadAppSettings().preferredVoiceName).toBe(
      "Microsoft Aria Online (Natural) - English (United States)"
    );
    expect(loadAppSettings().reduceOrbMotion).toBe(true);
    expect(loadAppSettings().autoRefreshOverviewSec).toBe(30);

    const afterReset = resetAppSettings();
    expect(afterReset).toEqual(DEFAULT_APP_SETTINGS);
    expect(loadAppSettings()).toEqual(DEFAULT_APP_SETTINGS);
  });
});
