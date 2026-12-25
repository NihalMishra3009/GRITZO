import { describe, expect, it } from "vitest";
import {
  computeAdaptiveMicLevel,
  pickBestTranscriptAlternative,
  resolveDefaultSpeechLang,
} from "./useVoiceTriage";

describe("pickBestTranscriptAlternative", () => {
  it("prefers banking domain vocabulary over a close-confidence homophone", () => {
    const result = {
      isFinal: true,
      length: 2,
      0: { transcript: "activate my david card", confidence: 0.78 },
      1: { transcript: "activate my debit card", confidence: 0.72 },
    };
    expect(pickBestTranscriptAlternative(result)).toBe("activate my debit card");
  });

  it("respects a clearly higher-confidence alternative", () => {
    const result = {
      isFinal: true,
      length: 2,
      0: { transcript: "what is the weather today", confidence: 0.96 },
      1: { transcript: "debit", confidence: 0.35 },
    };
    expect(pickBestTranscriptAlternative(result)).toBe("what is the weather today");
  });
});

describe("computeAdaptiveMicLevel", () => {
  it("lifts quiet speech above ambient floor into a strong usable level", () => {
    const res = computeAdaptiveMicLevel(0.008, 0.002, 0.045);
    expect(res.level).toBeGreaterThan(0.25);
  });

  it("keeps ambient floor near zero", () => {
    const res = computeAdaptiveMicLevel(0.002, 0.002, 0.045);
    expect(res.level).toBe(0);
  });
});

describe("resolveDefaultSpeechLang", () => {
  it("returns a valid BCP-47 English tag", () => {
    const lang = resolveDefaultSpeechLang();
    expect(lang).toMatch(/^en(-[A-Za-z]{2})?$/);
  });
});
