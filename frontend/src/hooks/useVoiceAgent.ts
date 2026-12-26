import { type MutableRefObject, useCallback, useEffect, useRef, useState } from "react";
import type { TriageResponse } from "../api/types";

export type AgentTone = "concise" | "operational" | "support";

export type VoicePlaybackMode =
  | "idle"
  | "synthesizing"
  | "elevenlabs"
  | "browser_tts"
  | "text_fallback"
  | "muted";

function friendlyIntent(slug: string): string {
  return slug
    .replace(/_/g, " ")
    .trim()
    .toLowerCase()
    .replace(/\bpin\b/g, "PIN")
    .replace(/\batm\b/g, "ATM")
    .replace(/\bapple pay\b/g, "Apple Pay")
    .replace(/\bgoogle pay\b/g, "Google Pay");
}

function humanizeSlug(slug: string): string {
  return slug.replace(/_/g, " ").trim();
}

export interface BrowserVoiceOption {
  name: string;
  lang: string;
  voiceURI: string;
  localService: boolean;
}

export const DEFAULT_BROWSER_TTS_RATE = 0.98;
export const DEFAULT_BROWSER_TTS_PITCH = 1.02;

const TONE_SPEECH_RATE: Record<AgentTone, number> = {
  concise: DEFAULT_BROWSER_TTS_RATE,
  operational: DEFAULT_BROWSER_TTS_RATE,
  support: 0.96,
};

const FEMALE_VOICE_RE =
  /\b(aria|zira|sonia|clara|jenny|neerja|natasha|libby|samantha|ava|emma|olivia|hazel|susan|heera|rachel|female|zira desktop|victoria|karen|moira|tessa|fiona|serena|priya|aditi|kajal)\b/i;

const MALE_VOICE_RE =
  /\b(david|mark|george|ryan|guy|prabhat|ravi|daniel|alex|james|william|andrew|brian|christopher|eric|roger|steffan|male|rishabh|arjun)\b/i;

function scoreBrowserVoice(voice: SpeechSynthesisVoice, targetLang: string): number {
  const name = (voice.name || "").toLowerCase();
  const lang = (voice.lang || "").toLowerCase();
  let score = 0;

  const isMale = MALE_VOICE_RE.test(name);
  const isGoogleFemale =
    /google\s+(us|uk)\s+english/i.test(name) && !/male/i.test(name) && !isMale;
  const isFemale = FEMALE_VOICE_RE.test(name) || isGoogleFemale;

  if (isFemale && !isMale) {
    score += 100;
  } else if (isMale) {
    score -= 60;
  }

  // Keep English speech ahead of unrelated languages when falling back
  if (targetLang && lang === targetLang) {
    score += 180;
  } else if (lang === "en-in") {
    score += 170;
  } else if (lang === "en-gb") {
    score += 168;
  } else if (lang === "en-us") {
    score += 166;
  } else if (lang.startsWith("en-")) {
    score += 150;
  } else if (lang === "en") {
    score += 148;
  }

  // Subtle naturalness tie-breaker favoring soft neural voices over desktop ones
  if (/\b(natural|neural)\b/i.test(name)) score += 18;
  if (/\b(online|google)\b/i.test(name)) score += 10;
  if (/\bdesktop\b/i.test(name)) score -= 4;
  if (!voice.localService) score += 6;
  if (voice.default) score += 2;

  return score;
}

/**
 * Pick the clearest browser speech synthesis voice for the requested locale,
 * honoring an explicit user override first and ranking female voices ahead of male ones.
 */
export function selectBrowserVoice(
  voices: ReadonlyArray<SpeechSynthesisVoice>,
  lang?: string,
  preferredVoiceName?: string
): SpeechSynthesisVoice | null {
  if (!voices.length) return null;

  const override = (preferredVoiceName ?? "").trim().toLowerCase();
  if (override) {
    const matched = voices.find(
      (v) => v.voiceURI.toLowerCase() === override || v.name.toLowerCase() === override
    );
    if (matched) return matched;
  }

  const target = (lang ?? "").trim().toLowerCase();
  let best = voices[0];
  let bestScore = scoreBrowserVoice(best, target);
  for (let i = 1; i < voices.length; i++) {
    const candidate = voices[i];
    const score = scoreBrowserVoice(candidate, target);
    if (score > bestScore) {
      best = candidate;
      bestScore = score;
    }
  }
  return best;
}

/**
 * Returns true when a playback request duplicates the most recently spoken run token.
 */
export function shouldSkipDuplicateSpeak(lastRunKey: string, nextRunKey: string): boolean {
  return Boolean(nextRunKey) && lastRunKey === nextRunKey;
}

/**
 * Build a brief 3-part spoken reply (Acknowledgement + Intent -> Evidence -> Routing).
 * Uses only live /api/v1/triage telemetry and omits policy/disclaimer boilerplate.
 */
export function buildGroundedReply(result: TriageResponse, _tone: AgentTone): string {
  const top1 = friendlyIntent(result.predicted_intent || result.top_k_candidates[0]?.intent || "");
  const top2Raw = result.top_k_candidates.find(
    (c) => friendlyIntent(c.intent) !== top1
  )?.intent;
  const top2 = top2Raw ? friendlyIntent(top2Raw) : null;
  const team = humanizeSlug(result.support_team);
  const confPct = (result.calibrated_confidence * 100).toFixed(1);
  const marginPct = (result.top1_top2_margin * 100).toFixed(1);
  const energyVal = result.uncertainty_signals.energy.toFixed(2);

  if (result.action === "auto_handle") {
    return `Understood — this looks like ${top1}. At ${confPct}% confidence with a ${marginPct}% margin, I've auto-routed it to ${team}.`;
  }

  if (result.action === "clarify_with_top_k") {
    if (top2) {
      return `Got it — I'm hearing ${top1}, possibly ${top2}. At ${confPct}% confidence, I've paused to ask for clarification before routing.`;
    }
    return `Got it — I'm hearing ${top1}. At ${confPct}% confidence, I've paused to ask for clarification before routing.`;
  }

  if (result.action === "suspected_oos_review") {
    return `I heard your message, closest banking match ${top1}. Due to low confidence (${confPct}%) and high energy (${energyVal}), I've routed it to manual review.`;
  }

  if (result.calibrated_confidence < 0.25) {
    return `I heard your message, but confidence is only ${confPct}%. Because that's too low to route reliably, I've escalated it for human review.`;
  }

  return `I heard your request, closest match ${top1}. Because confidence is only ${confPct}%, I've escalated it to ${team} for human review.`;
}

export interface UseVoiceAgentResult {
  elevenLabsConfigured: boolean;
  tone: AgentTone;
  setTone: (next: AgentTone) => void;
  muted: boolean;
  setMuted: (next: boolean) => void;
  autoSpeak: boolean;
  setAutoSpeak: (next: boolean) => void;
  isSpeaking: boolean;
  playbackMode: VoicePlaybackMode;
  lastSpokenText: string;
  agentNotice: string | null;
  availableVoices: BrowserVoiceOption[];
  preferredVoiceName: string;
  setPreferredVoiceName: (next: string) => void;
  speakingLevelRef: MutableRefObject<number>;
  speakResult: (
    result: TriageResponse,
    overrideTone?: AgentTone,
    lang?: string,
    runKey?: string
  ) => Promise<void>;
  speakText: (
    replyText: string,
    overrideTone?: AgentTone,
    lang?: string,
    runKey?: string
  ) => Promise<void>;
  replayLast: (lang?: string) => Promise<void>;
  stopSpeaking: () => void;
  clearAgentReply: () => void;
  syncReplyForResult: (result: TriageResponse) => void;
}

export function useVoiceAgent({
  onSpeechStart,
  onSpeechEnd,
}: {
  onSpeechStart?: () => void;
  onSpeechEnd?: () => void;
} = {}): UseVoiceAgentResult {
  const [elevenLabsConfigured, setElevenLabsConfigured] = useState(false);
  const [tone, setTone] = useState<AgentTone>("concise");
  const [muted, setMuted] = useState(false);
  const [autoSpeak, setAutoSpeak] = useState(true);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [playbackMode, setPlaybackMode] = useState<VoicePlaybackMode>("idle");
  const [lastSpokenText, setLastSpokenText] = useState("");
  const [agentNotice, setAgentNotice] = useState<string | null>(null);
  const [availableVoices, setAvailableVoices] = useState<BrowserVoiceOption[]>([]);
  const [preferredVoiceName, setPreferredVoiceName] = useState("");

  const speakingLevelRef = useRef(0);
  const abortRef = useRef<AbortController | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const objectUrlRef = useRef<string | null>(null);
  const pulseRafRef = useRef<number | null>(null);
  const synthActiveRef = useRef(false);
  const speechSessionIdRef = useRef(0);
  const lastSpokenRunKeyRef = useRef("");
  const elevenLabsConfiguredRef = useRef(elevenLabsConfigured);
  const mutedRef = useRef(muted);
  const toneRef = useRef(tone);
  const preferredVoiceNameRef = useRef(preferredVoiceName);
  const lastSpokenTextRef = useRef(lastSpokenText);
  const onSpeechStartRef = useRef(onSpeechStart);
  const onSpeechEndRef = useRef(onSpeechEnd);
  elevenLabsConfiguredRef.current = elevenLabsConfigured;
  mutedRef.current = muted;
  toneRef.current = tone;
  preferredVoiceNameRef.current = preferredVoiceName;
  lastSpokenTextRef.current = lastSpokenText;
  onSpeechStartRef.current = onSpeechStart;
  onSpeechEndRef.current = onSpeechEnd;

  useEffect(() => {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) return;
    const synth = window.speechSynthesis;
    const syncVoices = () => {
      try {
        const list = typeof synth.getVoices === "function" ? synth.getVoices() : [];
        const mapped: BrowserVoiceOption[] = list.map((v) => ({
          name: v.name,
          lang: v.lang,
          voiceURI: v.voiceURI,
          localService: Boolean(v.localService),
        }));
        setAvailableVoices(mapped);
      } catch {
        // ignore voice enumeration errors
      }
    };
    syncVoices();
    const canListen = typeof synth.addEventListener === "function";
    if (canListen) {
      synth.addEventListener("voiceschanged", syncVoices);
    } else {
      synth.onvoiceschanged = syncVoices;
    }
    return () => {
      if (canListen) {
        synth.removeEventListener("voiceschanged", syncVoices);
      } else if (synth.onvoiceschanged === syncVoices) {
        synth.onvoiceschanged = null;
      }
    };
  }, []);

  const stopSpeaking = useCallback(() => {
    speechSessionIdRef.current += 1;
    synthActiveRef.current = false;

    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    if (pulseRafRef.current !== null) {
      cancelAnimationFrame(pulseRafRef.current);
      pulseRafRef.current = null;
    }
    if (audioRef.current) {
      audioRef.current.onended = null;
      audioRef.current.onerror = null;
      try {
        audioRef.current.pause();
      } catch {
        // ignore pause failures
      }
      audioRef.current = null;
    }
    if (objectUrlRef.current) {
      try {
        URL.revokeObjectURL(objectUrlRef.current);
      } catch {
        // ignore revoke failures
      }
      objectUrlRef.current = null;
    }
    if (
      typeof window !== "undefined" &&
      "speechSynthesis" in window &&
      typeof window.speechSynthesis.cancel === "function"
    ) {
      try {
        window.speechSynthesis.cancel();
      } catch {
        // ignore browser synthesis cancel failures
      }
    }
    speakingLevelRef.current = 0;
    setIsSpeaking(false);
    setPlaybackMode(mutedRef.current ? "muted" : "idle");
  }, []);

  const startSpeakingPulse = useCallback((shouldContinue: () => boolean) => {
    if (pulseRafRef.current !== null) {
      cancelAnimationFrame(pulseRafRef.current);
      pulseRafRef.current = null;
    }
    const tick = (now: number) => {
      if (!shouldContinue()) {
        speakingLevelRef.current = 0;
        pulseRafRef.current = null;
        return;
      }
      const t = now * 0.008;
      speakingLevelRef.current = 0.34 + 0.2 * Math.sin(t) + 0.1 * Math.cos(t * 2.1);
      pulseRafRef.current = requestAnimationFrame(tick);
    };
    pulseRafRef.current = requestAnimationFrame(tick);
  }, []);

  const speakWithBrowserTts = useCallback(
    (replyText: string, activeTone: AgentTone, lang?: string): boolean => {
      if (
        typeof window === "undefined" ||
        !("speechSynthesis" in window) ||
        typeof SpeechSynthesisUtterance === "undefined"
      ) {
        return false;
      }
      try {
        const synth = window.speechSynthesis;
        const sessionId = speechSessionIdRef.current;
        const utterance = new SpeechSynthesisUtterance(replyText);
        utterance.lang = lang || "en-US";
        utterance.rate = TONE_SPEECH_RATE[activeTone];
        utterance.pitch = DEFAULT_BROWSER_TTS_PITCH;

        let voices: SpeechSynthesisVoice[] = [];
        try {
          voices = typeof synth.getVoices === "function" ? synth.getVoices() : [];
        } catch {
          voices = [];
        }
        const chosen = selectBrowserVoice(voices, utterance.lang, preferredVoiceNameRef.current);
        if (chosen) utterance.voice = chosen;

        utterance.onstart = () => {
          if (sessionId !== speechSessionIdRef.current) return;
          synthActiveRef.current = true;
          onSpeechStartRef.current?.();
          setIsSpeaking(true);
          setPlaybackMode("browser_tts");
          startSpeakingPulse(() => sessionId === speechSessionIdRef.current && synthActiveRef.current);
        };

        utterance.onend = () => {
          if (sessionId !== speechSessionIdRef.current) return;
          synthActiveRef.current = false;
          if (pulseRafRef.current !== null) {
            cancelAnimationFrame(pulseRafRef.current);
            pulseRafRef.current = null;
          }
          speakingLevelRef.current = 0;
          setIsSpeaking(false);
          setPlaybackMode("browser_tts");
          onSpeechEndRef.current?.();
        };

        utterance.onerror = (event) => {
          if (sessionId !== speechSessionIdRef.current) return;
          const code = typeof event?.error === "string" ? event.error : "";
          synthActiveRef.current = false;
          if (pulseRafRef.current !== null) {
            cancelAnimationFrame(pulseRafRef.current);
            pulseRafRef.current = null;
          }
          speakingLevelRef.current = 0;
          setIsSpeaking(false);
          if (code === "canceled" || code === "interrupted") return;
          setPlaybackMode("text_fallback");
          setAgentNotice("Browser speech synthesis unavailable — showing grounded text reply.");
        };

        synthActiveRef.current = true;
        setIsSpeaking(true);
        setPlaybackMode("browser_tts");
        startSpeakingPulse(() => sessionId === speechSessionIdRef.current && synthActiveRef.current);
        const needsCancel = Boolean(synth.speaking || synth.pending);
        if (synth.paused && typeof synth.resume === "function") {
          try {
            synth.resume();
          } catch {
            // ignore resume failures
          }
        }
        if (needsCancel) {
          try {
            synth.cancel();
          } catch {
            // ignore stale queue cancellation failures
          }
          window.setTimeout(() => {
            if (sessionId !== speechSessionIdRef.current || !synthActiveRef.current) return;
            try {
              synth.speak(utterance);
            } catch {
              synthActiveRef.current = false;
              speakingLevelRef.current = 0;
              setIsSpeaking(false);
              setPlaybackMode("text_fallback");
            }
          }, 35);
        } else {
          synth.speak(utterance);
        }
        return true;
      } catch {
        synthActiveRef.current = false;
        speakingLevelRef.current = 0;
        setIsSpeaking(false);
        return false;
      }
    },
    [startSpeakingPulse]
  );

  useEffect(() => {
    let active = true;
    fetch("/api/voice/status", { headers: { Accept: "application/json" } })
      .then((res) => (res.ok ? res.json() : null))
      .then((data: { elevenlabs_configured?: boolean } | null) => {
        if (active && data && typeof data.elevenlabs_configured === "boolean") {
          setElevenLabsConfigured(data.elevenlabs_configured);
        }
      })
      .catch(() => {
        if (active) setElevenLabsConfigured(false);
      });
    return () => {
      active = false;
      stopSpeaking();
    };
  }, [stopSpeaking]);

  const synthesizeAndPlay = useCallback(
    async (replyText: string, activeTone: AgentTone, lang?: string) => {
      stopSpeaking();
      setLastSpokenText(replyText);
      setAgentNotice(null);

      if (mutedRef.current) {
        setPlaybackMode("muted");
        return;
      }

      if (!elevenLabsConfiguredRef.current) {
        const started = speakWithBrowserTts(replyText, activeTone, lang);
        if (started) {
          setAgentNotice("Speaking via browser voice (ElevenLabs key not configured).");
        } else {
          setPlaybackMode("text_fallback");
          setAgentNotice("Browser speech synthesis unavailable — showing grounded text reply.");
        }
        return;
      }

      const controller = new AbortController();
      abortRef.current = controller;
      setPlaybackMode("synthesizing");

      const fallbackToBrowser = (reason: string) => {
        const started = speakWithBrowserTts(replyText, activeTone, lang);
        if (started) {
          setAgentNotice(`${reason} — speaking via browser voice.`);
        } else {
          setIsSpeaking(false);
          setPlaybackMode("text_fallback");
          setAgentNotice(`${reason} — showing grounded text reply.`);
        }
      };

      try {
        const res = await fetch("/api/voice/tts", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Accept: "audio/mpeg, application/json",
          },
          body: JSON.stringify({ text: replyText, tone: activeTone }),
          signal: controller.signal,
        });

        if (controller.signal.aborted) return;

        const ctype = res.headers.get("content-type") ?? "";
        if (!res.ok || !ctype.includes("audio")) {
          fallbackToBrowser("ElevenLabs unavailable");
          return;
        }

        const blob = await res.blob();
        if (controller.signal.aborted) return;

        const url = URL.createObjectURL(blob);
        objectUrlRef.current = url;
        const audio = new Audio(url);
        audioRef.current = audio;

        audio.onended = () => {
          stopSpeaking();
          setPlaybackMode("elevenlabs");
          onSpeechEndRef.current?.();
        };
        audio.onerror = () => {
          stopSpeaking();
          onSpeechEndRef.current?.();
          fallbackToBrowser("Audio playback failed");
        };

        onSpeechStartRef.current?.();
        setIsSpeaking(true);
        setPlaybackMode("elevenlabs");
        startSpeakingPulse(() =>
          Boolean(audioRef.current && !audioRef.current.paused && !audioRef.current.ended)
        );
        await audio.play();
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") {
          return;
        }
        stopSpeaking();
        fallbackToBrowser("ElevenLabs unavailable");
      } finally {
        if (abortRef.current === controller) {
          abortRef.current = null;
        }
      }
    },
    [stopSpeaking, speakWithBrowserTts, startSpeakingPulse]
  );

  const speakText = useCallback(
    async (
      replyText: string,
      overrideTone?: AgentTone,
      lang?: string,
      runKey?: string
    ) => {
      const activeTone = overrideTone ?? toneRef.current;
      const dedupeKey = runKey ?? `${replyText}:${activeTone}`;
      if (shouldSkipDuplicateSpeak(lastSpokenRunKeyRef.current, dedupeKey)) {
        return;
      }
      lastSpokenRunKeyRef.current = dedupeKey;
      await synthesizeAndPlay(replyText, activeTone, lang);
    },
    [synthesizeAndPlay]
  );

  const speakResult = useCallback(
    async (
      result: TriageResponse,
      overrideTone?: AgentTone,
      lang?: string,
      runKey?: string
    ) => {
      const activeTone = overrideTone ?? toneRef.current;
      const dedupeKey =
        runKey ??
        `${result.ticket_id ?? result.text_sha256}:${result.action}:${result.predicted_intent}:${activeTone}`;
      if (shouldSkipDuplicateSpeak(lastSpokenRunKeyRef.current, dedupeKey)) {
        return;
      }
      lastSpokenRunKeyRef.current = dedupeKey;
      const reply = buildGroundedReply(result, activeTone);
      await synthesizeAndPlay(reply, activeTone, lang);
    },
    [synthesizeAndPlay]
  );

  const replayLast = useCallback(
    async (lang?: string) => {
      const existing = lastSpokenTextRef.current;
      if (!existing) return;
      await synthesizeAndPlay(existing, toneRef.current, lang);
    },
    [synthesizeAndPlay]
  );

  const clearAgentReply = useCallback(() => {
    lastSpokenRunKeyRef.current = "";
    stopSpeaking();
    setLastSpokenText("");
    setAgentNotice(null);
    setPlaybackMode("idle");
  }, [stopSpeaking]);

  const syncReplyForResult = useCallback(
    (result: TriageResponse) => {
      lastSpokenRunKeyRef.current = "";
      stopSpeaking();
      const nextReply = buildGroundedReply(result, toneRef.current);
      setLastSpokenText(nextReply);
      setAgentNotice(null);
      setPlaybackMode(mutedRef.current ? "muted" : "idle");
    },
    [stopSpeaking]
  );

  return {
    elevenLabsConfigured,
    tone,
    setTone,
    muted,
    setMuted,
    autoSpeak,
    setAutoSpeak,
    isSpeaking,
    playbackMode,
    lastSpokenText,
    agentNotice,
    availableVoices,
    preferredVoiceName,
    setPreferredVoiceName,
    speakingLevelRef,
    speakResult,
    speakText,
    replayLast,
    stopSpeaking,
    clearAgentReply,
    syncReplyForResult,
  };
}
