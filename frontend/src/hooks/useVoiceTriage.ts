import { type MutableRefObject, useCallback, useEffect, useRef, useState } from "react";

interface SpeechRecognitionAlternativeLike {
  transcript: string;
  confidence?: number;
}

interface SpeechRecognitionResultLike {
  isFinal: boolean;
  length: number;
  [index: number]: SpeechRecognitionAlternativeLike;
}

interface SpeechRecognitionResultListLike {
  length: number;
  [index: number]: SpeechRecognitionResultLike;
}

interface SpeechRecognitionEventLike {
  resultIndex: number;
  results: SpeechRecognitionResultListLike;
}

interface SpeechRecognitionErrorEventLike {
  error: string;
}

interface SpeechRecognitionLike {
  continuous: boolean;
  interimResults: boolean;
  maxAlternatives?: number;
  lang: string;
  onresult: ((event: SpeechRecognitionEventLike) => void) | null;
  onerror: ((event: SpeechRecognitionErrorEventLike) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
  abort?: () => void;
}

type SpeechRecognitionCtor = new () => SpeechRecognitionLike;

export interface VoiceAudioFrame {
  level: number; // 0..1 auto-gained overall voice amplitude
  bass: number; // 0..1 low-frequency body/syllable thump
  mid: number; // 0..1 vocal formant mid-band energy
  treble: number; // 0..1 sibilance/high-frequency shimmer
  bins: number[]; // 24 normalized 0..1 frequency bins for radial wave rendering
}

const BIN_COUNT = 24;
const MAX_EMPTY_RESTARTS = 6;

function createEmptyAudioFrame(): VoiceAudioFrame {
  return {
    level: 0,
    bass: 0,
    mid: 0,
    treble: 0,
    bins: new Array<number>(BIN_COUNT).fill(0),
  };
}

function getSpeechRecognitionCtor(): SpeechRecognitionCtor | null {
  if (typeof window === "undefined") return null;
  const w = window as unknown as {
    SpeechRecognition?: SpeechRecognitionCtor;
    webkitSpeechRecognition?: SpeechRecognitionCtor;
  };
  return w.SpeechRecognition ?? w.webkitSpeechRecognition ?? null;
}

function getAudioContextCtor(): typeof AudioContext | null {
  if (typeof window === "undefined") return null;
  const w = window as unknown as {
    AudioContext?: typeof AudioContext;
    webkitAudioContext?: typeof AudioContext;
  };
  return w.AudioContext ?? w.webkitAudioContext ?? null;
}

function smoothEnvelope(current: number, target: number): number {
  const rate = target > current ? 0.48 : 0.18;
  return current + (target - current) * rate;
}

function meanNormalizedBand(data: Uint8Array, startBin: number, endBin: number): number {
  const lo = Math.max(0, startBin);
  const hi = Math.min(data.length - 1, endBin);
  if (hi < lo) return 0;
  let sum = 0;
  for (let i = lo; i <= hi; i++) {
    sum += data[i];
  }
  return sum / ((hi - lo + 1) * 255);
}

function normalizeToken(word: string): string {
  return word.toLowerCase().replace(/^[^a-z0-9']+|[^a-z0-9']+$/g, "");
}

function joinDeduped(prefix: string, addition: string): string {
  const p = prefix.replace(/\s+/g, " ").trim();
  const a = addition.replace(/\s+/g, " ").trim();
  if (!p) return a;
  if (!a) return p;

  const pWords = p.split(" ");
  const aWords = a.split(" ");
  const pNorm = pWords.map(normalizeToken);
  const aNorm = aWords.map(normalizeToken);

  // If the tail of prefix already contains the entire addition, skip duplicating it
  if (aNorm.length <= pNorm.length) {
    const start = pNorm.length - aNorm.length;
    let fullMatch = true;
    for (let i = 0; i < aNorm.length; i++) {
      if (pNorm[start + i] !== aNorm[i]) {
        fullMatch = false;
        break;
      }
    }
    if (fullMatch) return p;
  }

  // Drop longest suffix/prefix word overlap
  const maxOverlap = Math.min(pNorm.length, aNorm.length);
  for (let k = maxOverlap; k >= 1; k--) {
    let matches = true;
    for (let i = 0; i < k; i++) {
      if (!aNorm[i] || pNorm[pNorm.length - k + i] !== aNorm[i]) {
        matches = false;
        break;
      }
    }
    if (matches) {
      const rest = aWords.slice(k).join(" ");
      return rest ? `${p} ${rest}` : p;
    }
  }

  return `${p} ${a}`;
}

const BANKING_VOCAB_TERMS: ReadonlyArray<string> = [
  "debit",
  "credit",
  "card",
  "pin",
  "atm",
  "transfer",
  "apple pay",
  "google pay",
  "balance",
  "refund",
  "verify",
  "identity",
  "declined",
  "top up",
  "charge",
  "payment",
  "bank",
  "account",
  "fraud",
  "stolen",
  "exchange",
  "fee",
  "cash",
  "withdrawal",
  "contactless",
  "activate",
  "statement",
];

export type MicSignalStatus = "idle" | "silent" | "active";

export interface AudioInputOption {
  deviceId: string;
  label: string;
}

export function resolveDefaultSpeechLang(): string {
  if (typeof navigator === "undefined") return "en-US";
  const lang = (navigator.language || "").trim();
  const tz =
    typeof Intl !== "undefined" ? Intl.DateTimeFormat().resolvedOptions().timeZone || "" : "";
  if (lang.toLowerCase() === "en-in" || tz === "Asia/Kolkata" || tz === "Asia/Calcutta") {
    return "en-IN";
  }
  if (/^en(-[A-Za-z]{2})?$/i.test(lang)) {
    return lang;
  }
  return "en-US";
}

export function pickBestTranscriptAlternative(result: SpeechRecognitionResultLike): string {
  let bestText = "";
  let bestScore = -Infinity;
  const count = Math.max(0, result.length || 0);

  for (let i = 0; i < count; i++) {
    const alt = result[i];
    const raw = (alt?.transcript ?? "").trim();
    if (!raw) continue;
    const lower = raw.toLowerCase();
    let domainMatches = 0;
    for (const term of BANKING_VOCAB_TERMS) {
      const escaped = term.replace(/\s+/g, "\\s+");
      if (new RegExp(`\\b${escaped}\\b`, "i").test(lower)) {
        domainMatches += 1;
      }
    }
    const baseConf =
      typeof alt.confidence === "number" && Number.isFinite(alt.confidence) ? alt.confidence : 0.5;
    const score = baseConf + domainMatches * 0.08;
    if (score > bestScore) {
      bestScore = score;
      bestText = raw;
    }
  }
  return bestText;
}

export function computeAdaptiveMicLevel(
  rms: number,
  noiseFloor: number,
  peakRms: number
): { level: number; nextNoiseFloor: number; nextPeakRms: number } {
  const safeRms = Math.max(0, Number.isFinite(rms) ? rms : 0);
  const clampedFloor = Math.max(0.0012, Math.min(0.018, noiseFloor));
  const nextNoiseFloor =
    safeRms < clampedFloor * 1.4
      ? Math.max(0.0012, Math.min(0.018, clampedFloor * 0.96 + safeRms * 0.04))
      : clampedFloor;
  const decayedPeak = Math.max(0.035, peakRms * 0.996);
  const nextPeakRms = safeRms > decayedPeak ? decayedPeak * 0.35 + safeRms * 0.65 : decayedPeak;

  const gate = nextNoiseFloor * 1.15;
  const above = Math.max(0, safeRms - gate);
  if (above <= 0) {
    return { level: 0, nextNoiseFloor, nextPeakRms };
  }
  const span = Math.max(0.025, nextPeakRms - nextNoiseFloor);
  const normalized = above / span;
  const level = Math.min(1, 1 - Math.exp(-normalized * 2.4));
  return { level, nextNoiseFloor, nextPeakRms };
}

export interface UseVoiceTriageResult {
  isListening: boolean;
  sttSupported: boolean;
  interimText: string;
  voiceError: string | null;
  micSignalStatus: MicSignalStatus;
  audioDevices: AudioInputOption[];
  selectedDeviceId: string;
  setSelectedDeviceId: (deviceId: string) => void;
  speechLang: string;
  setSpeechLang: (lang: string) => void;
  audioLevelRef: MutableRefObject<number>;
  audioDataRef: MutableRefObject<VoiceAudioFrame>;
  toggleListening: () => Promise<void>;
  stopListening: (opts?: { discardTrailing?: boolean }) => string;
  clearTranscript: () => void;
  syncManualText: (nextText: string) => void;
}

export function useVoiceTriage({
  getBaseText,
  onTranscript,
  onFinalTranscript,
  autoSubmitDelayMs = 850,
  micOnly = false,
}: {
  getBaseText?: () => string;
  onTranscript?: (nextText: string) => void;
  onFinalTranscript?: (finalText: string) => void;
  autoSubmitDelayMs?: number;
  micOnly?: boolean;
} = {}): UseVoiceTriageResult {
  const [isListening, setIsListening] = useState(false);
  const [interimText, setInterimText] = useState("");
  const [voiceError, setVoiceError] = useState<string | null>(null);
  const [micSignalStatus, setMicSignalStatus] = useState<MicSignalStatus>("idle");
  const [audioDevices, setAudioDevices] = useState<AudioInputOption[]>([]);
  const [selectedDeviceId, setSelectedDeviceIdState] = useState("");
  const [speechLang, setSpeechLangState] = useState<string>(() => resolveDefaultSpeechLang());
  const sttSupported = getSpeechRecognitionCtor() !== null;

  const audioLevelRef = useRef<number>(0);
  const audioDataRef = useRef<VoiceAudioFrame>(createEmptyAudioFrame());
  const recognitionRef = useRef<SpeechRecognitionLike | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const rafRef = useRef<number | null>(null);
  const restartTimerRef = useRef<number | null>(null);
  const finalTimerRef = useRef<number | null>(null);
  const lastAutoSubmittedRef = useRef("");
  const sttImpulseRef = useRef(0);
  const isListeningRef = useRef(false);
  const fatalErrorRef = useRef(false);
  const restartAttemptsRef = useRef(0);
  const committedPrefixRef = useRef("");
  const lastSessionFinalRef = useRef("");
  const lastSessionInterimRef = useRef("");
  const sessionResultOffsetRef = useRef(0);
  const lastResultLengthRef = useRef(0);
  const selectedDeviceIdRef = useRef(selectedDeviceId);
  const speechLangRef = useRef(speechLang);
  const signalStatusRef = useRef<MicSignalStatus>("idle");
  selectedDeviceIdRef.current = selectedDeviceId;
  speechLangRef.current = speechLang;

  const setSelectedDeviceId = useCallback((deviceId: string) => {
    selectedDeviceIdRef.current = deviceId;
    setSelectedDeviceIdState(deviceId);
  }, []);

  const setSpeechLang = useCallback((lang: string) => {
    speechLangRef.current = lang;
    setSpeechLangState(lang);
  }, []);

  const refreshAudioDevices = useCallback(async () => {
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.enumerateDevices) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const inputs = devices
        .filter((d) => d.kind === "audioinput")
        .map((d, idx) => ({
          deviceId: d.deviceId,
          label: d.label.trim() || `Microphone ${idx + 1}`,
        }));
      setAudioDevices(inputs);
    } catch {
      // Ignore enumeration errors in restricted environments
    }
  }, []);

  useEffect(() => {
    void refreshAudioDevices();
    const md = typeof navigator !== "undefined" ? navigator.mediaDevices : undefined;
    if (!md?.addEventListener) return;
    const onChange = () => void refreshAudioDevices();
    md.addEventListener("devicechange", onChange);
    return () => {
      md.removeEventListener("devicechange", onChange);
    };
  }, [refreshAudioDevices]);

  const getBaseTextRef = useRef(getBaseText);
  const onTranscriptRef = useRef(onTranscript);
  const onFinalTranscriptRef = useRef(onFinalTranscript);
  const autoSubmitDelayMsRef = useRef(autoSubmitDelayMs);
  const micOnlyRef = useRef(micOnly);
  getBaseTextRef.current = getBaseText;
  onTranscriptRef.current = onTranscript;
  onFinalTranscriptRef.current = onFinalTranscript;
  autoSubmitDelayMsRef.current = autoSubmitDelayMs;
  micOnlyRef.current = micOnly;

  const resetAudioRefs = useCallback(() => {
    sttImpulseRef.current = 0;
    audioLevelRef.current = 0;
    const frame = audioDataRef.current;
    frame.level = 0;
    frame.bass = 0;
    frame.mid = 0;
    frame.treble = 0;
    for (let i = 0; i < frame.bins.length; i++) {
      frame.bins[i] = 0;
    }
  }, []);

  const stopListening = useCallback(
    (opts?: { discardTrailing?: boolean }): string => {
      const discardTrailing = Boolean(opts?.discardTrailing);
      isListeningRef.current = false;
      fatalErrorRef.current = false;
      restartAttemptsRef.current = 0;

      if (restartTimerRef.current !== null) {
        window.clearTimeout(restartTimerRef.current);
        restartTimerRef.current = null;
      }

      if (finalTimerRef.current !== null) {
        window.clearTimeout(finalTimerRef.current);
        finalTimerRef.current = null;
      }

      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }

      resetAudioRefs();

      const rec = recognitionRef.current;
      recognitionRef.current = null;
      if (rec) {
        rec.onresult = null;
        rec.onerror = null;
        rec.onend = null;
        try {
          if (rec.abort) {
            rec.abort();
          } else {
            rec.stop();
          }
        } catch {
          // Ignore if recognition already stopped
        }
      }

      const stream = streamRef.current;
      streamRef.current = null;
      if (stream) {
        for (const track of stream.getTracks()) {
          try {
            track.stop();
          } catch {
            // Ignore track stop errors
          }
        }
      }

      const ctx = audioCtxRef.current;
      audioCtxRef.current = null;
      if (ctx) {
        try {
          void ctx.close();
        } catch {
          // Ignore AudioContext close errors
        }
      }

      const trailing = lastSessionFinalRef.current || lastSessionInterimRef.current;
      const captured = trailing
        ? joinDeduped(committedPrefixRef.current, trailing)
        : committedPrefixRef.current;
      if (discardTrailing) {
        committedPrefixRef.current = "";
      } else if (trailing) {
        committedPrefixRef.current = captured;
        onTranscriptRef.current?.(captured);
      }

      lastSessionFinalRef.current = "";
      lastSessionInterimRef.current = "";
      sessionResultOffsetRef.current = 0;
      lastResultLengthRef.current = 0;
      signalStatusRef.current = "idle";

      setMicSignalStatus("idle");
      setInterimText("");
      setIsListening(false);
      return discardTrailing ? "" : captured.trim();
    },
    [resetAudioRefs]
  );

  const clearTranscript = useCallback(() => {
    if (finalTimerRef.current !== null) {
      window.clearTimeout(finalTimerRef.current);
      finalTimerRef.current = null;
    }
    lastAutoSubmittedRef.current = "";
    committedPrefixRef.current = "";
    lastSessionFinalRef.current = "";
    lastSessionInterimRef.current = "";
    sessionResultOffsetRef.current = lastResultLengthRef.current;
    setInterimText("");
    onTranscriptRef.current?.("");

    if (isListeningRef.current && recognitionRef.current) {
      restartAttemptsRef.current = 0;
      const oldRec = recognitionRef.current;
      oldRec.onresult = null;
      try {
        if (oldRec.abort) {
          oldRec.abort();
        } else {
          oldRec.stop();
        }
      } catch {
        // Ignore if recognition already stopped
      }
    }
  }, []);

  const syncManualText = useCallback(
    (nextText: string) => {
      const trimmed = nextText.trim();
      if (!trimmed) {
        clearTranscript();
        return;
      }
      committedPrefixRef.current = trimmed;
      lastSessionFinalRef.current = "";
      lastSessionInterimRef.current = "";
      sessionResultOffsetRef.current = lastResultLengthRef.current;
      setInterimText("");
    },
    [clearTranscript]
  );

  useEffect(() => {
    return () => {
      stopListening();
    };
  }, [stopListening]);

  const toggleListening = useCallback(async () => {
    if (isListeningRef.current) {
      stopListening();
      return;
    }

    setVoiceError(null);
    setInterimText("");
    fatalErrorRef.current = false;
    restartAttemptsRef.current = 0;
    lastAutoSubmittedRef.current = "";
    committedPrefixRef.current = getBaseTextRef.current ? getBaseTextRef.current().trim() : "";
    lastSessionFinalRef.current = "";
    lastSessionInterimRef.current = "";
    sessionResultOffsetRef.current = 0;
    lastResultLengthRef.current = 0;
    signalStatusRef.current = "idle";
    setMicSignalStatus("idle");

    const Ctor = getSpeechRecognitionCtor();
    const AudioCtxCtor = getAudioContextCtor();
    let hasMicStream = false;

    if (typeof navigator !== "undefined" && navigator.mediaDevices?.getUserMedia && AudioCtxCtor) {
      try {
        const chosenDevice = selectedDeviceIdRef.current;
        const preferredConstraints: MediaStreamConstraints = {
          audio: {
            ...(chosenDevice ? { deviceId: { exact: chosenDevice } } : {}),
            channelCount: 1,
            echoCancellation: false,
            noiseSuppression: false,
            autoGainControl: true,
          },
        };
        let stream: MediaStream;
        try {
          stream = await navigator.mediaDevices.getUserMedia(preferredConstraints);
        } catch (constraintErr) {
          const errName = constraintErr instanceof Error ? constraintErr.name : "";
          if (errName === "OverconstrainedError" || errName === "ConstraintNotSatisfiedError") {
            stream = await navigator.mediaDevices.getUserMedia({ audio: true });
          } else {
            throw constraintErr;
          }
        }
        streamRef.current = stream;
        hasMicStream = true;
        void refreshAudioDevices();

        const audioCtx = new AudioCtxCtor();
        audioCtxRef.current = audioCtx;
        if (audioCtx.state === "suspended") {
          await audioCtx.resume();
        }

        const source = audioCtx.createMediaStreamSource(stream);
        const analyser = audioCtx.createAnalyser();
        analyser.fftSize = 1024;
        analyser.minDecibels = -85;
        analyser.maxDecibels = -15;
        analyser.smoothingTimeConstant = 0.45;
        const silentGain = audioCtx.createGain();
        silentGain.gain.value = 0;
        source.connect(analyser);
        analyser.connect(silentGain);
        silentGain.connect(audioCtx.destination);

        const timeData = new Uint8Array(analyser.fftSize);
        const freqData = new Uint8Array(analyser.frequencyBinCount);
        let smoothLevel = 0;
        let smoothBass = 0;
        let smoothMid = 0;
        let smoothTreble = 0;
        let noiseFloor = 0.0022;
        let peakRms = 0.045;
        let lastActiveAt = performance.now();
        let tickCount = 0;

        const sample = () => {
          if (!isListeningRef.current) return;
          tickCount += 1;
          analyser.getByteTimeDomainData(timeData);
          analyser.getByteFrequencyData(freqData);

          let sumSq = 0;
          for (let i = 0; i < timeData.length; i++) {
            const norm = (timeData[i] - 128) / 128;
            sumSq += norm * norm;
          }
          const rms = Math.sqrt(sumSq / timeData.length);
          const adaptive = computeAdaptiveMicLevel(rms, noiseFloor, peakRms);
          noiseFloor = adaptive.nextNoiseFloor;
          peakRms = adaptive.nextPeakRms;
          const rmsLevel = adaptive.level;

          // Decay STT fallback pulse smoothly for drivers with attenuated Web Audio capture
          sttImpulseRef.current *= 0.88;
          if (sttImpulseRef.current < 0.005) sttImpulseRef.current = 0;
          const impulse = sttImpulseRef.current;
          const useImpulse = rmsLevel < 0.08 && impulse > 0;

          const levelTarget = Math.max(rmsLevel, impulse);
          const nowMs = performance.now();
          if (levelTarget > 0.08) {
            lastActiveAt = nowMs;
            if (signalStatusRef.current !== "active") {
              signalStatusRef.current = "active";
              setMicSignalStatus("active");
            }
          } else if (nowMs - lastActiveAt > 2500 && signalStatusRef.current !== "silent") {
            signalStatusRef.current = "silent";
            setMicSignalStatus("silent");
          }

          const bassTarget = Math.min(
            1,
            Math.max(
              meanNormalizedBand(freqData, 2, 10) * 2.2,
              useImpulse ? impulse * 0.92 : 0
            )
          );
          const midTarget = Math.min(
            1,
            Math.max(
              meanNormalizedBand(freqData, 11, 48) * 2.4,
              useImpulse ? impulse * 0.82 : 0
            )
          );
          const trebleTarget = Math.min(
            1,
            Math.max(
              meanNormalizedBand(freqData, 49, 128) * 2.7,
              useImpulse ? impulse * 0.6 : 0
            )
          );

          smoothLevel = smoothEnvelope(smoothLevel, levelTarget);
          smoothBass = smoothEnvelope(smoothBass, bassTarget);
          smoothMid = smoothEnvelope(smoothMid, midTarget);
          smoothTreble = smoothEnvelope(smoothTreble, trebleTarget);

          const frame = audioDataRef.current;
          frame.level = smoothLevel;
          frame.bass = smoothBass;
          frame.mid = smoothMid;
          frame.treble = smoothTreble;

          // Linearly map speech-rich bins 2..64 across 24 reusable radial slots
          for (let i = 0; i < BIN_COUNT; i++) {
            const startBin = 2 + Math.floor((i * 62) / BIN_COUNT);
            const endBin = Math.min(64, 2 + Math.floor(((i + 1) * 62) / BIN_COUNT));
            const raw = meanNormalizedBand(freqData, startBin, endBin);
            let boosted = Math.min(1, raw * 2.3);
            if (useImpulse) {
              const wave = 0.55 + 0.45 * Math.sin(i * 0.68 + tickCount * 0.24);
              boosted = Math.max(boosted, Math.min(1, impulse * wave));
            }
            frame.bins[i] = smoothEnvelope(frame.bins[i], boosted);
          }

          audioLevelRef.current = smoothLevel;
          rafRef.current = requestAnimationFrame(sample);
        };

        isListeningRef.current = true;
        rafRef.current = requestAnimationFrame(sample);
      } catch (err) {
        const name = err instanceof Error ? err.name : "";
        const isPermissionErr = name === "NotAllowedError" || name === "PermissionDeniedError";
        if (isPermissionErr) {
          setVoiceError("Microphone permission denied. Allow mic access to use voice input.");
          stopListening();
          return;
        }
        if (Ctor && !micOnlyRef.current) {
          setVoiceError("Audio visualizer unavailable; Speech-to-Text continues in fallback mode.");
        } else if (name === "NotFoundError" || name === "DevicesNotFoundError") {
          setVoiceError("No microphone detected. Connect a mic to use voice input.");
          stopListening();
          return;
        } else {
          setVoiceError("Unable to access microphone. Check browser permissions and try again.");
          stopListening();
          return;
        }
      }
    }

    if (micOnlyRef.current) {
      if (hasMicStream) {
        isListeningRef.current = true;
        setIsListening(true);
      } else {
        setVoiceError("Microphone visualization is not supported in this browser.");
        stopListening();
      }
      return;
    }

    if (!Ctor) {
      if (hasMicStream) {
        isListeningRef.current = true;
        setIsListening(true);
        setVoiceError(
          "Browser Speech-to-Text unavailable (use Chrome/Edge); orb mic reactivity active."
        );
      } else {
        setVoiceError("Voice input is not supported in this browser (use Chrome or Edge).");
        stopListening();
      }
      return;
    }

    const startRecognition = () => {
      try {
        const rec = new Ctor();
        rec.continuous = true;
        rec.interimResults = true;
        rec.maxAlternatives = 3;
        rec.lang = speechLangRef.current;

        rec.onresult = (event: SpeechRecognitionEventLike) => {
          restartAttemptsRef.current = 0;
          lastResultLengthRef.current = event.results.length;

          if (finalTimerRef.current !== null) {
            window.clearTimeout(finalTimerRef.current);
            finalTimerRef.current = null;
          }

          let sessionFinals = "";
          let sessionInterim = "";

          for (let i = sessionResultOffsetRef.current; i < event.results.length; i++) {
            const result = event.results[i];
            const phrase = result ? pickBestTranscriptAlternative(result) : "";
            if (!phrase) continue;
            if (result.isFinal) {
              sessionFinals = joinDeduped(sessionFinals, phrase);
            } else {
              sessionInterim = joinDeduped(sessionInterim, phrase);
            }
          }

          lastSessionFinalRef.current = sessionFinals;
          lastSessionInterimRef.current = sessionInterim;
          setInterimText(sessionInterim);

          const spoken = joinDeduped(sessionFinals, sessionInterim);
          if (spoken) {
            sttImpulseRef.current = 0.72;
          }
          const combined = joinDeduped(committedPrefixRef.current, spoken);
          onTranscriptRef.current?.(combined);

          if (sessionFinals && !sessionInterim && onFinalTranscriptRef.current) {
            const combinedFinal = joinDeduped(committedPrefixRef.current, sessionFinals);
            if (combinedFinal && combinedFinal !== lastAutoSubmittedRef.current) {
              finalTimerRef.current = window.setTimeout(() => {
                finalTimerRef.current = null;
                if (!isListeningRef.current) return;
                lastAutoSubmittedRef.current = combinedFinal;
                onFinalTranscriptRef.current?.(combinedFinal);
              }, autoSubmitDelayMsRef.current);
            }
          }
        };

        rec.onerror = (event: SpeechRecognitionErrorEventLike) => {
          if (event.error === "aborted") return;
          if (event.error === "not-allowed" || event.error === "service-not-allowed") {
            fatalErrorRef.current = true;
            setVoiceError("Speech recognition permission denied.");
            stopListening();
          } else if (event.error === "audio-capture") {
            fatalErrorRef.current = true;
            setVoiceError(
              "No microphone audio detected — check Windows mic input or select another mic below."
            );
            stopListening();
          } else if (event.error === "no-speech") {
            // Keep listening softly on transient silence
          } else if (event.error === "network") {
            fatalErrorRef.current = true;
            setVoiceError("Speech-to-Text network error; check browser connectivity.");
            stopListening();
          } else {
            fatalErrorRef.current = true;
            setVoiceError(`Speech-to-Text error: ${event.error}`);
            stopListening();
          }
        };

        rec.onend = () => {
          if (!isListeningRef.current || fatalErrorRef.current) {
            return;
          }
          const toCommit = lastSessionFinalRef.current || lastSessionInterimRef.current;
          if (toCommit) {
            committedPrefixRef.current = joinDeduped(committedPrefixRef.current, toCommit);
            onTranscriptRef.current?.(committedPrefixRef.current);
          }
          lastSessionFinalRef.current = "";
          lastSessionInterimRef.current = "";
          sessionResultOffsetRef.current = 0;
          lastResultLengthRef.current = 0;

          if (
            toCommit &&
            committedPrefixRef.current &&
            committedPrefixRef.current !== lastAutoSubmittedRef.current &&
            finalTimerRef.current === null &&
            onFinalTranscriptRef.current
          ) {
            const pendingFinal = committedPrefixRef.current;
            finalTimerRef.current = window.setTimeout(() => {
              finalTimerRef.current = null;
              if (!isListeningRef.current) return;
              lastAutoSubmittedRef.current = pendingFinal;
              onFinalTranscriptRef.current?.(pendingFinal);
            }, autoSubmitDelayMsRef.current);
          }

          if (restartAttemptsRef.current >= MAX_EMPTY_RESTARTS) {
            stopListening();
            return;
          }
          restartAttemptsRef.current += 1;
          restartTimerRef.current = window.setTimeout(() => {
            restartTimerRef.current = null;
            if (!isListeningRef.current || fatalErrorRef.current) return;
            startRecognition();
          }, 150);
        };

        recognitionRef.current = rec;
        isListeningRef.current = true;
        setIsListening(true);
        rec.start();
      } catch {
        if (hasMicStream) {
          isListeningRef.current = true;
          setIsListening(true);
          setVoiceError("Speech-to-Text failed to start; orb mic reactivity active.");
        } else {
          setVoiceError("Unable to start voice recognition.");
          stopListening();
        }
      }
    };

    startRecognition();
  }, [stopListening, refreshAudioDevices]);

  return {
    isListening,
    sttSupported,
    interimText,
    voiceError,
    micSignalStatus,
    audioDevices,
    selectedDeviceId,
    setSelectedDeviceId,
    speechLang,
    setSpeechLang,
    audioLevelRef,
    audioDataRef,
    toggleListening,
    stopListening,
    clearTranscript,
    syncManualText,
  };
}
