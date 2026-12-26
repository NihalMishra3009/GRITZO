import { type FormEvent, memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { apiClient } from "../api/client";
import type {
  HealthResponse,
  OverviewResponse,
  RoutingAction,
  TicketRecord,
  TriageResponse,
} from "../api/types";
import {
  ActionBadge,
  EvidenceBadge,
  RiskBadge,
  StatusBadge,
  TranslatedBridgeBadge,
  isDevanagariTranslated,
} from "../components/common/Badges";
import { DatasetExplainer } from "../components/overlays/DatasetExplainer";
import { ModelStreamCanvas, type StreamCriterion, type StreamItem } from "../components/canvas/ModelStreamCanvas";
import type { AgentPhase } from "../components/canvas/ParticleSphereCore";
import { ErrorBanner } from "../components/common/StateViews";
import {
  BTN_ACCENT,
  BTN_PILL_ACTIVE,
  BTN_PILL_BASE,
  BTN_PILL_IDLE,
  BTN_SECONDARY,
  GLASS_CARD,
  INPUT_BAR_DARK,
} from "../components/common/uiTokens";
import { type SpeechLangOption, useAppSettings } from "../hooks/useAppSettings";
import { type AgentTone, useVoiceAgent } from "../hooks/useVoiceAgent";
import {
  type LiveQueueItem,
  type UseLiveCustomerQueueResult,
} from "../hooks/useLiveCustomerQueue";
import { useVoiceTriage } from "../hooks/useVoiceTriage";
import {
  QUEUE_STATUS_META,
  type ReadoutSource,
  formatHumanIntent,
  formatLanePill,
  formatLangPill,
  formatRelativeAge,
  formatShortTicketId,
  queueItemToTriageResponse,
} from "./liveQueueFormatters";
import {
  type SessionRun,
  buildSessionRun,
  formatTriageError,
  resolveVoiceStopDecision,
  upsertSessionRuns,
} from "./liveTriageState";

const TONE_OPTIONS: { key: AgentTone; label: string }[] = [
  { key: "concise", label: "Concise" },
  { key: "operational", label: "Ops" },
  { key: "support", label: "Support" },
];

const SYNTHETIC_SAMPLES = [
  { label: "Clean in-scope", text: "My new debit card arrived today, how do I activate it?" },
  { label: "High-risk fraud", text: "I noticed a card payment I do not recognize on my statement." },
  { label: "Apple Pay (in-scope)", text: "Can I add my card to Apple Pay on my iPhone?" },
  { label: "Lexical trap (OOS)", text: "i want an apple" },
  { label: "Stub (Debit)", text: "Debit" },
  { label: "Stub (Pin)", text: "Pin" },
  { label: "Unrelated OOS", text: "Can you recommend a good Italian restaurant near the airport?" },
];

const ACTION_HEX: Record<RoutingAction, string> = {
  auto_handle: "#34d399",
  clarify_with_top_k: "#fbbf24",
  human_escalate: "#fb7185",
  suspected_oos_review: "#a78bfa",
};

const ACTION_TAG: Record<RoutingAction, string> = {
  auto_handle: "AUTO",
  clarify_with_top_k: "CLARIFY",
  human_escalate: "ESCALATE",
  suspected_oos_review: "OOS",
};

const GLASS = GLASS_CARD;
const SECONDARY_BTN = BTN_SECONDARY;

function asNum(val: unknown, fallback: number): number {
  return typeof val === "number" && Number.isFinite(val) ? val : fallback;
}

/** Dotted vertical equalizer sparkline matching the Operational Overview inspector */
const DotMatrixSparkline = memo(function DotMatrixSparkline({
  value,
  color,
}: {
  value: number;
  color: string;
}) {
  const cols = 18;
  const rows = 7;
  const clamped = Math.max(0.08, Math.min(1, value));
  return (
    <div className="flex items-end gap-[3px]" aria-hidden="true">
      {Array.from({ length: cols }).map((_, c) => {
        const wave = Math.sin((c / (cols - 1)) * Math.PI);
        const target = Math.max(1, Math.round(rows * (0.2 + 0.8 * wave * clamped)));
        return (
          <div key={c} className="flex flex-col-reverse gap-[2.5px]">
            {Array.from({ length: rows }).map((__, r) => {
              const lit = r < target;
              return (
                <span
                  key={r}
                  className="h-[3px] w-[3px] rounded-full"
                  style={{
                    backgroundColor: lit ? color : "rgba(148, 163, 184, 0.14)",
                    opacity: lit ? 0.45 + 0.55 * (r / rows) : 1,
                  }}
                />
              );
            })}
          </div>
        );
      })}
    </div>
  );
});

export function LiveTriagePage({
  health,
  onTriaged,
  onOpenQueue,
  liveQueue,
}: {
  health?: HealthResponse | null;
  onTriaged?: () => void;
  onOpenQueue?: () => void;
  liveQueue?: UseLiveCustomerQueueResult;
}) {
  const { settings, updateSettings } = useAppSettings();
  const [text, setText] = useState("");
  const [traceOpen, setTraceOpen] = useState(false);
  const [inspectedQueueId, setInspectedQueueId] = useState<string | null>(null);
  const [activeReadoutSource, setActiveReadoutSource] =
    useState<ReadoutSource>("live_triage");
  const textRef = useRef(text);
  textRef.current = text;
  const submittingRef = useRef(false);
  const lastSentRef = useRef("");
  const triageRunSeqRef = useRef(0);
  const voiceAutoSubmitRef = useRef(settings.voiceAutoSubmitOnOrbStop);
  voiceAutoSubmitRef.current = settings.voiceAutoSubmitOnOrbStop;
  const stopListeningRef = useRef<(opts?: { discardTrailing?: boolean }) => string>(() => "");
  const runTriageQueryRef = useRef<
    (rawQuery: string, forceSpeak?: boolean, fromVoice?: boolean) => Promise<void>
  >(async () => { });
  const {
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
  } = useVoiceTriage({
    getBaseText: () => textRef.current,
    onTranscript: (spoken) => setText(spoken),
    onFinalTranscript: (finalText) => {
      const trimmed = finalText.trim();
      if (!trimmed || !voiceAutoSubmitRef.current || submittingRef.current) return;
      if (lastSentRef.current === trimmed) return;
      lastSentRef.current = trimmed;
      stopListeningRef.current({ discardTrailing: true });
      setText(trimmed);
      void runTriageQueryRef.current(trimmed, true, true);
    },
  });
  stopListeningRef.current = stopListening;
  const {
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
    syncReplyForResult,
  } = useVoiceAgent({
    onSpeechStart: () => {
      stopListeningRef.current({ discardTrailing: true });
    },
  });
  const [voiceTurnMeta, setVoiceTurnMeta] = useState<{
    inputTranscript: string;
    translatedEnglish: string | null;
    bridgeStatus: "ok" | "fallback_raw" | "degraded_offline";
    modelResponse: string;
  } | null>(null);
  const [turnRouteSource, setTurnRouteSource] = useState<
    "voice_turn" | "triage" | "triage_fallback"
  >("triage");
  const [voiceTurnNotice, setVoiceTurnNotice] = useState<string | null>(null);
  const [persistTicket, setPersistTicket] = useState(() => settings.defaultPersistTicket);
  const [result, setResult] = useState<TriageResponse | null>(null);
  const [, setActiveQuery] = useState("");
  const [sessionHistory, setSessionHistory] = useState<SessionRun[]>([]);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [recentTickets, setRecentTickets] = useState<TicketRecord[]>([]);
  const [activeCriterion, setActiveCriterion] = useState<string>("auto_handle");
  const [selectedCand, setSelectedCand] = useState<string | null>(null);
  const [showInspector, setShowInspector] = useState(() => settings.defaultShowInspector);

  // Sync persisted preferences from Settings page into live hooks
  useEffect(() => {
    setSpeechLang(settings.speechLang);
  }, [settings.speechLang, setSpeechLang]);

  useEffect(() => {
    setSelectedDeviceId(settings.preferredMicDeviceId);
  }, [settings.preferredMicDeviceId, setSelectedDeviceId]);

  useEffect(() => {
    setTone(settings.voiceAgentTone);
  }, [settings.voiceAgentTone, setTone]);

  useEffect(() => {
    setMuted(settings.voiceAgentMuted);
    if (settings.voiceAgentMuted) stopSpeaking();
  }, [settings.voiceAgentMuted, setMuted, stopSpeaking]);

  useEffect(() => {
    setAutoSpeak(settings.voiceAutoSpeak);
  }, [settings.voiceAutoSpeak, setAutoSpeak]);

  useEffect(() => {
    setPreferredVoiceName(settings.preferredVoiceName);
  }, [settings.preferredVoiceName, setPreferredVoiceName]);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  submittingRef.current = submitting;

  async function handleCopy(val: string, key: string) {
    try {
      await navigator.clipboard.writeText(val);
      setCopiedId(key);
      window.setTimeout(() => setCopiedId((prev) => (prev === key ? null : prev)), 1600);
    } catch {
      // Clipboard API may be blocked in restricted contexts
    }
  }

  const loadLiveContext = useCallback(async () => {
    try {
      const [ov, q] = await Promise.all([
        apiClient.getOverview(),
        apiClient.listQueue({ status: "all", limit: 30, sort_by: "created_at", sort_order: "desc" }),
      ]);
      setOverview(ov);
      setRecentTickets(q.items.length > 0 ? q.items : ov.recent_activity);
    } catch {
      // Non-fatal; triage itself still works directly against /api/v1/triage
    }
  }, []);

  useEffect(() => {
    void loadLiveContext();
  }, [loadLiveContext]);

  useEffect(() => {
    return () => {
      stopListening();
      stopSpeaking();
    };
  }, [stopListening, stopSpeaking]);

  const runTriageQuery = useCallback(
    async (rawQuery: string, forceSpeak = false, fromVoice = false) => {
      const trimmed = rawQuery.trim();
      if (!trimmed) {
        setError("Please enter a customer message.");
        return;
      }
      stopSpeaking();
      stopListening({ discardTrailing: true });
      setSubmitting(true);
      setError(null);
      setVoiceTurnNotice(null);
      try {
        let res: TriageResponse | null = null;
        let voiceReply: string | null = null;
        let usedSource: "voice_turn" | "triage" | "triage_fallback" = "triage";
        let nextVoiceMeta: {
          inputTranscript: string;
          translatedEnglish: string | null;
          bridgeStatus: "ok" | "fallback_raw" | "degraded_offline";
          modelResponse: string;
        } | null = null;

        if (fromVoice || speechLang === "hi-IN" || speechLang === "mr-IN") {
          try {
            const srcLang =
              speechLang === "hi-IN"
                ? "hin_Deva"
                : speechLang === "mr-IN"
                  ? "mar_Deva"
                  : undefined;
            const turnRes = await fetch("/api/voice/turn", {
              method: "POST",
              headers: { "Content-Type": "application/json", Accept: "application/json" },
              body: JSON.stringify({
                transcript: trimmed,
                src_lang: srcLang,
                persist_ticket: false,
                tone,
              }),
            });
            if (turnRes.ok) {
              const turnData = (await turnRes.json()) as {
                input_transcript: string;
                translated_english: string | null;
                bridge_status?: "ok" | "fallback_raw" | "degraded_offline";
                model_response: string;
                routing_decision: Record<string, unknown>;
              };
              const rd = turnData.routing_decision;
              res = {
                evidence_source: "live_operational",
                ticket_id: null,
                status: (rd.action === "auto_handle"
                  ? "auto_resolved"
                  : rd.action === "clarify_with_top_k"
                    ? "pending_clarification"
                    : rd.action === "suspected_oos_review"
                      ? "pending_oos_review"
                      : "pending_escalation") as TriageResponse["status"],
                text_sha256: `voice-${Date.now().toString(16)}`,
                text_char_count: trimmed.length,
                text_word_count: trimmed.split(/\s+/).length,
                raw_text_stored: false,
                predicted_intent: String(rd.predicted_intent ?? ""),
                support_team: String(rd.support_team ?? ""),
                risk_tier: (rd.risk_tier as TriageResponse["risk_tier"]) ?? "low",
                action: (rd.action as RoutingAction) ?? "human_escalate",
                reason_code: String(rd.reason_code ?? ""),
                explanation: String(rd.explanation ?? ""),
                requires_human_review: Boolean(rd.requires_human_review),
                calibrated_confidence: Number(rd.calibrated_confidence ?? 0),
                top1_top2_margin: Number(rd.top1_top2_margin ?? 0),
                uncertainty_signals: (rd.uncertainty_signals as TriageResponse["uncertainty_signals"]) ?? {
                  msp_uncertainty: 0,
                  margin_uncertainty: 0,
                  normalized_entropy: 0,
                  energy: 0,
                },
                top_k_candidates: (rd.top_k_candidates as TriageResponse["top_k_candidates"]) ?? [],
                policy_id: String(rd.policy_id ?? "POLICY-BALANCED-980"),
                policy_mode: (rd.policy_mode as TriageResponse["policy_mode"]) ?? "balanced",
                high_risk_protection_enabled: Boolean(rd.high_risk_protection_enabled),
                model_id: String(rd.model_id ?? "OE-CF-001"),
                temperature: Number(rd.temperature ?? 1.364035),
                latency_ms: typeof rd.latency_ms === "number" ? rd.latency_ms : null,
                effective_thresholds: (rd.effective_thresholds as Record<string, unknown>) ?? {},
                limitation_note: String(rd.limitation_note ?? ""),
                bridge_active: Boolean(rd.bridge_active),
                translated_from_script:
                  rd.translated_from_script === "devanagari" ? "devanagari" : null,
              };
              voiceReply = turnData.model_response;
              usedSource = "voice_turn";
              nextVoiceMeta = {
                inputTranscript: turnData.input_transcript,
                translatedEnglish: turnData.translated_english,
                bridgeStatus: turnData.bridge_status ?? "fallback_raw",
                modelResponse: turnData.model_response,
              };
            } else {
              usedSource = "triage_fallback";
              setVoiceTurnNotice(
                `Voice turn endpoint returned HTTP ${turnRes.status} — fell back to /api/v1/triage.`
              );
            }
          } catch {
            usedSource = "triage_fallback";
            setVoiceTurnNotice(
              "Voice turn endpoint unavailable — fell back to /api/v1/triage."
            );
          }
        }

        if (!res) {
          res = await apiClient.runTriage({ text: trimmed, persist_ticket: persistTicket });
        }

        const runKey = `${++triageRunSeqRef.current}:${res.ticket_id ?? res.text_sha256}`;
        const run = buildSessionRun(trimmed, res);
        setTurnRouteSource(usedSource);
        setVoiceTurnMeta(nextVoiceMeta);
        setActiveReadoutSource("live_triage");
        setInspectedQueueId(null);
        setResult(res);
        setActiveQuery(run.query);
        setSessionHistory((prev) => upsertSessionRuns(prev, run));
        setShowInspector(true);
        setActiveCriterion(res.action);
        setSelectedCand(res.top_k_candidates[0]?.intent ?? res.predicted_intent);
        textRef.current = "";
        setText("");
        clearTranscript();
        void loadLiveContext();
        onTriaged?.();
        if (autoSpeak || forceSpeak) {
          stopListening({ discardTrailing: true });
          if (voiceReply) {
            void speakText(voiceReply, tone, speechLang, runKey);
          } else {
            void speakResult(res, undefined, speechLang, runKey);
          }
        }
      } catch (err) {
        setError(formatTriageError(err));
      } finally {
        lastSentRef.current = "";
        setSubmitting(false);
      }
    },
    [
      persistTicket,
      loadLiveContext,
      onTriaged,
      autoSpeak,
      speakResult,
      speakText,
      stopSpeaking,
      stopListening,
      clearTranscript,
      speechLang,
      tone,
    ]
  );
  runTriageQueryRef.current = runTriageQuery;

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    if (isListening) {
      stopListening();
    }
    await runTriageQuery(text);
  }

  const thr = result?.effective_thresholds;
  const baseMinMsp = asNum(thr?.auto_min_msp, 0.92);
  const baseMinMargin = asNum(thr?.auto_min_margin, 0.85);
  const isHighRiskProtected =
    result?.risk_tier === "high" && Boolean(result.high_risk_protection_enabled);
  const minMsp = isHighRiskProtected
    ? asNum(thr?.high_risk_auto_min_msp, baseMinMsp)
    : baseMinMsp;
  const minMargin = isHighRiskProtected
    ? asNum(thr?.high_risk_auto_min_margin, baseMinMargin)
    : baseMinMargin;
  const energyThr = asNum(thr?.oos_energy_threshold, -4.3022);
  const energyVal = asNum(result?.uncertainty_signals?.energy, 0);
  const entropyVal = asNum(result?.uncertainty_signals?.normalized_entropy, 0);
  const energyBreached = result ? energyVal >= energyThr : false;
  const confMet = result ? result.calibrated_confidence >= minMsp : false;
  const marginMet = result ? result.top1_top2_margin >= minMargin : false;

  const criteria: StreamCriterion[] = useMemo(() => {
    const actions: { key: RoutingAction; label: string }[] = [
      { key: "auto_handle", label: "Auto-Handle" },
      { key: "clarify_with_top_k", label: "Clarify (Top-3)" },
      { key: "human_escalate", label: "Human Escalate" },
      { key: "suspected_oos_review", label: "Suspected OOS" },
    ];
    return actions.map((a) => ({
      key: a.key,
      label: a.label,
      value:
        result?.action === a.key
          ? `${(result.calibrated_confidence * 100).toFixed(0)}%`
          : overview
            ? String(overview.by_routing_action[a.key] ?? 0)
            : "—",
    }));
  }, [result, overview]);

  const streamItems: StreamItem[] = useMemo(() => {
    if (result) {
      return (result.top_k_candidates ?? []).map((cand, idx) => ({
        id: cand.intent,
        title: cand.intent,
        subtitle: cand.support_team,
        metric: `${(cand.probability * 100).toFixed(1)}%`,
        tone: idx === 0 ? ACTION_HEX[result.action] : "#94a3b8",
        tag: idx === 0 ? ACTION_TAG[result.action] : `RANK #${idx + 1}`,
      }));
    }
    const matching = recentTickets.filter((t) => t.routing_action === activeCriterion);
    const pool = matching.length > 0 ? matching : recentTickets;
    return pool.map((t) => ({
      id: t.ticket_id,
      title: t.final_intent ?? t.predicted_intent,
      subtitle: t.final_team ?? t.support_team,
      metric: `${(t.calibrated_confidence * 100).toFixed(1)}%`,
      tone: ACTION_HEX[t.routing_action],
      tag: ACTION_TAG[t.routing_action],
    }));
  }, [result, recentTickets, activeCriterion]);

  const handleStopVoice = useCallback(() => {
    stopSpeaking();
    stopListening({ discardTrailing: true });
  }, [stopSpeaking, stopListening]);

  const startVoiceCapture = useCallback(() => {
    lastSentRef.current = "";
    setVoiceTurnNotice(null);
    stopSpeaking();
    if (result !== null) {
      textRef.current = "";
      setText("");
      clearTranscript();
    }
    void toggleListening();
  }, [result, stopSpeaking, clearTranscript, toggleListening]);

  const handleVoiceToggle = useCallback(() => {
    if (isSpeaking) {
      stopSpeaking();
      return;
    }
    if (isListening) {
      const captured = stopListening();
      const decision = resolveVoiceStopDecision({
        capturedTranscript: captured || textRef.current,
        autoSubmitOnStop: voiceAutoSubmitRef.current,
        isSubmitting: submittingRef.current,
      });
      if (decision.shouldSubmit) {
        void runTriageQuery(decision.query, true);
      }
      return;
    }
    startVoiceCapture();
  }, [isSpeaking, isListening, stopSpeaking, stopListening, runTriageQuery, startVoiceCapture]);

  const handleOrbClick = handleVoiceToggle;

  const agentPhase: AgentPhase = isListening
    ? "listening"
    : submitting
      ? "triaging"
      : isSpeaking
        ? "speaking"
        : "idle";

  const activeAudioLevelRef = isSpeaking && !isListening ? speakingLevelRef : audioLevelRef;

  const agentBadgeLabel = muted
    ? "Muted"
    : playbackMode === "synthesizing"
      ? "Synthesizing…"
      : playbackMode === "elevenlabs"
        ? isSpeaking
          ? "ElevenLabs · Speaking"
          : "ElevenLabs Ready"
        : playbackMode === "browser_tts"
          ? isSpeaking
            ? "Browser Voice · Speaking"
            : "Browser Voice (Offline)"
          : playbackMode === "text_fallback"
            ? "Silent Text Fallback"
            : elevenLabsConfigured
              ? "ElevenLabs Ready"
              : "Browser Voice Ready";

  const runQueueTicket = useCallback(
    (item: LiveQueueItem) => {
      const mapped = queueItemToTriageResponse(
        item,
        health?.active_policy_id ?? "POLICY-BALANCED-980"
      );
      setInspectedQueueId(item.ticket_id);
      setActiveReadoutSource("queue_ticket");
      setVoiceTurnMeta(null);
      setActiveQuery("");
      setResult(mapped);
      setShowInspector(true);
      setActiveCriterion(mapped.action);
      setSelectedCand(item.predicted_intent);
      if (autoSpeak) {
        void speakResult(mapped);
      } else {
        syncReplyForResult(mapped);
      }
      if (item.status === "pending") {
        void liveQueue?.markProcessed(item.ticket_id);
      }
    },
    [autoSpeak, health?.active_policy_id, liveQueue, speakResult, syncReplyForResult]
  );

  const handleCriterion = useCallback((key: string) => {
    setActiveCriterion(key);
  }, []);

  const handleSelectCand = useCallback((id: string) => {
    setSelectedCand(id);
    setShowInspector(true);
  }, []);

  const handleQuickPrompt = useCallback(
    (promptText: string) => {
      setText(promptText);
      syncManualText(promptText);
    },
    [syncManualText]
  );

  const streamColor = result
    ? ACTION_HEX[result.action]
    : ACTION_HEX[activeCriterion as RoutingAction] ?? "#EFE3B8";
  const activeModel = result?.model_id ?? health?.model_id ?? "EXP-005";
  const activeCal =
    result?.calibration_ref ??
    health?.calibration_ref ??
    (activeModel === "OE-CF-001" ? "CAL-OE-CF-001" : "CAL-001");

  return (
    <div className="space-y-4">
      {error && <ErrorBanner message={error} />}

      {/* Compact Top Control Strip */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-[#24383D]/80 bg-[#081114]/82 px-3 py-2 backdrop-blur-md">
        <div className="flex flex-wrap items-center gap-2">
          <EvidenceBadge source="live_operational" />
          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 font-mono text-[10px] ${isSpeaking
              ? "border-[#6EE7B7]/50 bg-[#10302A]/80 text-[#6EE7B7]"
              : muted
                ? "border-[#24383D] bg-[#0B1619] text-slate-400"
                : playbackMode === "text_fallback"
                  ? "border-[#EFE3B8]/35 bg-[#EFE3B8]/10 text-[#EFE3B8]"
                  : "border-[#24383D] bg-[#0B1619] text-slate-300"
              }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${isSpeaking
                ? "animate-pulse bg-[#6EE7B7]"
                : muted
                  ? "bg-slate-500"
                  : elevenLabsConfigured
                    ? "bg-[#6EE7B7]"
                    : "bg-[#EFE3B8]"
                }`}
            />
            {agentBadgeLabel}
          </span>
          <span className="hidden font-mono text-[10px] text-slate-400 2xl:inline">
            Drag to pan · Ctrl+Scroll to zoom
          </span>
          {(submitting || result) && (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-200/20 bg-[#0B161A]/90 px-2.5 py-0.5 font-mono text-[10px] text-[#E5DCC5]">
              <span
                className={`h-1.5 w-1.5 rounded-full ${submitting ? "animate-pulse bg-[#E5DCC5]" : "bg-[#6EE7B7]"
                  }`}
              />
              {submitting
                ? `Routing via Gritzo (${speechLang})…`
                : result
                  ? `Routed to ${ACTION_TAG[result.action] ?? "ROUTED"} via ${turnRouteSource === "voice_turn"
                    ? "/api/voice/turn"
                    : turnRouteSource === "triage_fallback"
                      ? "/api/v1/triage · fallback"
                      : "/api/v1/triage"
                  } · ${typeof result.latency_ms === "number" ? `${result.latency_ms.toFixed(0)}ms` : "—"}`
                  : null}
            </span>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <div className="hidden items-center gap-3 font-mono text-[9.5px] text-slate-400 xl:flex">
            {(Object.keys(ACTION_HEX) as RoutingAction[]).map((a) => (
              <span key={a} className="flex items-center gap-1">
                <span className="h-1.5 w-1.5 rounded-full" style={{ backgroundColor: ACTION_HEX[a] }} />
                {ACTION_TAG[a]}
              </span>
            ))}
          </div>
          <div
            role="group"
            aria-label="Voice agent tone"
            className="flex items-center gap-0.5 rounded-full border border-[#24383D] bg-[#060E11] p-0.5"
          >
            {TONE_OPTIONS.map((opt) => (
              <button
                key={opt.key}
                type="button"
                onClick={() => {
                  setTone(opt.key);
                  updateSettings({ voiceAgentTone: opt.key });
                }}
                aria-pressed={tone === opt.key}
                className={`rounded-full px-2 py-0.5 font-mono text-[9.5px] transition ${tone === opt.key
                  ? "bg-[#EFE3B8]/18 text-[#FEF9E7] ring-1 ring-inset ring-[#EFE3B8]/40"
                  : "text-slate-400 hover:text-slate-200"
                  }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
          <button
            type="button"
            onClick={handleStopVoice}
            disabled={!isListening && !isSpeaking && playbackMode !== "synthesizing"}
            className={`${BTN_PILL_BASE} ${isListening || isSpeaking || playbackMode === "synthesizing"
              ? "border-rose-400/55 bg-rose-950/50 text-rose-200 hover:border-rose-300"
              : BTN_PILL_IDLE
              } disabled:cursor-not-allowed disabled:opacity-45`}
          >
            Stop Voice
          </button>
          <button
            type="button"
            onClick={() => {
              const next = !muted;
              setMuted(next);
              updateSettings({ voiceAgentMuted: next });
              if (next) stopSpeaking();
            }}
            aria-pressed={muted}
            className={`${BTN_PILL_BASE} ${muted ? BTN_PILL_IDLE : BTN_PILL_ACTIVE}`}
          >
            {muted ? "Muted" : "Voice On"}
          </button>
          <button
            type="button"
            onClick={() => setShowInspector((v) => !v)}
            aria-pressed={showInspector}
            className={`${BTN_PILL_BASE} ${showInspector ? BTN_PILL_ACTIVE : BTN_PILL_IDLE}`}
          >
            Inspector {showInspector ? "On" : "Off"}
          </button>
        </div>
      </div>

      {/* Centered, Zoomable, Smoothly Draggable Model Stream Canvas + Collapsible Inspector & Dock */}
      <div
        className={`grid w-full min-h-0 flex-1 grid-cols-1 items-stretch gap-3.5 ${showInspector
          ? "xl:grid-cols-[minmax(0,1fr)_390px] 2xl:grid-cols-[minmax(0,1fr)_420px]"
          : ""
          }`}
      >
        <div className="relative flex min-h-[640px] min-w-0 w-full flex-1 items-center justify-center overflow-hidden rounded-2xl border border-[#1E3136]/60 bg-[radial-gradient(ellipse_at_45%_50%,rgba(28,58,64,0.42)_0%,rgba(9,19,22,0.58)_55%,rgba(4,7,8,0.18)_92%)]">
          <ModelStreamCanvas
            coreLabel={
              activeReadoutSource === "queue_ticket"
                ? "QUEUE TICKET"
                : result
                  ? "LIVE TRIAGE"
                  : `${activeModel} + ${activeCal}`
            }
            coreSub={result ? result.policy_id : overview?.active_policy_id ?? "READY"}
            coreAction={result?.action ?? (activeCriterion as RoutingAction) ?? "idle"}
            coreConfidence={result?.calibrated_confidence ?? overview?.auto_routing_rate ?? null}
            streamColor={streamColor}
            criteria={criteria}
            activeKey={activeCriterion}
            onCriterion={handleCriterion}
            items={streamItems}
            selectedId={selectedCand}
            onSelect={handleSelectCand}
            emptyText="Submit a message in the dock to inspect live routing paths."
            audioLevelRef={activeAudioLevelRef}
            audioDataRef={audioDataRef}
            isListening={isListening}
            agentPhase={agentPhase}
            forceReducedMotion={settings.reduceOrbMotion}
            unifiedMonochrome
            onOrbClick={handleOrbClick}
          />
        </div>

        {/* Right Frosted Glass Inspector + Dark-Glass Prompt Dock */}
        <div className="flex min-h-0 flex-col gap-3">
          {showInspector && (
            <div className={`${GLASS} flex max-h-[calc(100dvh-236px)] min-h-0 flex-1 flex-col justify-between gap-3 overflow-y-auto p-4`}>
              {result ? (
                <>
                  <div>
                    <div className="mb-1.5 flex items-center justify-between gap-2">
                      <span
                        data-testid="inspector-readout-source"
                        className={`rounded-full border px-2 py-0.5 font-mono text-[9.5px] uppercase tracking-wider ${activeReadoutSource === "queue_ticket"
                          ? "border-[#EFE3B8]/50 bg-[#EFE3B8]/12 text-[#FEF9E7]"
                          : "border-[#24383D] bg-[#081114] text-slate-300"
                          }`}
                      >
                        {activeReadoutSource === "queue_ticket"
                          ? `Queue Ticket · ${formatShortTicketId(result.ticket_id ?? "")}`
                          : "Live Triage"}
                      </span>
                    </div>
                    <p className="font-mono text-[10px] uppercase tracking-wider text-amber-200/90">
                      {result.action === "suspected_oos_review" ||
                        (result.action === "human_escalate" && result.calibrated_confidence < 0.3)
                        ? "ABSTAINED · CLOSEST TAXONOMY MATCH (UNCONFIRMED)"
                        : result.support_team}
                    </p>
                    <h2 className="mt-1 font-mono text-lg font-semibold leading-snug text-slate-50">
                      {result.predicted_intent}
                    </h2>
                    <div className="mt-2 flex flex-wrap items-center gap-2">
                      <ActionBadge action={result.action} />
                      <RiskBadge risk={result.risk_tier} />
                      <StatusBadge status={result.status} />
                      <TranslatedBridgeBadge result={result} />
                    </div>
                  </div>

                    <div className="rounded-xl border border-[#24383D] bg-[#081114]/85 p-3.5">
                      <div className="flex items-center justify-between text-[11px] text-slate-300">
                        <span>Calibrated Confidence</span>
                        <span className="font-mono text-[10px] text-slate-400">
                          thr ≥ {(minMsp * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="mt-2 flex items-end justify-between gap-3">
                        <div>
                          <p
                            className={`font-mono text-3xl font-semibold tabular-nums leading-none ${confMet ? "text-emerald-300" : "text-amber-300"
                              }`}
                          >
                            {(result.calibrated_confidence * 100).toFixed(1)}%
                          </p>
                          <p className="mt-1 font-mono text-[10px] tabular-nums text-slate-400">
                            Δ {(result.top1_top2_margin * 100).toFixed(1)}% margin
                          </p>
                        </div>
                        <DotMatrixSparkline
                          value={result.calibrated_confidence}
                          color={ACTION_HEX[result.action]}
                        />
                      </div>
                    </div>

                    <div className="grid grid-cols-2 divide-x divide-y divide-[#1E3136] overflow-hidden rounded-xl border border-[#24383D] bg-[#081114]/75 font-mono tabular-nums">
                      <div className="p-3">
                        <p
                          className={`text-base font-semibold ${marginMet ? "text-emerald-300" : "text-amber-300"
                            }`}
                        >
                          {(result.top1_top2_margin * 100).toFixed(2)}%
                        </p>
                        <p className="mt-0.5 font-sans text-[10px] text-slate-400">
                          Margin (thr ≥ {(minMargin * 100).toFixed(1)}%)
                        </p>
                      </div>
                      <div className="p-3">
                        <p className="text-base font-semibold text-slate-100">
                          {entropyVal.toFixed(4)}
                        </p>
                        <p className="mt-0.5 font-sans text-[10px] text-slate-400">Calibrated Entropy</p>
                      </div>
                      <div className="p-3">
                        <p
                          className={`text-base font-semibold ${energyBreached ? "text-violet-300" : "text-emerald-300"
                            }`}
                        >
                          {energyVal.toFixed(3)}
                        </p>
                        <p className="mt-0.5 font-sans text-[10px] text-slate-400">
                          OOS Energy (&lt; {energyThr.toFixed(2)})
                        </p>
                      </div>
                      <div className="p-3">
                        <p className="text-base font-semibold text-slate-100">
                          {typeof result.latency_ms === "number" ? `${result.latency_ms} ms` : "—"}
                        </p>
                        <p className="mt-0.5 font-sans text-[10px] text-slate-400">Inference Latency</p>
                      </div>
                    </div>

                    <div className="space-y-2 border-t border-[#1E3136] pt-3">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <p className="font-mono text-[10px] uppercase tracking-wider text-[#E5DCC5]/90">
                          Routing Readout
                        </p>
                        <div className="flex items-center gap-1.5">
                          <button
                            type="button"
                            onClick={() =>
                              void handleCopy(result.ticket_id ?? result.text_sha256, "ticket")
                            }
                            className={`${SECONDARY_BTN} px-2 py-0.5 font-mono text-[9.5px]`}
                          >
                            {copiedId === "ticket"
                              ? "Copied ✓"
                              : result.ticket_id
                                ? "Copy Ticket"
                                : "Copy Hash"}
                          </button>
                          {result.ticket_id && onOpenQueue && (
                            <button
                              type="button"
                              onClick={onOpenQueue}
                              className="rounded-xl border border-[#EFE3B8]/40 bg-[#EFE3B8]/10 px-2 py-0.5 font-mono text-[9.5px] text-[#FEF9E7] transition hover:border-[#EFE3B8]/70"
                            >
                              View in Queue →
                            </button>
                          )}
                        </div>
                      </div>
                      <div className="space-y-1.5 rounded-xl border border-[#24383D] bg-[#081114]/88 p-3 text-[11px]">
                        {voiceTurnMeta && (
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="font-mono text-[9.5px] uppercase tracking-wider text-slate-400">
                              Translated English:
                            </span>
                            <span className="text-slate-100">
                              {voiceTurnMeta.translatedEnglish ??
                                (voiceTurnMeta.bridgeStatus === "degraded_offline"
                                  ? "Unavailable (degraded_offline)"
                                  : "Direct English (no translation)")}
                            </span>
                            <span
                              className={`rounded border px-1.5 py-0.5 font-mono text-[9px] ${voiceTurnMeta.bridgeStatus === "ok"
                                ? "border-emerald-400/35 bg-emerald-950/40 text-emerald-300"
                                : voiceTurnMeta.bridgeStatus === "degraded_offline"
                                  ? "border-amber-400/35 bg-amber-950/40 text-amber-200"
                                  : "border-[#24383D] bg-[#040708] text-slate-400"
                                }`}
                            >
                              bridge: {voiceTurnMeta.bridgeStatus}
                            </span>
                          </div>
                        )}
                        <div>
                          <span className="font-mono text-[9.5px] uppercase tracking-wider text-slate-400">
                            Predicted Intent:{" "}
                          </span>
                          <span className="font-mono text-slate-100">
                            {result.predicted_intent} (
                            {(result.calibrated_confidence * 100).toFixed(1)}%)
                          </span>
                          <span className="ml-1.5 font-mono text-[9.5px] text-slate-400">
                            · {activeModel} + {activeCal} (T = {asNum(result.temperature, 1.364035).toFixed(6)})
                          </span>
                        </div>
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="font-mono text-[9.5px] uppercase tracking-wider text-slate-400">
                            Routing Target:
                          </span>
                          <span className="rounded border border-slate-200/20 bg-slate-200/[0.06] px-1.5 py-0.5 font-mono text-[9.5px] font-semibold text-[#E5DCC5]">
                            {ACTION_TAG[result.action]}
                          </span>
                          <span className="font-mono text-[10px] text-slate-300">
                            → {result.support_team}
                          </span>
                          <span className="rounded border border-[#24383D] bg-[#040708] px-1.5 py-0.5 font-mono text-[9px] text-slate-400">
                            {turnRouteSource === "voice_turn"
                              ? "/api/voice/turn"
                              : turnRouteSource === "triage_fallback"
                                ? "/api/v1/triage (fallback)"
                                : "/api/v1/triage"}
                          </span>
                        </div>
                        {(voiceTurnMeta?.modelResponse || lastSpokenText) && (
                          <div className="border-t border-[#1E3136] pt-1.5">
                            <span className="font-mono text-[9.5px] uppercase tracking-wider text-slate-400">
                              Model Response:{" "}
                            </span>
                            <span className="text-slate-200">
                              {voiceTurnMeta?.modelResponse ?? lastSpokenText}
                            </span>
                          </div>
                        )}
                      </div>
                    </div>

                    <DatasetExplainer
                      intentName={result.predicted_intent}
                      modelId={activeModel}
                      calibrationRef={activeCal}
                      temperature={result.temperature}
                      onQuickPrompt={handleQuickPrompt}
                    />
                  </>
                  ) : (
                  <div className="flex flex-1 flex-col justify-between gap-4">
                    <div>
                      <p className="font-mono text-[10px] uppercase tracking-wider text-[#E5DCC5]/90">
                        LIVE SESSION TELEMETRY
                      </p>
                      <h2 className="mt-1 text-lg font-semibold text-slate-50">
                        Ready for Live Triage
                      </h2>
                      <p className="mt-1 text-xs leading-relaxed text-slate-400">
                        Showing live PostgreSQL routing counts until you classify a new message below.
                      </p>
                    </div>

                    <div className="rounded-xl border border-[#24383D] bg-[#081114]/85 p-3.5">
                      <div className="flex items-center justify-between text-[11px] text-slate-300">
                        <span>Auto-Routing Rate</span>
                        <span className="font-mono text-[10px] text-slate-400">
                          {overview?.active_policy_id ?? "—"}
                        </span>
                      </div>
                      <div className="mt-2 flex items-end justify-between gap-3">
                        <p className="font-mono text-3xl font-semibold tabular-nums leading-none text-slate-50">
                          {overview?.auto_routing_rate != null
                            ? `${(overview.auto_routing_rate * 100).toFixed(1)}%`
                            : "—"}
                        </p>
                        <DotMatrixSparkline
                          value={overview?.auto_routing_rate ?? 0.25}
                          color={ACTION_HEX[activeCriterion as RoutingAction] ?? "#6EE7B7"}
                        />
                      </div>
                    </div>

                    <div className="grid grid-cols-2 divide-x divide-y divide-[#1E3136] overflow-hidden rounded-xl border border-[#24383D] bg-[#081114]/75 font-mono tabular-nums">
                      <div className="p-3">
                        <p className="text-base font-semibold text-slate-100">
                          {overview?.total_tickets ?? 0}
                        </p>
                        <p className="mt-0.5 font-sans text-[10px] text-slate-400">Total Tickets</p>
                      </div>
                      <div className="p-3">
                        <p className="text-base font-semibold text-amber-200">
                          {overview?.pending_human_reviews ?? 0}
                        </p>
                        <p className="mt-0.5 font-sans text-[10px] text-slate-400">Pending Reviews</p>
                      </div>
                      <div className="p-3">
                        <p className="text-base font-semibold text-slate-100">
                          {overview?.latency_ms.p50_ms ?? "—"} ms
                        </p>
                        <p className="mt-0.5 font-sans text-[10px] text-slate-400">Latency p50</p>
                      </div>
                      <div className="p-3">
                        <p className="text-base font-semibold text-emerald-300">
                          {overview?.high_risk_protection_enabled ? "max(p,o)" : "Preset"}
                        </p>
                        <p className="mt-0.5 font-sans text-[10px] text-slate-400">High-Risk Guard</p>
                      </div>
                    </div>

                    <p className="text-[10px] text-slate-500">
                      Pick a preset chip below or enter a custom banking query to run real offline{" "}
                      {activeModel} + {activeCal} inference.
                    </p>

                    <DatasetExplainer
                      modelId={activeModel}
                      calibrationRef={activeCal}
                      temperature={activeModel === "OE-CF-001" ? 1.364035 : 1.254235}
                      onQuickPrompt={handleQuickPrompt}
                    />
                  </div>
              )}
                </div>
          )}

              {/* Dark Obsidian Glass Prompt & Voice Dock */}
              <form
                onSubmit={(e) => void handleSubmit(e)}
                className="rounded-2xl border border-[#304A50]/75 bg-gradient-to-b from-[#13262B]/94 to-[#081214]/96 p-2.5 shadow-[0_18px_48px_rgba(0,0,0,0.55)] backdrop-blur-md"
              >
                <div className={INPUT_BAR_DARK}>
                  <input
                    type="text"
                    value={text}
                    onChange={(e) => {
                      const next = e.target.value;
                      setText(next);
                      syncManualText(next);
                    }}
                    placeholder={isListening ? "Listening… speak your banking query" : "Classify a customer message…"}
                    maxLength={2000}
                    className="min-w-0 flex-1 bg-transparent py-1 text-xs font-medium text-slate-100 placeholder-slate-500 focus:outline-none"
                  />
                  {(text.length > 0 || interimText.length > 0) && (
                    <button
                      type="button"
                      onClick={() => {
                        setText("");
                        clearTranscript();
                      }}
                      aria-label="Clear message"
                      title="Clear text"
                      className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full border border-[#24383D] bg-[#0B1619] text-slate-400 transition-colors hover:border-[#EFE3B8]/45 hover:text-[#EFE3B8]"
                    >
                      ×
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={handleVoiceToggle}
                    aria-label={isListening ? "Stop voice input" : "Start voice input"}
                    aria-pressed={isListening}
                    title={
                      isListening
                        ? "Stop voice input (STT)"
                        : sttSupported
                          ? "Start voice input (STT)"
                          : "Start microphone reactivity (STT unavailable in this browser)"
                    }
                    className={`relative flex h-8 w-8 shrink-0 items-center justify-center rounded-full border transition-colors ${isListening
                      ? "border-rose-400/70 bg-gradient-to-br from-[#5B1F2E] to-[#361B2A] text-rose-100 shadow-[0_0_16px_rgba(244,63,94,0.38)] ring-1 ring-[#6EE7B7]/60"
                      : "border-[#2D4A52] bg-gradient-to-br from-[#102227] to-[#0A1619] text-[#6EE7B7] hover:border-[#EFE3B8]/55 hover:text-[#EFE3B8]"
                      }`}
                  >
                    {isListening && (
                      <span
                        aria-hidden="true"
                        className="pointer-events-none absolute inset-0 animate-ping rounded-full bg-rose-400/30 motion-reduce:hidden"
                      />
                    )}
                    <svg
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="2"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      className="relative h-3.5 w-3.5"
                    >
                      <path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z" />
                      <path d="M19 10v2a7 7 0 0 1-14 0v-2" />
                      <line x1="12" x2="12" y1="19" y2="22" />
                    </svg>
                  </button>
                  <button
                    type="submit"
                    disabled={submitting || !text.trim()}
                    aria-label="Classify and route message"
                    className={`${BTN_ACCENT} flex h-8 w-8 shrink-0 items-center justify-center rounded-full text-xs`}
                  >
                    {submitting ? "…" : "➤"}
                  </button>
                </div>
                {(isListening || voiceError || error) && (
                  <div className="mt-2 space-y-1 px-1">
                    {isListening && (
                      <div className="flex items-center justify-between gap-2 rounded-lg border border-[#6EE7B7]/30 bg-[#0A1F1C]/80 px-2.5 py-1 text-[10px] text-[#6EE7B7]">
                        <span className="flex min-w-0 items-center gap-1.5">
                          <span className="h-1.5 w-1.5 shrink-0 animate-pulse rounded-full bg-rose-400 motion-reduce:animate-none" />
                          <span className="shrink-0 font-mono font-semibold text-[#6EE7B7]">
                            STT LIVE
                          </span>
                          <span
                            className={`shrink-0 rounded-full border px-1.5 py-0.5 font-mono text-[9px] ${micSignalStatus === "silent"
                              ? "border-amber-400/40 bg-amber-950/40 text-amber-200"
                              : "border-emerald-400/35 bg-emerald-950/40 text-emerald-300"
                              }`}
                          >
                            {micSignalStatus === "silent"
                              ? "Low / No Mic Signal — check input device"
                              : "Mic Active"}
                          </span>
                          <span className="truncate text-slate-300">
                            {interimText || "Listening — speak your banking query…"}
                          </span>
                        </span>
                        <div className="flex shrink-0 items-center gap-2">
                          {(text.length > 0 || interimText.length > 0) && (
                            <button
                              type="button"
                              onClick={() => {
                                lastSentRef.current = "";
                                setText("");
                                clearTranscript();
                              }}
                              className="font-mono text-[10px] font-medium text-slate-300 hover:text-[#EFE3B8]"
                            >
                              Clear
                            </button>
                          )}
                          <button
                            type="button"
                            onClick={() => stopListening()}
                            className="font-mono text-[10px] font-medium text-rose-300 hover:text-rose-200"
                          >
                            Stop
                          </button>
                        </div>
                      </div>
                    )}
                    {error && (
                      <div className="flex items-center justify-between gap-2 rounded-lg border border-rose-500/40 bg-rose-950/40 px-2.5 py-1 text-[10px] text-rose-200">
                        <span className="min-w-0 break-words">{error}</span>
                        <button
                          type="button"
                          onClick={() => setError(null)}
                          className="shrink-0 font-mono text-[9.5px] text-rose-100 underline hover:text-white"
                        >
                          Dismiss
                        </button>
                      </div>
                    )}
                    {voiceTurnNotice && (
                      <p className="rounded-lg border border-amber-500/30 bg-amber-950/30 px-2.5 py-1 text-[10px] text-amber-200">
                        {voiceTurnNotice}
                      </p>
                    )}
                    {voiceError && (
                      <p className="rounded-lg border border-amber-500/30 bg-amber-950/30 px-2.5 py-1 text-[10px] text-amber-200">
                        {voiceError}
                      </p>
                    )}
                  </div>
                )}
                <div className="mt-2 flex flex-wrap items-center justify-between gap-1.5 px-1">
                  <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                    <select
                      aria-label="Speech recognition language"
                      value={speechLang}
                      onChange={(e) => {
                        const nextLang = e.target.value as SpeechLangOption;
                        setSpeechLang(nextLang);
                        updateSettings({ speechLang: nextLang });
                        if (isListening) {
                          stopListening();
                          window.setTimeout(() => void toggleListening(), 80);
                        }
                      }}
                      className="rounded-lg border border-[#24383D] bg-[#081114] px-2 py-0.5 font-mono text-[10px] text-slate-200 focus:border-[#EFE3B8]/50 focus:outline-none"
                    >
                      <option value="hi-IN">hi-IN · हिंदी</option>
                      <option value="mr-IN">mr-IN · मराठी</option>
                      <option value="en-IN">en-IN</option>
                      <option value="en-US">en-US</option>
                      <option value="en-GB">en-GB</option>
                    </select>
                    {audioDevices.length > 0 && (
                      <select
                        aria-label="Microphone input device"
                        value={selectedDeviceId}
                        onChange={(e) => {
                          const nextId = e.target.value;
                          setSelectedDeviceId(nextId);
                          updateSettings({ preferredMicDeviceId: nextId });
                          if (isListening) {
                            stopListening();
                            window.setTimeout(() => void toggleListening(), 80);
                          }
                        }}
                        className="max-w-[200px] truncate rounded-lg border border-[#24383D] bg-[#081114] px-2 py-0.5 font-mono text-[10px] text-slate-200 focus:border-[#EFE3B8]/50 focus:outline-none"
                      >
                        <option value="">Default Mic</option>
                        {audioDevices.map((d) => (
                          <option key={d.deviceId} value={d.deviceId}>
                            {d.label}
                          </option>
                        ))}
                      </select>
                    )}
                    {availableVoices.length > 0 && (
                      <select
                        aria-label="Agent voice output"
                        value={preferredVoiceName}
                        onChange={(e) => {
                          const nextVoice = e.target.value;
                          setPreferredVoiceName(nextVoice);
                          updateSettings({ preferredVoiceName: nextVoice });
                        }}
                        className="max-w-[190px] truncate rounded-lg border border-[#24383D] bg-[#081114] px-2 py-0.5 font-mono text-[10px] text-slate-200 focus:border-[#EFE3B8]/50 focus:outline-none"
                      >
                        <option value="">Auto (Female Voice)</option>
                        {(availableVoices.some((v) => v.lang.toLowerCase().startsWith("en"))
                          ? availableVoices.filter((v) => v.lang.toLowerCase().startsWith("en"))
                          : availableVoices
                        ).map((v) => (
                          <option key={v.voiceURI} value={v.voiceURI}>
                            {v.name} ({v.lang})
                          </option>
                        ))}
                      </select>
                    )}
                  </div>
                  <span className="font-mono text-[9.5px] text-slate-500">
                    3-alt banking scoring
                  </span>
                </div>
                <div className="mt-2 flex flex-wrap items-center justify-between gap-1.5 px-1">
                  <div className="flex flex-wrap gap-1">
                    {SYNTHETIC_SAMPLES.map((s) => (
                      <button
                        key={s.label}
                        type="button"
                        onClick={() => {
                          setText(s.text);
                          syncManualText(s.text);
                        }}
                        className={`${SECONDARY_BTN} px-2 py-0.5 text-[10px]`}
                      >
                        {s.label}
                      </button>
                    ))}
                  </div>
                  <label className="flex cursor-pointer items-center gap-1 text-[10px] text-slate-400">
                    <input
                      type="checkbox"
                      checked={persistTicket}
                      onChange={(e) => setPersistTicket(e.target.checked)}
                      className="h-3 w-3 rounded border-[#24383D] bg-[#040708] accent-[#EFE3B8]"
                    />
                    Log PG
                  </label>
                </div>
                {/* Inference Latency & Offline/Redacted Privacy Receipt */}
                {result && (
                  <div className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-[#1E3136] px-1 pt-1.5 font-mono text-[9.5px] tabular-nums text-slate-400">
                    <span>
                      Latency:{" "}
                      <span className="text-emerald-300">
                        {result.latency_ms !== null ? `${result.latency_ms} ms` : "—"}
                      </span>{" "}
                      · offline inference
                    </span>
                    <span>
                      Privacy:{" "}
                      <span className="text-[#EFE3B8]/90">
                        {result.raw_text_stored ? "redacted" : "raw unstored"}
                      </span>
                    </span>
                  </div>
                )}
              </form>
            </div>
      </div>

        {/* Grounded Voice Agent Reply Card */}
        {lastSpokenText && (
          <div className={`${GLASS} p-4`}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[#EFE3B8]">
                  Gritzo Voice Agent Reply
                </h3>
                <span className="rounded-full border border-[#24383D] bg-[#081114] px-2 py-0.5 font-mono text-[9.5px] text-slate-300">
                  {playbackMode === "elevenlabs"
                    ? "ElevenLabs Audio"
                    : playbackMode === "browser_tts"
                      ? "Browser Voice (Offline)"
                      : playbackMode === "muted"
                        ? "Muted"
                        : playbackMode === "synthesizing"
                          ? "Synthesizing…"
                          : "Silent Text Fallback"}
                </span>
              </div>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => void replayLast(speechLang)}
                  disabled={muted}
                  className={`${BTN_SECONDARY} px-2.5 py-1 text-[10.5px]`}
                >
                  Replay
                </button>
                <button
                  type="button"
                  onClick={stopSpeaking}
                  disabled={!isSpeaking && playbackMode !== "synthesizing"}
                  className={`${BTN_SECONDARY} px-2.5 py-1 text-[10.5px]`}
                >
                  Stop
                </button>
              </div>
            </div>
            {voiceTurnMeta ? (
              <div className="mt-2.5 grid grid-cols-1 gap-2 md:grid-cols-3">
                <div className="rounded-xl border border-[#1E3136] bg-[#081114]/82 px-3 py-2">
                  <p className="font-mono text-[9px] uppercase tracking-wider text-slate-400">
                    1. Spoken Transcript
                  </p>
                  <p className="mt-1 text-xs text-slate-100">{voiceTurnMeta.inputTranscript}</p>
                </div>
                <div className="rounded-xl border border-[#1E3136] bg-[#081114]/82 px-3 py-2">
                  <p className="font-mono text-[9px] uppercase tracking-wider text-slate-400">
                    2. Translated English
                  </p>
                  <p className="mt-1 text-xs text-slate-200">
                    {voiceTurnMeta.translatedEnglish ?? "Direct English (no translation needed)"}
                  </p>
                </div>
                <div className="rounded-xl border border-[#1E3136] bg-[#081114]/82 px-3 py-2">
                  <p className="font-mono text-[9px] uppercase tracking-wider text-[#E5DCC5]">
                    3. Gritzo Model Response
                  </p>
                  <p className="mt-1 text-xs text-slate-100">{voiceTurnMeta.modelResponse}</p>
                </div>
              </div>
            ) : (
              <p className="mt-2 text-xs leading-relaxed text-slate-200">{lastSpokenText}</p>
            )}
            {agentNotice && (
              <p className="mt-1.5 font-mono text-[10px] text-amber-200/85">{agentNotice}</p>
            )}
          </div>
        )}

        {/* Recent Session Query Pill Strip */}
        {sessionHistory.length > 0 && (
          <div className={`${GLASS} flex flex-wrap items-center gap-2 px-4 py-2.5`}>
            <span className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
              Session Runs:
            </span>
            {sessionHistory.map((item) => {
              const run = item.response;
              const isActive = result?.text_sha256 === run.text_sha256;
              return (
                <button
                  key={run.text_sha256}
                  type="button"
                  onClick={() => {
                    setActiveReadoutSource("live_triage");
                    setInspectedQueueId(null);
                    setResult(run);
                    setActiveQuery(item.query);
                    setActiveCriterion(run.action);
                    setSelectedCand(run.top_k_candidates[0]?.intent ?? run.predicted_intent);
                    syncReplyForResult(run);
                  }}
                  className={`flex items-center gap-1.5 rounded-xl border px-2.5 py-1 font-mono text-[10px] transition ${isActive
                    ? "border-[#EFE3B8]/55 bg-[#EFE3B8]/12 text-[#FEF9E7]"
                    : "border-[#24383D] bg-[#081114]/80 text-slate-300 hover:border-[#365258]"
                    }`}
                >
                  <span
                    className="h-1.5 w-1.5 rounded-full"
                    style={{ backgroundColor: ACTION_HEX[run.action] }}
                  />
                  <span>{run.predicted_intent}</span>
                  {isDevanagariTranslated(run) && (
                    <span className="rounded bg-sky-500/15 px-1 py-0.5 text-[8.5px] text-sky-200">
                      HI/MR→EN
                    </span>
                  )}
                  <span className="tabular-nums text-slate-400">
                    {(run.calibrated_confidence * 100).toFixed(0)}%
                  </span>
                </button>
              );
            })}
          </div>
        )}

        {/* Incoming Live Customer Queue (SSE + 2s polling fallback) */}
        {liveQueue && (
          <section
            data-testid="incoming-customer-queue"
            className={`${GLASS} px-4 py-3`}
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono text-[10px] uppercase tracking-wider text-slate-300">
                  Incoming Customer Queue
                </span>
                <span
                  data-testid="live-queue-pending-count"
                  className="rounded-full border border-[#EFE3B8]/40 bg-[#EFE3B8]/12 px-2 py-0.5 font-mono text-[10px] font-semibold tabular-nums text-[#FEF9E7]"
                >
                  {liveQueue.pendingCount} pending
                </span>
                <span className="inline-flex items-center gap-1.5 rounded-full border border-[#1E3136] bg-[#081114]/80 px-2 py-0.5 font-mono text-[10px] text-slate-400">
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${
                      liveQueue.connected ? "bg-emerald-400" : "bg-amber-300"
                    }`}
                  />
                  {liveQueue.connected ? "SSE Live" : "Polling 2s"}
                </span>
              </div>
              <button
                type="button"
                onClick={() => void liveQueue.refresh()}
                className="rounded-lg border border-[#24383D] bg-[#081114]/80 px-2.5 py-1 font-mono text-[10px] text-slate-300 hover:border-[#EFE3B8]/40 hover:text-[#FEF9E7]"
              >
                Sync
              </button>
            </div>

            {liveQueue.error && (
              <p className="mt-2 font-mono text-[10px] text-amber-200">
                {liveQueue.error}
              </p>
            )}

            {liveQueue.items.length === 0 ? (
              <p className="mt-2 font-mono text-[11px] text-slate-500">
                No live customer portal submissions yet. Submit from /customer to stream here in real time.
              </p>
            ) : (
              <div className="mt-2.5 space-y-1.5">
                {liveQueue.items.slice(0, 8).map((item) => {
                  const selected = inspectedQueueId === item.ticket_id;
                  const statusMeta = QUEUE_STATUS_META[item.status];
                  return (
                    <div
                      key={item.ticket_id}
                      className={`flex flex-wrap items-center justify-between gap-2 rounded-xl border px-3 py-2 transition ${
                        selected
                          ? "border-[#EFE3B8]/55 bg-[#112227]/95"
                          : "border-[#1E3136] bg-[#081215]/85 hover:border-[#304A50]"
                      }`}
                    >
                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="font-mono text-[11px] font-semibold text-[#EFE3B8]">
                            {formatShortTicketId(item.ticket_id)}
                          </span>
                          <span className="rounded bg-[#122227] px-1.5 py-0.5 font-mono text-[9.5px] text-slate-300">
                            {formatLangPill(item.source_lang)}
                          </span>
                          <span className="truncate text-xs font-medium text-slate-100">
                            {formatHumanIntent(item.predicted_intent)}
                          </span>
                          <span className="font-mono text-[10px] text-slate-400">
                            {formatRelativeAge(item.created_at)}
                          </span>
                          <span className="rounded border border-[#24383D] px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                            {formatLanePill(item.routing_lane)}
                          </span>
                          <span className="font-mono text-[10px] tabular-nums text-slate-400">
                            {(item.confidence * 100).toFixed(1)}%
                          </span>
                        </div>
                      </div>
                      <div className="flex items-center gap-2">
                        <span
                          className={`shrink-0 rounded-full border px-2 py-0.5 font-mono text-[9.5px] font-medium ${statusMeta.badgeClass}`}
                        >
                          {statusMeta.label}
                        </span>
                        <button
                          type="button"
                          disabled={liveQueue.processingId === item.ticket_id}
                          onClick={() => runQueueTicket(item)}
                          className="rounded-lg border border-[#EFE3B8]/45 bg-[#EFE3B8]/12 px-3 py-1 font-mono text-[10px] font-medium text-[#FEF9E7] transition hover:border-[#EFE3B8]/75 hover:bg-[#EFE3B8]/20 disabled:opacity-45"
                        >
                          {liveQueue.processingId === item.ticket_id ? "Running..." : "Run"}
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </section>
        )}

        {/* Compact Threshold & Policy Match Strip */}
        {result && (
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <div className={`${GLASS} px-4 py-3 font-mono tabular-nums`}>
              <p className="font-sans text-[10px] uppercase tracking-wider text-slate-400">
                Conf vs Cutoff
              </p>
              <p className={`mt-1 text-sm font-semibold ${confMet ? "text-emerald-300" : "text-amber-300"}`}>
                {(result.calibrated_confidence * 100).toFixed(1)}% / {(minMsp * 100).toFixed(1)}%
              </p>
            </div>
            <div className={`${GLASS} px-4 py-3 font-mono tabular-nums`}>
              <p className="font-sans text-[10px] uppercase tracking-wider text-slate-400">
                Margin vs Cutoff
              </p>
              <p className={`mt-1 text-sm font-semibold ${marginMet ? "text-emerald-300" : "text-amber-300"}`}>
                {(result.top1_top2_margin * 100).toFixed(1)}% / {(minMargin * 100).toFixed(1)}%
              </p>
            </div>
            <div className={`${GLASS} px-4 py-3 font-mono tabular-nums`}>
              <p className="font-sans text-[10px] uppercase tracking-wider text-slate-400">
                OOS Energy vs q98
              </p>
              <p className={`mt-1 text-sm font-semibold ${energyBreached ? "text-violet-300" : "text-emerald-300"}`}>
                {energyVal.toFixed(2)} / {energyThr.toFixed(2)}
              </p>
            </div>
            <div className={`${GLASS} px-4 py-3 font-mono`}>
              <p className="font-sans text-[10px] uppercase tracking-wider text-slate-400">
                High-Risk Guard
              </p>
              <p className="mt-1 text-sm font-semibold text-[#EFE3B8]">
                {result.high_risk_protection_enabled ? "max(preset, override)" : "Standard preset"}
              </p>
            </div>
          </div>
        )}

        {/* Top-3 Candidate Intents Row with Probability Bars & Margin Deltas */}
        {result && (
          <div className={`${GLASS} p-4`}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-[11px] font-semibold uppercase tracking-wider text-slate-300">
                Top-3 Candidate Intents
              </h3>
              {(result.action === "suspected_oos_review" ||
                result.action === "clarify_with_top_k" ||
                result.action === "human_escalate") && (
                  <span className="rounded-full border border-[#EFE3B8]/35 bg-[#EFE3B8]/10 px-2.5 py-0.5 font-mono text-[10px] text-[#EFE3B8]">
                    Unconfirmed candidates (
                    {result.action === "suspected_oos_review"
                      ? "OOS guard"
                      : result.action === "human_escalate"
                        ? "Escalated"
                        : "Clarify"}
                    )
                  </span>
                )}
            </div>
            <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-3">
              {(result.top_k_candidates ?? []).map((cand, idx) => {
                const topProb = result.top_k_candidates[0]?.probability ?? cand.probability;
                const delta = (cand.probability - topProb) * 100;
                return (
                  <div
                    key={cand.intent}
                    className="rounded-xl border border-[#24383D] bg-[#081114]/80 p-3.5"
                  >
                    <div className="flex items-center justify-between text-[11px] text-slate-400">
                      <span className="font-mono">
                        Rank #{idx + 1}
                        {idx > 0 && (
                          <span className="ml-1.5 text-[10px] text-slate-500">
                            (Δ {delta.toFixed(1)} pp)
                          </span>
                        )}
                      </span>
                      <span className="font-mono font-semibold tabular-nums text-slate-100">
                        {(cand.probability * 100).toFixed(2)}%
                      </span>
                    </div>
                    <p className="mt-1.5 truncate font-mono text-xs font-medium text-slate-100">
                      {cand.intent}
                    </p>
                    <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-[#0D191D]">
                      <div
                        className={`h-full rounded-full ${idx === 0
                          ? "bg-gradient-to-r from-[#2F6F63] to-[#6EE7B7]"
                          : "bg-gradient-to-r from-[#23454C] to-[#8FB8BE]"
                          }`}
                        style={{ width: `${Math.max(2, cand.probability * 100)}%` }}
                      />
                    </div>
                    <div className="mt-2.5 flex items-center justify-between gap-2">
                      <span className="truncate rounded-md border border-[#24383D] bg-[#0D191D] px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                        {cand.support_team}
                      </span>
                      <RiskBadge risk={cand.risk_tier} />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {/* Collapsible Pipeline / Decision Trace + Request ID */}
        {result && (
          <div className={`${GLASS} px-4 py-3`}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 font-mono text-[11px] text-slate-300">
                <span className="uppercase tracking-wider text-slate-400">Pipeline & Decision Trace</span>
                <span className="rounded-md border border-[#24383D] bg-[#081114] px-2 py-0.5 text-[10px] text-[#8FB8BE]">
                  {result.ticket_id ?? "ephemeral"}
                </span>
              </div>
              <button
                type="button"
                onClick={() => setTraceOpen((v) => !v)}
                className={`${BTN_SECONDARY} px-2.5 py-1 text-[11px]`}
              >
                {traceOpen ? "Hide Trace" : "Show Trace"}
              </button>
            </div>
            {traceOpen && (
              <div className="mt-3 grid grid-cols-1 gap-2 border-t border-[#24383D] pt-3 font-mono text-[11px] text-slate-300 md:grid-cols-2">
                <div>
                  <span className="text-slate-500">Request / Ticket ID: </span>
                  <span className="text-slate-100">{result.ticket_id ?? "ephemeral (not persisted)"}</span>
                </div>
                <div>
                  <span className="text-slate-500">Model & Calibration: </span>
                  <span className="text-slate-100">
                    {result.model_id} · T={result.temperature.toFixed(6)}
                  </span>
                </div>
                <div>
                  <span className="text-slate-500">Policy & Reason: </span>
                  <span className="text-[#EFE3B8]">
                    {result.policy_id} · {result.reason_code}
                  </span>
                </div>
                <div>
                  <span className="text-slate-500">Privacy & Latency: </span>
                  <span className="text-slate-100">
                    raw_text_stored={String(result.raw_text_stored)} ·{" "}
                    {result.latency_ms != null ? `${result.latency_ms.toFixed(2)} ms` : "n/a"} · sha256:
                    {result.text_sha256.slice(0, 12)}…
                  </span>
                </div>
                <div className="md:col-span-2">
                  <span className="text-slate-500">Explanation: </span>
                  <span className="font-sans text-slate-200">{result.explanation}</span>
                </div>
                <div className="md:col-span-2">
                  <span className="text-slate-500">Limitation Note: </span>
                  <span className="font-sans text-slate-400">{result.limitation_note}</span>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
      );
}
