import {
  type FormEvent,
  type KeyboardEvent,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";
import type { RoutingAction } from "../api/types";
import { useVoiceAgent } from "../hooks/useVoiceAgent";
import { useVoiceTriage } from "../hooks/useVoiceTriage";
import {
  type AgentPhase,
  ParticleSphereCore,
} from "../components/canvas/ParticleSphereCore";
import {
  CUSTOMER_LANGUAGE_OPTIONS,
  CUSTOMER_QUICK_PROMPTS,
  type CustomerChatMessage,
  type CustomerConfirmation,
  type CustomerLanguageCode,
  createInitialGreetingMessage,
  getCustomerLanguageOption,
  shouldAutoSubmitCustomerStt,
  submitCustomerQuery,
} from "./customerPortalState";

export interface CustomerPortalPageProps {
  onSwitchToAdmin?: () => void;
  initialConfirmation?: CustomerConfirmation | null;
  initialMessages?: CustomerChatMessage[];
}

function buildSeedMessages(
  initialConfirmation: CustomerConfirmation | null | undefined,
  initialMessages: CustomerChatMessage[] | undefined
): CustomerChatMessage[] {
  if (initialMessages && initialMessages.length > 0) {
    return initialMessages;
  }
  const base: CustomerChatMessage[] = [createInitialGreetingMessage()];
  if (initialConfirmation) {
    base.push({
      id: `assistant-${initialConfirmation.ticketId ?? "initial"}`,
      role: "assistant",
      text: initialConfirmation.replyMessage,
      translatedEnglish: initialConfirmation.translatedEnglish,
    });
  }
  return base;
}

export function CustomerPortalPage({
  onSwitchToAdmin,
  initialConfirmation = null,
  initialMessages,
}: CustomerPortalPageProps) {
  const [language, setLanguage] = useState<CustomerLanguageCode>("en-IN");
  const [queryText, setQueryText] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [orbAction, setOrbAction] = useState<RoutingAction | "idle">(
    initialConfirmation?.action ?? "idle"
  );
  const [error, setError] = useState<string | null>(null);
  const [messages, setMessages] = useState<CustomerChatMessage[]>(() =>
    buildSeedMessages(initialConfirmation, initialMessages)
  );
  const threadEndRef = useRef<HTMLDivElement | null>(null);
  const textRef = useRef(queryText);
  textRef.current = queryText;
  const submittingRef = useRef(submitting);
  submittingRef.current = submitting;
  const lastSentRef = useRef("");
  const stopListeningRef = useRef<(opts?: { discardTrailing?: boolean }) => string>(
    () => ""
  );
  const sendMessageRef = useRef<
    (rawText: string, langOverride?: CustomerLanguageCode) => Promise<void>
  >(async () => {});

  const {
    isSpeaking,
    speakingLevelRef,
    speakText,
    stopSpeaking,
  } = useVoiceAgent({
    onSpeechStart: () => {
      stopListeningRef.current({ discardTrailing: true });
    },
  });

  const {
    sttSupported,
    isListening: listening,
    interimText: interimTranscript,
    voiceError: micError,
    audioLevelRef,
    audioDataRef,
    setSpeechLang,
    toggleListening,
    stopListening,
    clearTranscript,
    syncManualText,
  } = useVoiceTriage({
    getBaseText: () => textRef.current,
    onTranscript: (spoken) => setQueryText(spoken),
    onFinalTranscript: (finalText) => {
      const trimmed = finalText.trim();
      if (!trimmed || submittingRef.current) return;
      stopListeningRef.current({ discardTrailing: true });
      setQueryText(trimmed);
      if (!shouldAutoSubmitCustomerStt(trimmed)) {
        return;
      }
      if (lastSentRef.current === trimmed) return;
      lastSentRef.current = trimmed;
      void sendMessageRef.current(trimmed);
    },
  });
  stopListeningRef.current = stopListening;

  useEffect(() => {
    setSpeechLang(language);
  }, [language, setSpeechLang]);

  useEffect(() => {
    threadEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, submitting]);

  const activeLanguage = getCustomerLanguageOption(language);

  const startVoiceCapture = useCallback(() => {
    lastSentRef.current = "";
    setError(null);
    stopSpeaking();
    if (!sttSupported) {
      setError(
        "Voice recognition is unavailable in this browser. Please type your request."
      );
    }
    textRef.current = "";
    setQueryText("");
    clearTranscript();
    void toggleListening();
  }, [clearTranscript, stopSpeaking, sttSupported, toggleListening]);

  const handleVoiceToggle = useCallback(() => {
    if (isSpeaking) {
      stopSpeaking();
      return;
    }
    if (listening) {
      const captured = stopListening();
      const trimmed = (captured || textRef.current).trim();
      if (trimmed && !submittingRef.current && lastSentRef.current !== trimmed) {
        lastSentRef.current = trimmed;
        void sendMessageRef.current(trimmed);
      }
      return;
    }
    startVoiceCapture();
  }, [isSpeaking, listening, startVoiceCapture, stopListening, stopSpeaking]);

  const handleLanguageSelect = useCallback(
    (nextLang: CustomerLanguageCode) => {
      setLanguage(nextLang);
      setSpeechLang(nextLang);
      if (listening) {
        stopListening();
        window.setTimeout(() => void toggleListening(), 80);
      }
    },
    [listening, setSpeechLang, stopListening, toggleListening]
  );

  const sendMessage = useCallback(
    async (rawText: string, langOverride?: CustomerLanguageCode) => {
      const trimmed = rawText.trim();
      if (!trimmed || submitting) return;
      if (listening) {
        stopListening();
      }
      stopSpeaking();

      const targetLang = langOverride ?? language;
      if (langOverride && langOverride !== language) {
        setLanguage(langOverride);
      }

      setError(null);
      setQueryText("");
      clearTranscript();
      syncManualText("");

      const userMsgId = `user-${Date.now()}`;
      setMessages((prev) => [
        ...prev,
        { id: userMsgId, role: "user", text: trimmed },
      ]);
      setSubmitting(true);

      try {
        const result = await submitCustomerQuery({
          transcript: trimmed,
          language: targetLang,
        });
        setOrbAction(result.action ?? "auto_handle");
        setMessages((prev) => [
          ...prev,
          {
            id: `assistant-${result.ticketId ?? Date.now()}`,
            role: "assistant",
            text: result.replyMessage,
            translatedEnglish: result.translatedEnglish,
          },
        ]);
        void speakText(
          result.replyMessage,
          "support",
          "en-IN",
          result.ticketId ?? undefined
        );
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : "Something went wrong while submitting your request."
        );
      } finally {
        lastSentRef.current = "";
        setSubmitting(false);
      }
    },
    [
      clearTranscript,
      language,
      listening,
      speakText,
      stopListening,
      stopSpeaking,
      submitting,
      syncManualText,
    ]
  );
  sendMessageRef.current = sendMessage;

  const handleSubmit = useCallback(
    (e: FormEvent<HTMLFormElement>) => {
      e.preventDefault();
      void sendMessage(queryText);
    },
    [queryText, sendMessage]
  );

  const handleKeyDown = useCallback(
    (e: KeyboardEvent<HTMLTextAreaElement>) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        void sendMessage(queryText);
      }
    },
    [queryText, sendMessage]
  );

  const handleResetChat = useCallback(() => {
    lastSentRef.current = "";
    stopSpeaking();
    if (listening) {
      stopListening({ discardTrailing: true });
    }
    setMessages([createInitialGreetingMessage()]);
    setOrbAction("idle");
    setError(null);
    setQueryText("");
    clearTranscript();
    syncManualText("");
  }, [clearTranscript, listening, stopListening, stopSpeaking, syncManualText]);

  const typingLevelRef = useRef(0);
  const typingTimerRef = useRef<number | null>(null);

  const pulseTypingOrb = useCallback(() => {
    typingLevelRef.current = 0.45;
    if (typingTimerRef.current !== null) {
      window.clearTimeout(typingTimerRef.current);
    }
    typingTimerRef.current = window.setTimeout(() => {
      typingLevelRef.current = 0;
      typingTimerRef.current = null;
    }, 320);
  }, []);

  useEffect(() => {
    return () => {
      if (typingTimerRef.current !== null) {
        window.clearTimeout(typingTimerRef.current);
      }
    };
  }, []);

  const agentPhase: AgentPhase = listening
    ? "listening"
    : submitting
      ? "triaging"
      : isSpeaking
        ? "speaking"
        : "idle";

  const activeAudioLevelRef = listening
    ? audioLevelRef
    : isSpeaking
      ? speakingLevelRef
      : typingLevelRef;

  const showQuickPrompts = messages.length <= 1 && !submitting;

  return (
    <div className="flex min-h-dvh w-full items-center justify-center bg-[#030709] text-slate-100 sm:p-4">
      {/* Centered Phone Frame on Desktop, Full-Bleed on Mobile */}
      <div
        data-testid="customer-phone-frame"
        className="flex h-dvh w-full flex-col overflow-hidden bg-gradient-to-b from-[#071114] via-[#050C0E] to-[#04080A] sm:h-[min(860px,calc(100dvh-2rem))] sm:max-w-[430px] sm:rounded-[32px] sm:border sm:border-[#1E3136] sm:shadow-[0_24px_80px_rgba(0,0,0,0.85)]"
      >
        {/* Compact Dark Glass Header */}
        <header className="shrink-0 border-b border-[#1E3136]/80 bg-[#081316]/90 px-3.5 py-2.5 backdrop-blur-md">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <span className="flex h-7 w-7 items-center justify-center rounded-lg border border-[#EFE3B8]/40 bg-gradient-to-br from-[#193036]/90 to-[#0B171A]/90 font-mono text-[10px] font-bold text-[#EFE3B8]">
                GZ
              </span>
              <div>
                <p className="text-xs font-semibold tracking-tight text-slate-50">
                  Gritzo Support
                </p>
                <p className="text-[10px] text-slate-400">Customer Portal</p>
              </div>
            </div>

            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={handleResetChat}
                aria-label="Refresh chat"
                title="Reset conversation"
                className="inline-flex h-7 w-7 items-center justify-center rounded-full border border-[#24383D] bg-[#0A1619] text-slate-300 transition hover:border-[#007ACC]/65 hover:text-slate-50"
              >
                <svg
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  className="h-3.5 w-3.5"
                  aria-hidden="true"
                >
                  <path d="M3 12a9 9 0 1 0 3-6.7L3 8" />
                  <path d="M3 3v5h5" />
                </svg>
              </button>

              {onSwitchToAdmin && (
                <button
                  type="button"
                  onClick={onSwitchToAdmin}
                  className="rounded-full border border-[#24383D] bg-[#0B1619] px-2.5 py-1 text-[11px] font-medium text-slate-200 transition hover:border-[#007ACC]/65 hover:text-white"
                >
                  Admin Ops
                </button>
              )}
            </div>
          </div>

          <div
            className="mt-2 flex items-center justify-center gap-1 rounded-full border border-[#1E3136] bg-[#060E10] p-0.5"
            role="group"
            aria-label="Preferred Language"
          >
            {CUSTOMER_LANGUAGE_OPTIONS.map((opt) => {
              const selected = opt.code === language;
              return (
                <button
                  key={opt.code}
                  type="button"
                  onClick={() => handleLanguageSelect(opt.code)}
                  aria-pressed={selected}
                  className={`flex-1 rounded-full px-2 py-1 text-[11px] font-medium transition ${
                    selected
                      ? "border border-[#007ACC]/65 bg-[#007ACC]/20 text-slate-50"
                      : "border border-transparent text-slate-400 hover:text-slate-100"
                  }`}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>
        </header>

        {/* Centered Background Orb + Compact Scrollable Conversation Thread */}
        <div className="relative min-h-0 flex-1 overflow-hidden">
          <div
            data-testid="customer-bg-orb"
            aria-hidden="true"
            className={`pointer-events-none absolute inset-0 z-0 flex items-center justify-center transition-opacity duration-500 ${
              listening || submitting || isSpeaking || queryText.trim().length > 0
                ? "opacity-75"
                : orbAction !== "idle"
                  ? "opacity-55"
                  : "opacity-45"
            }`}
          >
            <div className="scale-[1.85] sm:scale-[2.05]">
              <ParticleSphereCore
                activeAction={orbAction}
                label=""
                sublabel=""
                confidence={null}
                audioLevelRef={activeAudioLevelRef}
                audioDataRef={audioDataRef}
                isListening={listening}
                agentPhase={agentPhase}
                showPhaseLabel={false}
              />
            </div>
          </div>

          <div
            data-testid="customer-chat-thread"
            className="relative z-10 h-full space-y-3 overflow-y-auto px-3.5 py-3"
          >
          {messages.map((msg) => {
            if (msg.role === "user") {
              return (
                <div key={msg.id} className="flex justify-end">
                  <div className="max-w-[85%] rounded-2xl rounded-br-sm border border-[#007ACC]/45 bg-[#007ACC]/20 px-3.5 py-2 text-[13px] leading-snug text-slate-50">
                    {msg.text}
                  </div>
                </div>
              );
            }

            return (
              <div key={msg.id} className="flex items-start gap-2">
                <span className="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-full border border-[#24383D] bg-[#0A1619] font-mono text-[9px] font-bold text-[#EFE3B8]">
                  GZ
                </span>
                <div className="max-w-[85%] rounded-2xl rounded-tl-sm border border-[#1E3136] bg-[#0A1619]/92 px-3.5 py-2 text-[13px] leading-snug text-slate-100">
                  <p>{msg.text}</p>
                  {msg.translatedEnglish && (
                    <p
                      data-testid="customer-translated-en"
                      className="mt-1.5 border-t border-[#1A2C31] pt-1 text-[11px] text-slate-400"
                    >
                      EN: {msg.translatedEnglish}
                    </p>
                  )}
                </div>
              </div>
            );
          })}

          {showQuickPrompts && (
            <div className="flex flex-wrap gap-1.5 pl-8">
              {CUSTOMER_QUICK_PROMPTS.map((chip) => (
                <button
                  key={chip.label}
                  type="button"
                  onClick={() => void sendMessage(chip.text, chip.language)}
                  className="rounded-full border border-[#1E3136] bg-[#0A1619]/85 px-2.5 py-1 text-[11px] font-medium text-slate-300 transition hover:border-[#007ACC]/60 hover:text-slate-100"
                >
                  {chip.label}
                </button>
              ))}
            </div>
          )}

          <div ref={threadEndRef} />
          </div>
        </div>

        {/* Sticky Bottom Composer */}
        <div className="shrink-0 border-t border-[#1A2C31]/80 bg-[#060E10]/95 px-3 py-2.5">
          {(error || micError) && (
            <p
              role="alert"
              className="mb-2 rounded-xl border border-rose-500/35 bg-rose-950/50 px-3 py-1.5 text-[11px] text-rose-200"
            >
              {error ?? micError}
            </p>
          )}

          {listening && interimTranscript && (
            <p className="mb-1.5 rounded-xl border border-[#1E3136] bg-[#081215] px-2.5 py-1 text-[11px] text-slate-300">
              Heard: {interimTranscript}
            </p>
          )}

          <form
            onSubmit={handleSubmit}
            className="flex items-end gap-1.5 rounded-2xl border border-[#24383D] bg-[#091417]/95 p-1.5 focus-within:border-[#007ACC]/75"
          >
            <textarea
              id="customer-query"
              rows={1}
              value={queryText}
              onKeyDown={handleKeyDown}
              onChange={(e) => {
                setQueryText(e.target.value);
                syncManualText(e.target.value);
                pulseTypingOrb();
              }}
              placeholder={
                listening
                  ? `Listening (${language})…`
                  : activeLanguage.placeholder
              }
              className="max-h-24 min-h-[36px] flex-1 resize-none bg-transparent px-2.5 py-1.5 text-[13px] text-slate-100 placeholder:text-slate-500 focus:outline-none"
            />

            <button
              type="button"
              onClick={handleVoiceToggle}
              aria-label={listening ? "Stop voice input" : "Start voice input"}
              aria-pressed={listening}
              title={
                listening
                  ? "Stop voice input (STT)"
                  : sttSupported
                    ? "Start voice input (STT)"
                    : "Voice recognition unavailable in this browser"
              }
              className={`relative flex h-9 w-9 shrink-0 items-center justify-center rounded-full border transition-colors ${
                listening
                  ? "border-rose-400/70 bg-gradient-to-br from-[#5B1F2E] to-[#361B2A] text-rose-100 ring-1 ring-[#007ACC]/70"
                  : "border-[#2D4A52] bg-gradient-to-br from-[#102227] to-[#0A1619] text-slate-200 hover:border-[#007ACC]/70 hover:text-white"
              }`}
            >
              <svg
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
                className="h-4 w-4"
                aria-hidden="true"
              >
                <rect x="9" y="2" width="6" height="12" rx="3" />
                <path d="M5 10a7 7 0 0 0 14 0" />
                <path d="M12 17v5" />
                <path d="M8 22h8" />
              </svg>
            </button>

            <button
              type="submit"
              disabled={submitting || !queryText.trim()}
              aria-label="Submit Query"
              title="Send message"
              className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-[#007ACC] text-white transition hover:bg-[#1488D8] disabled:cursor-not-allowed disabled:opacity-40"
            >
              <svg
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
                className="h-4 w-4"
                aria-hidden="true"
              >
                <path d="M22 2 11 13" />
                <path d="m22 2-7 20-4-9-9-4 20-7Z" />
              </svg>
            </button>
          </form>

          <p className="mt-1.5 text-center text-[10px] text-slate-500">
            Private &amp; secure · Raw text is never stored
          </p>
        </div>
      </div>
    </div>
  );
}
export default CustomerPortalPage;
