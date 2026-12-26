import {
  type FormEvent,
  type KeyboardEvent,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";
import { useVoiceTriage } from "../hooks/useVoiceTriage";
import {
  CUSTOMER_LANGUAGE_OPTIONS,
  CUSTOMER_QUICK_PROMPTS,
  type CustomerChatMessage,
  type CustomerConfirmation,
  type CustomerLanguageCode,
  type CustomerStatusTone,
  type CustomerTicketState,
  type CustomerTimelineStep,
  applyTicketUpdateToMessages,
  createInitialGreetingMessage,
  formatCustomerShortRef,
  getCustomerLanguageOption,
  submitCustomerQuery,  
} from "./customerPortalState";

export interface CustomerPortalPageProps {
  onSwitchToAdmin?: () => void;
  initialConfirmation?: CustomerConfirmation | null;
  initialMessages?: CustomerChatMessage[];
}

function StatusPill({
  label,
  tone,
}: {
  label: string;
  tone: CustomerStatusTone;
}) {
  const toneClasses =
    tone === "resolved"
      ? "border-emerald-200 bg-emerald-50 text-emerald-700"
      : tone === "clarify"
        ? "border-amber-200 bg-amber-50 text-amber-700"
        : "border-slate-200 bg-slate-100 text-slate-700";

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${toneClasses}`}
    >
      <span className="h-1.5 w-1.5 rounded-full bg-current" aria-hidden="true" />
      {label}
    </span>
  );
}

interface TrackerStepDef {
  key: string;
  label: string;
  reached: boolean;
  active: boolean;
  timestamp?: string;
}

function buildTrackerSteps(
  liveState: CustomerTicketState,
  timeline: CustomerTimelineStep[]
): TrackerStepDef[] {
  const timeFor = (state: CustomerTicketState) => {
    const match = timeline.find((t) => t.state === state);
    if (!match?.at) return undefined;
    try {
      return new Date(match.at).toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
      });
    } catch {
      return undefined;
    }
  };

  const isInReview =
    liveState === "in_review" ||
    liveState === "escalated" ||
    liveState === "resolved";
  const isEscalated = liveState === "escalated";
  const isResolved = liveState === "resolved";

  return [
    {
      key: "pending",
      label: "Received",
      reached: true,
      active: liveState === "pending",
      timestamp: timeFor("pending"),
    },
    {
      key: "in_review",
      label: "Being Reviewed",
      reached: isInReview,
      active: liveState === "in_review",
      timestamp: timeFor("in_review"),
    },
    {
      key: "escalated",
      label: "Specialist Escalated",
      reached: isEscalated || isResolved,
      active: isEscalated,
      timestamp: timeFor("escalated"),
    },
    {
      key: "resolved",
      label: "Resolved",
      reached: isResolved,
      active: isResolved,
      timestamp: timeFor("resolved"),
    },
  ];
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
      ticketId: initialConfirmation.ticketId,
      statusLabel: initialConfirmation.statusLabel,
      statusTone: initialConfirmation.statusTone,
      liveState: initialConfirmation.liveState,
      timeline: initialConfirmation.timeline,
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
  const [error, setError] = useState<string | null>(null);
  const [messages, setMessages] = useState<CustomerChatMessage[]>(() =>
    buildSeedMessages(initialConfirmation, initialMessages)
  );
  const [activeTicketId, setActiveTicketId] = useState<string | null>(
    () => initialConfirmation?.ticketId ?? null
  );
  const [streamConnected, setStreamConnected] = useState(false);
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
    sttSupported,
    isListening: listening,
    interimText: interimTranscript,
    voiceError: micError,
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
      if (lastSentRef.current === trimmed) return;
      lastSentRef.current = trimmed;
      stopListeningRef.current({ discardTrailing: true });
      setQueryText(trimmed);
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

  // Subscribe to live single-ticket SSE stream with 2s polling fallback.
  useEffect(() => {
    const ticketId = activeTicketId;
    if (!ticketId) return;

    let active = true;
    let pollTimer: number | null = null;
    let source: EventSource | null = null;

    const applyUpdate = (item: {
      status?: CustomerTicketState;
      timeline?: CustomerTimelineStep[];
    }) => {
      if (!active || !item?.status) return;
      const nextState = item.status;
      setMessages((prev) =>
        applyTicketUpdateToMessages(prev, ticketId, nextState, item.timeline)
      );
    };

    const pollOnce = async () => {
      try {
        const res = await fetch(
          `/api/voice/queue/${encodeURIComponent(ticketId)}`,
          { headers: { Accept: "application/json" }, cache: "no-store" }
        );
        if (!res.ok) return;
        const data = (await res.json()) as {
          item?: { status?: CustomerTicketState; timeline?: CustomerTimelineStep[] };
        };
        if (data.item) applyUpdate(data.item);
      } catch {
        // Ignore transient poll errors.
      }
    };

    const startPolling = () => {
      if (pollTimer !== null) return;
      void pollOnce();
      pollTimer = window.setInterval(() => {
        void pollOnce();
      }, 2000);
    };

    const stopPolling = () => {
      if (pollTimer !== null) {
        window.clearInterval(pollTimer);
        pollTimer = null;
      }
    };

    if (typeof EventSource !== "undefined") {
      source = new EventSource(
        `/api/voice/queue/${encodeURIComponent(ticketId)}/stream`
      );
      source.addEventListener("ticket", (event) => {
        try {
          const parsed = JSON.parse((event as MessageEvent<string>).data) as {
            item?: { status?: CustomerTicketState; timeline?: CustomerTimelineStep[] };
          };
          setStreamConnected(true);
          stopPolling();
          if (parsed.item) applyUpdate(parsed.item);
        } catch {
          // Ignore malformed event payloads.
        }
      });
      source.onopen = () => {
        if (active) {
          setStreamConnected(true);
          stopPolling();
        }
      };
      source.onerror = () => {
        if (active) {
          setStreamConnected(false);
          startPolling();
        }
      };
    } else {
      startPolling();
    }

    return () => {
      active = false;
      stopPolling();
      if (source) source.close();
    };
  }, [activeTicketId]);

  const activeLanguage = getCustomerLanguageOption(language);

  const startVoiceCapture = useCallback(() => {
    lastSentRef.current = "";
    setError(null);
    if (!sttSupported) {
      setError(
        "Voice recognition is unavailable in this browser. Please type your request."
      );
    }
    textRef.current = "";
    setQueryText("");
    clearTranscript();
    void toggleListening();
  }, [clearTranscript, sttSupported, toggleListening]);

  const handleVoiceToggle = useCallback(() => {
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
  }, [listening, startVoiceCapture, stopListening]);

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
        setMessages((prev) => [
          ...prev,
          {
            id: `assistant-${result.ticketId ?? Date.now()}`,
            role: "assistant",
            text: result.replyMessage,
            ticketId: result.ticketId,
            statusLabel: result.statusLabel,
            statusTone: result.statusTone,
            liveState: result.liveState,
            timeline: result.timeline,
          },
        ]);
        if (result.ticketId) {
          setActiveTicketId(result.ticketId);
        }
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
      stopListening,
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

  const handleNewChat = useCallback(() => {
    lastSentRef.current = "";
    if (listening) {
      stopListening({ discardTrailing: true });
    }
    setMessages([createInitialGreetingMessage()]);
    setActiveTicketId(null);
    setStreamConnected(false);
    setError(null);
    setQueryText("");
    clearTranscript();
    syncManualText("");
  }, [clearTranscript, listening, stopListening, syncManualText]);

  const showQuickPrompts = messages.length <= 1 && !submitting;

  return (
    <div className="flex min-h-dvh w-full flex-col bg-[#F7F8FA] text-slate-900">
      {/* Minimal Top Bar */}
      <header className="sticky top-0 z-20 border-b border-slate-200/90 bg-white/90 backdrop-blur-md">
        <div className="mx-auto flex w-full max-w-5xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-2.5">
            <span className="flex h-8 w-8 items-center justify-center rounded-xl bg-slate-900 font-mono text-xs font-bold text-white">
              GZ
            </span>
            <div>
              <p className="text-sm font-semibold tracking-tight text-slate-900">
                Gritzo Support
              </p>
              <p className="text-[11px] text-slate-500">Customer Assistance</p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div
              className="flex items-center rounded-full border border-slate-200 bg-slate-100/80 p-0.5"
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
                    className={`rounded-full px-2.5 py-1 text-xs font-medium transition ${
                      selected
                        ? "bg-white text-slate-900 shadow-sm"
                        : "text-slate-600 hover:text-slate-900"
                    }`}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>

            <button
              type="button"
              onClick={handleNewChat}
              className="rounded-full border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-50"
            >
              New Chat
            </button>

            {onSwitchToAdmin && (
              <button
                type="button"
                onClick={onSwitchToAdmin}
                className="rounded-full border border-slate-900/15 bg-slate-900 px-3 py-1.5 text-xs font-medium text-white transition hover:bg-slate-800"
              >
                Admin Ops
              </button>
            )}
          </div>
        </div>
      </header>

      {/* Centered Conversation Column */}
      <main className="mx-auto flex w-full max-w-3xl flex-1 flex-col px-4 pb-6 pt-6 sm:px-6">
        <div
          data-testid="customer-chat-thread"
          className="flex-1 space-y-5 pb-6"
        >
          {messages.map((msg) => {
            if (msg.role === "user") {
              return (
                <div key={msg.id} className="flex justify-end">
                  <div className="max-w-[82%] rounded-3xl rounded-br-md bg-slate-900 px-4 py-2.5 text-sm leading-relaxed text-white shadow-sm">
                    {msg.text}
                  </div>
                </div>
              );
            }

            const hasTracker = Boolean(msg.ticketId && msg.liveState);
            const trackerSteps = hasTracker
              ? buildTrackerSteps(
                  msg.liveState ?? "pending",
                  msg.timeline ?? []
                )
              : [];

            return (
              <div key={msg.id} className="flex items-start gap-3">
                <span className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-slate-200 bg-white font-mono text-[10px] font-bold text-slate-800 shadow-xs">
                  GZ
                </span>
                <div className="min-w-0 flex-1 space-y-3">
                  <div className="inline-block max-w-full rounded-3xl rounded-tl-md border border-slate-200/90 bg-white px-4 py-3 text-sm leading-relaxed text-slate-800 shadow-xs">
                    <p>{msg.text}</p>

                    {hasTracker && (
                      <div
                        data-testid="customer-live-tracker"
                        className="mt-3 rounded-2xl border border-slate-200 bg-slate-50/80 p-3"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          {msg.statusLabel && msg.statusTone && (
                            <StatusPill
                              label={msg.statusLabel}
                              tone={msg.statusTone}
                            />
                          )}
                          <div className="flex items-center gap-2">
                            <span className="rounded-md border border-slate-200 bg-white px-2 py-0.5 font-mono text-[11px] font-semibold text-slate-700">
                              {formatCustomerShortRef(msg.ticketId)}
                            </span>
                            <span className="inline-flex items-center gap-1 text-[11px] text-slate-500">
                              <span
                                className={`h-1.5 w-1.5 rounded-full ${
                                  streamConnected && msg.ticketId === activeTicketId
                                    ? "bg-emerald-500"
                                    : "bg-slate-400"
                                }`}
                              />
                              Live
                            </span>
                          </div>
                        </div>

                        <div className="mt-2.5 grid grid-cols-2 gap-2 sm:grid-cols-4">
                          {trackerSteps.map((step, idx) => (
                            <div
                              key={step.key}
                              className={`rounded-xl border px-2.5 py-2 transition ${
                                step.active
                                  ? "border-slate-900 bg-slate-900 text-white"
                                  : step.reached
                                    ? "border-emerald-200 bg-emerald-50/80 text-emerald-800"
                                    : "border-slate-200 bg-white text-slate-400"
                              }`}
                            >
                              <div className="flex items-center justify-between font-mono text-[10px]">
                                <span>0{idx + 1}</span>
                                {step.timestamp && (
                                  <span className="opacity-75">
                                    {step.timestamp}
                                  </span>
                                )}
                              </div>
                              <p className="mt-0.5 text-[11px] font-medium leading-tight">
                                {step.label}
                              </p>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              </div>
            );
          })}

          {submitting && (
            <div className="flex items-start gap-3">
              <span className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-slate-200 bg-white font-mono text-[10px] font-bold text-slate-800">
                GZ
              </span>
              <div className="rounded-3xl rounded-tl-md border border-slate-200 bg-white px-4 py-2.5 text-xs text-slate-500 shadow-xs">
                Routing your request...
              </div>
            </div>
          )}

          {showQuickPrompts && (
            <div className="flex flex-wrap gap-2 pl-10">
              {CUSTOMER_QUICK_PROMPTS.map((chip) => (
                <button
                  key={chip.label}
                  type="button"
                  onClick={() => void sendMessage(chip.text, chip.language)}
                  className="rounded-full border border-slate-200 bg-white px-3.5 py-1.5 text-xs font-medium text-slate-700 shadow-xs transition hover:border-slate-300 hover:bg-slate-50"
                >
                  {chip.label}
                </button>
              ))}
            </div>
          )}

          <div ref={threadEndRef} />
        </div>

        {/* Sticky Bottom Pill Composer */}
        <div className="sticky bottom-3 z-10 mt-auto">
          {(error || micError) && (
            <p
              role="alert"
              className="mb-2 rounded-2xl border border-rose-200 bg-rose-50 px-3.5 py-2 text-xs text-rose-700"
            >
              {error ?? micError}
            </p>
          )}

          {listening && interimTranscript && (
            <p className="mb-2 px-3 text-xs text-slate-500">
              Listening: {interimTranscript}
            </p>
          )}

          <form
            onSubmit={handleSubmit}
            className="flex items-end gap-2 rounded-3xl border border-slate-200 bg-white p-2 shadow-[0_8px_30px_rgba(15,23,42,0.08)]"
          >
            <button
              type="button"
              onClick={handleVoiceToggle}
              aria-label={listening ? "Stop voice input" : "Start voice input"}
              aria-pressed={listening}
              title={
                listening
                  ? "Stop voice input"
                  : sttSupported
                    ? "Start voice input"
                    : "Voice recognition unavailable in this browser"
              }
              className={`inline-flex h-10 shrink-0 items-center gap-1.5 rounded-full border px-3 text-xs font-medium transition ${
                listening
                  ? "border-rose-300 bg-rose-50 text-rose-700"
                  : "border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100"
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  listening ? "animate-pulse bg-rose-500" : "bg-slate-400"
                }`}
                aria-hidden="true"
              />
              {listening ? "Stop" : "Speak"}
            </button>

            <textarea
              id="customer-query"
              rows={1}
              value={queryText}
              onKeyDown={handleKeyDown}
              onChange={(e) => {
                setQueryText(e.target.value);
                syncManualText(e.target.value);
              }}
              placeholder={activeLanguage.placeholder}
              className="max-h-32 min-h-[40px] flex-1 resize-none bg-transparent px-2 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none"
            />

            <button
              type="submit"
              disabled={submitting || !queryText.trim()}
              aria-label="Submit Query"
              className="inline-flex h-10 shrink-0 items-center justify-center rounded-full bg-slate-900 px-4 text-xs font-semibold text-white transition hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-40"
            >
              {submitting ? "Sending..." : "Send"}
            </button>
          </form>

          <p className="mt-2 text-center text-[11px] text-slate-400">
            Private &amp; secure · Raw message text is never stored on disk
          </p>
        </div>
      </main>
    </div>
  );
}
export default CustomerPortalPage;
