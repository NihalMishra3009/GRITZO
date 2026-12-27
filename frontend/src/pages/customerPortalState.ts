import type { RoutingAction } from "../api/types";
import {
  buildCustomerPortalReply,
  buildGreetingPrompt,
  isSimpleGreeting,
  resolveDevanagariSrcLang,
} from "../utils/customerIntentMap";

export type CustomerLanguageCode = "en-IN" | "hi-IN" | "mr-IN";

export type CustomerSrcLang = "eng_Latn" | "hin_Deva" | "mar_Deva";

export type CustomerTicketState = "pending" | "in_review" | "escalated" | "resolved";

export type CustomerOrbState =
  | "idle"
  | "listening"
  | "typing"
  | "detecting"
  | "speaking";

export function resolveCustomerOrbState(params: {
  listening: boolean;
  submitting: boolean;
  isSpeaking: boolean;
  hasTypedText: boolean;
}): CustomerOrbState {
  if (params.listening) return "listening";
  if (params.submitting) return "detecting";
  if (params.isSpeaking) return "speaking";
  if (params.hasTypedText) return "typing";
  return "idle";
}

export function getCustomerOrbLabel(
  state: CustomerOrbState,
  language: CustomerLanguageCode
): string {
  switch (state) {
    case "listening":
      return `Listening ${language}…`;
    case "typing":
      return "Typing…";
    case "detecting":
      return "Detecting intent…";
    case "speaking":
      return "Speaking…";
    case "idle":
    default:
      return `Ready · ${language}`;
  }
}

export interface CustomerTimelineStep {
  state: CustomerTicketState;
  at: string;
}

export interface CustomerLanguageOption {
  code: CustomerLanguageCode;
  label: string;
  nativeLabel: string;
  srcLang: CustomerSrcLang;
  placeholder: string;
}

export const CUSTOMER_LANGUAGE_OPTIONS: CustomerLanguageOption[] = [
  {
    code: "en-IN",
    label: "English",
    nativeLabel: "English",
    srcLang: "eng_Latn",
    placeholder: "Message Gritzo Support...",
  },
  {
    code: "hi-IN",
    label: "Hindi",
    nativeLabel: "हिन्दी",
    srcLang: "hin_Deva",
    placeholder: "Gritzo Support को संदेश लिखें...",
  },
  {
    code: "mr-IN",
    label: "Marathi",
    nativeLabel: "मराठी",
    srcLang: "mar_Deva",
    placeholder: "Gritzo Support ला संदेश लिहा...",
  },
];

export const CUSTOMER_QUICK_PROMPTS: {
  label: string;
  text: string;
  language: CustomerLanguageCode;
}[] = [
  {
    label: "Lost card",
    text: "My card was lost today, please help.",
    language: "en-IN",
  },
  {
    label: "कार्ड खो गया (HI)",
    text: "मेरा कार्ड खो गया है, कृपया इसे तुरंत ब्लॉक करें",
    language: "hi-IN",
  },
  {
    label: "कार्ड हरवले (MR)",
    text: "माझे कार्ड हरवले आहे, कृपया ते ताबडतोब ब्लॉक करा",
    language: "mr-IN",
  },
];

export type CustomerStatusTone = "resolved" | "clarify" | "review";

export interface CustomerConfirmation {
  ticketId: string | null;
  action?: RoutingAction;
  statusLabel: string;
  statusTone: CustomerStatusTone;
  replyMessage: string;
  translatedEnglish: string | null;
  liveState: CustomerTicketState;
  timeline: CustomerTimelineStep[];
}

export interface CustomerChatMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  translatedEnglish?: string | null;
  ticketId?: string | null;
  statusLabel?: string;
  statusTone?: CustomerStatusTone;
  liveState?: CustomerTicketState;
  timeline?: CustomerTimelineStep[];
}

interface VoiceTurnApiPayload {
  ticket_id?: string | null;
  translated_english?: string | null;
  model_response?: string;
  routing_decision?: {
    action?: string;
    predicted_intent?: string;
    support_team?: string;
    calibrated_confidence?: number;
    reason_code?: string;
  };
  error?: {
    message?: string;
  };
}

export function getCustomerLanguageOption(
  code: CustomerLanguageCode
): CustomerLanguageOption {
  return (
    CUSTOMER_LANGUAGE_OPTIONS.find((item) => item.code === code) ??
    CUSTOMER_LANGUAGE_OPTIONS[0]
  );
}

export function formatCustomerShortRef(ticketId: string | null | undefined): string {
  if (!ticketId) return "#0000";
  const cleaned = ticketId.replace(/[^a-zA-Z0-9]/g, "");
  return `#${(cleaned.slice(-4) || "0000").toUpperCase()}`;
}

export function mapActionToCustomerStatus(action: string | undefined): {
  statusLabel: string;
  statusTone: CustomerStatusTone;
} {
  switch (action) {
    case "auto_handle":
      return {
        statusLabel: "Resolved / guidance sent",
        statusTone: "resolved",
      };
    case "clarify_with_top_k":
      return {
        statusLabel: "Needs a quick clarification",
        statusTone: "clarify",
      };
    case "human_escalate":
    case "suspected_oos_review":
    default:
      return {
        statusLabel: "Logged for a specialist to review",
        statusTone: "review",
      };
  }
}

export function mapLiveStateToCustomerLabel(state: CustomerTicketState): {
  statusLabel: string;
  statusTone: CustomerStatusTone;
} {
  switch (state) {
    case "in_review":
      return { statusLabel: "Being reviewed by support", statusTone: "clarify" };
    case "escalated":
      return { statusLabel: "Escalated to a specialist", statusTone: "review" };
    case "resolved":
      return { statusLabel: "Resolved by support", statusTone: "resolved" };
    case "pending":
    default:
      return { statusLabel: "Received · awaiting review", statusTone: "review" };
  }
}

function defaultCustomerReply(action: string | undefined): string {
  switch (action) {
    case "auto_handle":
      return "Your request has been received and routed to the appropriate banking support team for immediate handling.";
    case "clarify_with_top_k":
      return "We received your message and need a quick clarification from you so we can connect it to the right banking team.";
    default:
      return "Thank you for reaching out. Your request has been logged for a banking specialist to review and follow up.";
  }
}

export function sanitizeCustomerReply(
  action: string | undefined,
  rawReply: string | undefined
): string {
  const trimmed = (rawReply ?? "").trim();
  if (!trimmed) return defaultCustomerReply(action);

  // Never leak percentages, snake_case taxonomy identifiers, or internal model terms.
  const hasInternalTelemetry =
    /\d+(?:\.\d+)?%/.test(trimmed) ||
    /\b[a-z]+_[a-z_]+\b/.test(trimmed) ||
    /\b(entropy|energy|logit|oos|bridge_status|calibrated|margin)\b/i.test(trimmed);

  return hasInternalTelemetry ? defaultCustomerReply(action) : trimmed;
}

export function shouldAutoSubmitCustomerStt(transcript: string): boolean {
  const trimmed = transcript.trim();
  if (trimmed.length < 6) return false;
  return trimmed.split(/\s+/).filter(Boolean).length >= 2;
}

export function toCustomerConfirmation(
  payload: VoiceTurnApiPayload,
  options?: { transcript?: string; locale?: CustomerLanguageCode }
): CustomerConfirmation {
  const rd = payload.routing_decision;
  const action = rd?.action;
  const { statusLabel, statusTone } = mapActionToCustomerStatus(action);
  const translatedEnglish =
    typeof payload.translated_english === "string" && payload.translated_english.trim()
      ? payload.translated_english.trim()
      : null;
  const replyMessage = rd
    ? buildCustomerPortalReply({
        transcript: options?.transcript ?? "",
        translatedEnglish,
        locale: "en-IN",
        action: rd.action,
        predictedIntent: rd.predicted_intent,
        supportTeam: rd.support_team,
        calibratedConfidence: rd.calibrated_confidence,
        reasonCode: rd.reason_code,
      })
    : sanitizeCustomerReply(action, payload.model_response);

  const normalizedAction: RoutingAction | undefined =
    action === "auto_handle" ||
    action === "clarify_with_top_k" ||
    action === "human_escalate" ||
    action === "suspected_oos_review"
      ? action
      : undefined;

  return {
    ticketId: payload.ticket_id ?? null,
    action: normalizedAction,
    statusLabel,
    statusTone,
    replyMessage,
    translatedEnglish,
    liveState: "pending",
    timeline: [{ state: "pending", at: new Date().toISOString() }],
  };
}

export function createInitialGreetingMessage(): CustomerChatMessage {
  return {
    id: "greeting",
    role: "assistant",
    text: "Hello! How can I help you with your banking request today?",
  };
}

export function applyTicketUpdateToMessages(
  messages: CustomerChatMessage[],
  ticketId: string,
  nextState: CustomerTicketState,
  timeline?: CustomerTimelineStep[]
): CustomerChatMessage[] {
  const mapped = mapLiveStateToCustomerLabel(nextState);
  return messages.map((msg) => {
    if (msg.ticketId !== ticketId) return msg;
    return {
      ...msg,
      liveState: nextState,
      statusLabel: nextState === "pending" ? msg.statusLabel : mapped.statusLabel,
      statusTone: nextState === "pending" ? msg.statusTone : mapped.statusTone,
      timeline: Array.isArray(timeline) ? timeline : msg.timeline,
    };
  });
}

export async function submitCustomerQuery(params: {
  transcript: string;
  language: CustomerLanguageCode;
  fetchImpl?: typeof fetch;
}): Promise<CustomerConfirmation> {
  const trimmed = params.transcript.trim();
  if (!trimmed) {
    throw new Error("Please enter or speak your request before submitting.");
  }

  if (isSimpleGreeting(trimmed)) {
    return {
      ticketId: null,
      statusLabel: "Guidance sent",
      statusTone: "resolved",
      replyMessage: buildGreetingPrompt("en-IN"),
      translatedEnglish: null,
      liveState: "resolved",
      timeline: [],
    };
  }

  const fetcher = params.fetchImpl ?? fetch;
  const srcLang = resolveDevanagariSrcLang(trimmed, params.language);

  const response = await fetcher("/api/voice/turn", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    body: JSON.stringify({
      transcript: trimmed,
      src_lang: srcLang,
      persist_ticket: true,
      tone: "support",
      source: "customer",
    }),
  });

  const data = (await response.json().catch(() => ({}))) as VoiceTurnApiPayload;
  if (!response.ok) {
    throw new Error(
      data.error?.message || "Unable to submit your request right now. Please try again."
    );
  }

  return toCustomerConfirmation(data, {
    transcript: trimmed,
    locale: params.language,
  });
}
