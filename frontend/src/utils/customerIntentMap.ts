export type CustomerLocale = "en-IN" | "hi-IN" | "mr-IN";

export type BridgeSrcLang = "hin_Deva" | "mar_Deva" | "eng_Latn";

const DEVANAGARI_RE = /[\u0900-\u097F]/;

export function hasDevanagariScript(text: string): boolean {
  return DEVANAGARI_RE.test(text);
}

export function resolveDevanagariSrcLang(
  text: string,
  selectedLang: string
): BridgeSrcLang {
  if (hasDevanagariScript(text)) {
    return selectedLang === "mr-IN" ? "mar_Deva" : "hin_Deva";
  }
  if (selectedLang === "hi-IN") return "hin_Deva";
  if (selectedLang === "mr-IN") return "mar_Deva";
  return "eng_Latn";
}

export interface IntentCustomerInfo {
  category: string;
  sectorKey:
    | "fraud_disputes_security"
    | "transfers_payments"
    | "card_services"
    | "account_access"
    | "billing_disputes"
    | "identity_verification"
    | "fx_currencies"
    | "top_up_funding"
    | "general_support";
}

export const SUPPORT_SECTOR_LABELS: Record<string, string> = {
  fraud_disputes_security: "Fraud, Disputes & Security",
  transfers_payments: "Transfers & Payments",
  card_services: "Card Services",
  account_access: "Account & Access",
  billing_disputes: "Billing & Fees",
  identity_verification: "Identity & KYC Verification",
  fx_currencies: "FX & International Currencies",
  top_up_funding: "Top-Up & Funding",
  general_support: "General Banking Support",
};

/**
 * Complete mapping of all 77 BANKING77 intents (keys normalized to lowercase
 * without trailing punctuation) to customer-friendly category & sector.
 */
export const BANKING77_CUSTOMER_MAP: Record<string, IntentCustomerInfo> = {
  activate_my_card: { category: "Card Activation", sectorKey: "card_services" },
  age_limit: { category: "Account Eligibility & Age Limit", sectorKey: "account_access" },
  apple_pay_or_google_pay: { category: "Apple Pay / Google Pay Wallet", sectorKey: "card_services" },
  atm_support: { category: "ATM Assistance", sectorKey: "card_services" },
  automatic_top_up: { category: "Automatic Top-Up", sectorKey: "top_up_funding" },
  balance_not_updated_after_bank_transfer: { category: "Balance Update After Transfer", sectorKey: "transfers_payments" },
  balance_not_updated_after_cheque_or_cash_deposit: { category: "Balance Update After Deposit", sectorKey: "top_up_funding" },
  beneficiary_not_allowed: { category: "Beneficiary Restrictions", sectorKey: "transfers_payments" },
  cancel_transfer: { category: "Transfer Cancellation", sectorKey: "transfers_payments" },
  card_about_to_expire: { category: "Expiring Card Renewal", sectorKey: "card_services" },
  card_acceptance: { category: "Card Acceptance", sectorKey: "card_services" },
  card_arrival: { category: "Card Delivery Status", sectorKey: "card_services" },
  card_delivery_estimate: { category: "Card Delivery Estimate", sectorKey: "card_services" },
  card_linking: { category: "Card Linking", sectorKey: "card_services" },
  card_not_working: { category: "Card Not Working", sectorKey: "card_services" },
  card_payment_fee_charged: { category: "Card Payment Fee", sectorKey: "billing_disputes" },
  card_payment_not_recognised: { category: "Unrecognised Card Payment", sectorKey: "fraud_disputes_security" },
  card_payment_wrong_exchange_rate: { category: "Card Payment Exchange Rate", sectorKey: "fx_currencies" },
  card_swallowed: { category: "ATM Retained Card", sectorKey: "fraud_disputes_security" },
  cash_withdrawal_charge: { category: "Cash Withdrawal Fee", sectorKey: "billing_disputes" },
  cash_withdrawal_not_recognised: { category: "Unrecognised Cash Withdrawal", sectorKey: "fraud_disputes_security" },
  change_pin: { category: "Card PIN Change", sectorKey: "account_access" },
  compromised_card: { category: "Compromised Card Security", sectorKey: "fraud_disputes_security" },
  contactless_not_working: { category: "Contactless Payment Issue", sectorKey: "card_services" },
  country_support: { category: "Supported Countries", sectorKey: "general_support" },
  declined_card_payment: { category: "Declined Card Payment", sectorKey: "card_services" },
  declined_cash_withdrawal: { category: "Declined ATM Withdrawal", sectorKey: "card_services" },
  declined_transfer: { category: "Declined Bank Transfer", sectorKey: "transfers_payments" },
  direct_debit_payment_not_recognised: { category: "Unrecognised Direct Debit", sectorKey: "fraud_disputes_security" },
  disposable_card_limits: { category: "Disposable Virtual Card Limits", sectorKey: "card_services" },
  edit_personal_details: { category: "Personal Details Update", sectorKey: "account_access" },
  exchange_charge: { category: "Currency Exchange Fee", sectorKey: "fx_currencies" },
  exchange_rate: { category: "Exchange Rate Inquiry", sectorKey: "fx_currencies" },
  exchange_via_app: { category: "In-App Currency Exchange", sectorKey: "fx_currencies" },
  extra_charge_on_statement: { category: "Extra Statement Charge", sectorKey: "billing_disputes" },
  failed_transfer: { category: "Failed Bank Transfer", sectorKey: "transfers_payments" },
  fiat_currency_support: { category: "Supported Fiat Currencies", sectorKey: "fx_currencies" },
  get_disposable_virtual_card: { category: "Disposable Virtual Card Request", sectorKey: "card_services" },
  get_physical_card: { category: "Physical Card Request", sectorKey: "card_services" },
  getting_spare_card: { category: "Spare Card Request", sectorKey: "card_services" },
  getting_virtual_card: { category: "Virtual Card Request", sectorKey: "card_services" },
  lost_or_stolen_card: { category: "Lost or Stolen Card", sectorKey: "fraud_disputes_security" },
  lost_or_stolen_phone: { category: "Lost or Stolen Phone", sectorKey: "fraud_disputes_security" },
  order_physical_card: { category: "Physical Card Order", sectorKey: "card_services" },
  passcode_forgotten: { category: "Forgotten App Passcode", sectorKey: "account_access" },
  pending_card_payment: { category: "Pending Card Payment", sectorKey: "transfers_payments" },
  pending_cash_withdrawal: { category: "Pending Cash Withdrawal", sectorKey: "transfers_payments" },
  pending_top_up: { category: "Pending Account Top-Up", sectorKey: "top_up_funding" },
  pending_transfer: { category: "Pending Bank Transfer", sectorKey: "transfers_payments" },
  pin_blocked: { category: "Blocked Card PIN", sectorKey: "account_access" },
  receiving_money: { category: "Receiving Money", sectorKey: "transfers_payments" },
  refund_not_showing_up: { category: "Missing Refund", sectorKey: "billing_disputes" },
  request_refund: { category: "Refund Request", sectorKey: "billing_disputes" },
  reverted_card_payment: { category: "Reverted Card Payment", sectorKey: "billing_disputes" },
  supported_cards_and_currencies: { category: "Supported Cards & Currencies", sectorKey: "fx_currencies" },
  terminate_account: { category: "Account Closure", sectorKey: "account_access" },
  top_up_by_bank_transfer_charge: { category: "Bank Transfer Top-Up Fee", sectorKey: "billing_disputes" },
  top_up_by_card_charge: { category: "Card Top-Up Fee", sectorKey: "billing_disputes" },
  top_up_by_cash_or_cheque: { category: "Cash or Cheque Top-Up", sectorKey: "top_up_funding" },
  top_up_failed: { category: "Failed Account Top-Up", sectorKey: "top_up_funding" },
  top_up_limits: { category: "Account Top-Up Limits", sectorKey: "top_up_funding" },
  top_up_reverted: { category: "Reverted Top-Up", sectorKey: "top_up_funding" },
  topping_up_by_card: { category: "Card Top-Up Assistance", sectorKey: "top_up_funding" },
  transaction_charged_twice: { category: "Duplicate Transaction Charge", sectorKey: "billing_disputes" },
  transfer_fee_charged: { category: "Transfer Fee Inquiry", sectorKey: "billing_disputes" },
  transfer_into_account: { category: "Transfer Into Account", sectorKey: "transfers_payments" },
  transfer_not_received_by_recipient: { category: "Transfer Not Received", sectorKey: "transfers_payments" },
  transfer_timing: { category: "Transfer Processing Time", sectorKey: "transfers_payments" },
  unable_to_verify_identity: { category: "Identity Verification Issue", sectorKey: "identity_verification" },
  verify_my_identity: { category: "Identity Verification", sectorKey: "identity_verification" },
  verify_source_of_funds: { category: "Source of Funds Verification", sectorKey: "identity_verification" },
  verify_top_up: { category: "Top-Up Verification", sectorKey: "top_up_funding" },
  virtual_card_not_working: { category: "Virtual Card Not Working", sectorKey: "card_services" },
  visa_or_mastercard: { category: "Visa / Mastercard Card Network", sectorKey: "card_services" },
  why_verify_identity: { category: "Identity Verification Reason", sectorKey: "identity_verification" },
  wrong_amount_of_cash_received: { category: "Incorrect ATM Cash Amount", sectorKey: "fraud_disputes_security" },
  wrong_exchange_rate_for_cash_withdrawal: { category: "Cash Withdrawal Exchange Rate", sectorKey: "fx_currencies" },
};

function normalizeIntentKey(intent: string | undefined): string {
  return (intent ?? "").trim().toLowerCase().replace(/[?!.]+$/g, "");
}

export function resolveCustomerIntentMeta(
  intent: string | undefined,
  supportTeam?: string | undefined
): { category: string; sector: string } {
  const key = normalizeIntentKey(intent);
  const mapped = BANKING77_CUSTOMER_MAP[key];
  const resolvedSectorKey =
    (supportTeam && SUPPORT_SECTOR_LABELS[supportTeam] ? supportTeam : null) ??
    mapped?.sectorKey ??
    "general_support";

  const sector =
    SUPPORT_SECTOR_LABELS[resolvedSectorKey] ??
    SUPPORT_SECTOR_LABELS.general_support;
  const category = mapped?.category ?? "Banking Support";
  return { category, sector };
}

const GREETING_PATTERNS: RegExp[] = [
  /^(hi+|hello+|hey+|hlo+|yo+|hola|good\s*(morning|afternoon|evening))$/i,
  /^(नमस्ते|नमस्कार|हॅलो|हेलो|हाय)$/u,
];

export function isSimpleGreeting(text: string): boolean {
  const cleaned = text
    .trim()
    .replace(/[!.,?।]+$/gu, "")
    .trim();
  if (!cleaned) return false;
  return GREETING_PATTERNS.some((pattern) => pattern.test(cleaned));
}

export function buildGreetingPrompt(locale: CustomerLocale): string {
  switch (locale) {
    case "hi-IN":
      return "नमस्ते! कृपया अपनी बैंकिंग समस्या लिखें (जैसे कार्ड खो जाना, रिफंड या ट्रांसफर), ताकि मैं इसे सही टीम को भेज सकूँ।";
    case "mr-IN":
      return "नमस्कार! कृपया तुमची बँकिंग समस्या लिहा (उदा. कार्ड हरवणे, रिफंड किंवा ट्रान्सफर), जेणेकरून मी ती योग्य टीमकडे पाठवू शकेन.";
    case "en-IN":
    default:
      return "Hello! Please describe your banking issue (such as a lost card, refund, or transfer) so I can route it to the right team.";
  }
}

export function buildOutOfScopeReply(locale: CustomerLocale): string {
  switch (locale) {
    case "hi-IN":
      return "यह एक अमान्य या आउट-ऑफ़-स्कोप रिक्वेस्ट है। यह किसी बैंकिंग सहायता विषय से मेल नहीं खाती, इसलिए इसे जनरल रिव्यू टीम को भेजा गया है।";
    case "mr-IN":
      return "ही अवैध किंवा आउट-ऑफ-स्कोप विनंती आहे. ही कोणत्याही बँकिंग मदतीच्या विषयाशी जुळत नाही, त्यामुळे ती जनरल रिव्ह्यू टीमकडे पाठवण्यात आली आहे.";
    case "en-IN":
    default:
      return "Invalid or out-of-scope request. This doesn't match a banking support topic, so it has been sent to the General Review team.";
  }
}

export function buildInScopeReply(
  locale: CustomerLocale,
  category: string,
  sector: string
): string {
  switch (locale) {
    case "hi-IN":
      return `आपकी रिक्वेस्ट ${category} के अंतर्गत आती है और इसे ${sector} टीम को फॉरवर्ड कर दिया गया है।`;
    case "mr-IN":
      return `तुमची विनंती ${category} अंतर्गत येते आणि ती ${sector} टीमकडे पाठवण्यात आली आहे.`;
    case "en-IN":
    default:
      return `Your request comes under ${category} and has been forwarded to the ${sector} team.`;
  }
}

export function isAbstainedOrOutOfScope(params: {
  action?: string;
  calibratedConfidence?: number;
  reasonCode?: string;
}): boolean {
  if (params.action === "suspected_oos_review") return true;
  if (params.action === "human_escalate") {
    const conf = params.calibratedConfidence ?? 1;
    const reason = (params.reasonCode ?? "").toLowerCase();
    if (
      conf < 0.3 ||
      reason.includes("oos") ||
      reason.includes("low_confidence") ||
      reason.includes("abstain") ||
      reason.includes("translation_unavailable")
    ) {
      return true;
    }
  }
  return false;
}

export function resolveVagueBankingFallback(
  transcript: string,
  translatedEnglish: string | null | undefined,
  locale: CustomerLocale
): string | null {
  const combined = `${transcript ?? ""} ${translatedEnglish ?? ""}`.toLowerCase();
  if (!combined.trim()) return null;

  const hasLostOrFraudCue =
    /\b(lost|lose|losing|stolen|steal|stole|missing|fraud|fraudulent|scam|unauthorized|unauthorised|compromised|hacked|block|freeze)\b/i.test(
      combined
    );
  const hasCardCue =
    /\b(card|cards|acrd|crad|crd|credit|debit|atm|pin|cvv|wallet|wallets|mastercard|visa|rupay)\b/i.test(
      combined
    );

  if (hasCardCue) {
    if (hasLostOrFraudCue) {
      return buildInScopeReply(locale, "Lost or Stolen Card", "Fraud, Disputes & Security");
    }
    return buildInScopeReply(locale, "Card Services", "Card Services");
  }

  if (hasLostOrFraudCue) {
    return buildInScopeReply(locale, "Security & Fraud", "Fraud, Disputes & Security");
  }

  const hasRefundOrChargeCue = /\b(refund|refunds|charge|charged|charges|fee|fees|dispute|disputed|overcharged)\b/i.test(
    combined
  );
  if (hasRefundOrChargeCue) {
    return buildInScopeReply(locale, "Billing & Refunds", "Disputes & Billing");
  }

  const hasTransferCue =
    /\b(transaction|transactions|tx|txn|payment|payments|pay|transfer|transfers|upi|neft|imps|rtgs|pending|declined|failed|remittance)\b/i.test(
      combined
    );
  if (hasTransferCue) {
    return buildInScopeReply(locale, "Transfers & Payments", "Transfers & Payments");
  }

  const hasGeneralBankingCue =
    /\b(bank|banking|account|accounts|login|log in|signin|sign in|password|passcode|kyc|loan|loans|balance|statement|cheque|check)\b/i.test(
      combined
    );
  if (hasGeneralBankingCue) {
    return buildInScopeReply(locale, "Account & Banking", "Account & Banking Support");
  }

  return null;
}

export function buildCustomerPortalReply(params: {
  transcript: string;
  translatedEnglish?: string | null;
  locale: CustomerLocale;
  action?: string;
  predictedIntent?: string;
  supportTeam?: string;
  calibratedConfidence?: number;
  reasonCode?: string;
}): string {
  if (isSimpleGreeting(params.transcript)) {
    return buildGreetingPrompt(params.locale);
  }
  if (
    isAbstainedOrOutOfScope({
      action: params.action,
      calibratedConfidence: params.calibratedConfidence,
      reasonCode: params.reasonCode,
    })
  ) {
    const vagueBankingReply = resolveVagueBankingFallback(
      params.transcript,
      params.translatedEnglish,
      params.locale
    );
    if (vagueBankingReply) {
      return vagueBankingReply;
    }
    return buildOutOfScopeReply(params.locale);
  }
  const { category, sector } = resolveCustomerIntentMeta(
    params.predictedIntent,
    params.supportTeam
  );
  return buildInScopeReply(params.locale, category, sector);
}
