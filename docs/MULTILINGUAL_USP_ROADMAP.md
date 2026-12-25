# Multilingual USP Roadmap (Devanagari Hindi & Marathi)

> **Status:** Design & benchmark specification only (**disabled by default**). Active production serving remains English-only `OE-CF-001` + `CAL-OE-CF-001` (`T = 1.364035`) + `POLICY-BALANCED-980` with `offline_mode=true` and `INTENTFIT_STORE_RAW_TEXT=false`.

---

## 1. v1.5 Scope — Devanagari `hi` + `mr` → EN → `OE-CF-001`

The v1.5 multilingual bridge extends IntentFit strictly to **Devanagari-script Hindi (`hi`)** and **Marathi (`mr`)** banking queries using a local, offline translation step in front of the frozen English classifier:

```text
Devanagari Input (hi / mr)
  -> Unicode Script Gate (\u0900-\u097F)
  -> Local Offline Translator (disabled by default; zero external APIs)
  -> Frozen OE-CF-001 + CAL-OE-CF-001 (T = 1.364035)
  -> POLICY-BALANCED-980 (with high-risk override: 97.0% MSP / 94.0% margin)
  -> UI renders "Translated (HI/MR -> EN)" badge + routing decision
```

### Script Detection Rule
- Trigger **only** when the utterance contains characters in the Devanagari Unicode block (`\u0900`–`\u097F`) and meets a minimum script-ratio check (rejecting pure ASCII/Latin inputs).
- Language ID (`hi` vs. `mr`) distinguishes Devanagari Hindi and Marathi locally without network calls.
- English utterances bypass the bridge completely with zero added latency.

---

## 2. Why Hinglish Is Explicitly Excluded

Romanized code-mixed **Hinglish** (e.g., *"mere account se paisa kat gaya"*) is **intentionally out of scope** for the v1.5 translation bridge:

| Risk Factor | Impact on IntentFit Routing |
| :--- | :--- |
| **Ambiguous Script Mixing** | Shares ASCII Latin characters with English banking terms and casual slang, causing unreliable language-ID triggers and accidental translation of valid English queries. |
| **Literal Idiom & Transliteration Loss** | Non-standardized spelling (*"kat gaya"*, *"katgya"*, *"nahi"*, *"nhi"*) degrades machine translation quality and alters critical banking verbs (*debit*, *refund*, *block*, *pending*). |
| **Higher Calibration Drift** | Noisy translated English shifts max-softmax probability and top-1/top-2 margin relative to `CAL-OE-CF-001` (`T = 1.364035`), increasing false-auto risk on high-risk intents. |

Hinglish queries currently route through the existing conservative English pipeline where low-confidence outputs safely fall back to `clarify_with_top_k`, `human_escalate`, or `suspected_oos_review`.

---

## 3. Guarded Architecture & Privacy Invariants (Disabled by Default)

Any future implementation of the v1.5 bridge **must** preserve every frozen IntentFit contract:

1. **Disabled by Default:** Feature-flagged off (`INTENTFIT_MULTILINGUAL_BRIDGE_ENABLED=false`). No translation model is loaded or executed unless explicitly enabled for offline evaluation.
2. **Offline Guarantee:** `offline_mode=true` remains mandatory — only local, pre-fetched translation weights (`local_files_only=True`) are permitted; external cloud translation APIs are prohibited.
3. **Zero Raw-Text Persistence (`INTENTFIT_STORE_RAW_TEXT=false`):** Neither the **raw Devanagari customer message** nor the **intermediate translated English text** is stored in PostgreSQL, SQLite, batch exports, or application logs. Only SHA-256 (or optional keyed HMAC salt) digest metadata and token/character counts are retained.
4. **Frozen API Contract:** Strictly preserves all **`13` `/api/v1` OpenAPI routes** and non-schema `/api/voice/*` routes. No breaking changes to `TriageResponse` or `POLICY-BALANCED-980` identifiers (`auto_handle`, `clarify_with_top_k`, `human_escalate`, `suspected_oos_review`).
5. **UI Transparency & Safe Abstention:**
   - Any query routed through the bridge must display a visible **`"Translated (HI/MR -> EN)"`** badge in Live Triage and Review Queue inspection views.
   - Borderline translated confidence or low translation-quality scores **must fall back to `human_escalate` or `clarify_with_top_k`** rather than `auto_handle`, and high-risk intents retain `max(preset, override)` (`97.0%` MSP / `94.0%` margin).
6. **Quarantine Compliance:** `EXP-006-HINGE`, Phase 5E semantic relevance experiments, and `data/splits/test.jsonl` (`3,080` rows) remain untouched and isolated.

---

## 4. Benchmark Fixture & Evaluation Gate

- **Fixture:** [`configs/multilingual_hi_mr_benchmark.jsonl`](../configs/multilingual_hi_mr_benchmark.jsonl)
- **Coverage:** `12` pure Devanagari queries (**6 Hindi `hi` + 6 Marathi `mr`**), zero Latin/Hinglish characters, aligned verbatim to [`configs/support_team_map.json`](../configs/support_team_map.json):
  - **Core In-Scope Banking:** `Refund_not_showing_up`, `pending_transfer`, `activate_my_card`, `change_pin`, `declined_card_payment`
  - **High-Risk Banking:** `lost_or_stolen_card`, `transaction_charged_twice`, `terminate_account`
  - **Out-of-Scope (Abstain):** weather queries in Pune (`hi`) and Mumbai (`mr`)
- **Promotion Gate (Before Enabling v1.5 by Default):**
  - High-risk recall & false-auto rate on Devanagari OOS probes must match or beat the English baseline safety bar.
  - Zero raw Devanagari or translated English leakage verified in PostgreSQL and logs.
  - End-to-end p95 latency stays within stage-demo bounds on `cuda:0` (4 GB VRAM budget).

---

## 5. v2 Target — Native Multilingual Backbone

Long-term roadmap (**v2**) replaces the two-stage translation bridge with **native multilingual fine-tuning** (`XLM-RoBERTa` or `mDeBERTa-v3`) trained on aligned multilingual BANKING77 splits (plus controlled Hinglish data only after dedicated annotation and calibration validation):

- Eliminates translation-cascade errors and second-model VRAM/latency overhead.
- Enables per-language temperature calibration and OOS energy thresholds.
- Preserves IntentFit's deterministic 4-action routing, high-risk guardrails, and zero-raw-text privacy model.
