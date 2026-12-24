# IntentFit — Phase 6A: Product Architecture & API Contracts

**Product:** IntentFit — Intelligent Fintech Support Console  
**Milestone:** Phase 6A (Architecture & contracts only — no backend/frontend implementation yet)  
**ML Foundation (preserved verbatim):** `EXP-005` (`distilbert/distilbert-base-uncased` fine-tuned on `PolyAI/banking77`), `CAL-001` (`T = 1.254235`), `support_team_map.json` (`7` teams / `3` risk tiers / `77` intents), runtime policies `POLICY-EFFICIENCY-975`, `POLICY-BALANCED-980` (default), `POLICY-STRICT-990`  
**Official test set (`data/splits/test.jsonl`):** Strictly sealed and untouched

---

## 1. Repository Audit & Environment Readiness

Audited prior to designing Phase 6:

| Component | Current Status | Notes for Phase 6 |
| --- | --- | --- |
| ML & Inference Engine | Ready | `scripts/inference.py` (`IntentFitPredictor`) + `scripts/routing/` verified offline (`55` pytest tests passing, `6.79 ms` p50 single / `0.59 ms`/query batch-16 on RTX 4050) |
| Node / npm | Ready | `node v24.19.0`, `npm 11.17.0` available locally |
| Python QA & Core | Ready | `pydantic 2.14.4`, `ruff 0.17.8`, `pytest 9.2.0` |
| Backend & Database | Updated in 6B.2 | `fastapi==0.168.4`, `uvicorn==0.58.0`, `python-multipart==0.0.37`, `httpx==0.29.0`, `sqlalchemy==2.0.59`, `alembic==1.20.1`, `psycopg[binary]==3.3.11` (PostgreSQL 18.1 local server) |
| `.gitignore` Gaps | **To update in 6C** | `*.db`/`*.sqlite`/`*.sqlite3`, `dist/`, `data/`, `checkpoints/`, `outputs/`, `.env` are already ignored; add `node_modules/` and `frontend/.env.local` in Phase 6C |
| Evaluation Artifacts | Local-only (`outputs/`) | Phase 4–5D JSON summaries live in gitignored `outputs/`; Phase 6B will export one small versioned, read-only snapshot (`configs/model_intelligence_snapshot.json`) so cloud/fresh clones show actual verified numbers without fabricating metrics |

---

## 2. Target Repository Structure & Module Responsibilities

All existing ML directories (`scripts/`, `configs/`, `checkpoints/`, `data/`, `docs/`) stay intact and untouched in behavior.

```text
IntentFit/
├── backend/
│   ├── __init__.py
│   ├── main.py              # FastAPI app, lifespan singleton loader, CORS, exception handlers
│   ├── settings.py          # Typed env config (reusing scripts/env_config.py paths)
│   ├── schemas.py           # Pydantic v2 request/response contracts (shared with TS)
│   ├── models.py            # SQLAlchemy 2.0 ORM models (JSONB, TIMESTAMPTZ, checks, FKs)
│   ├── database.py          # Pooled PostgreSQL engine, health check & session scope
│   ├── repository.py        # Parameterized CRUD for tickets, reviews, batches, policy history
│   ├── privacy.py           # Hashing, length metadata, redaction, CSV formula-injection guard
│   ├── migrations/          # Alembic migrations (0001_initial_postgresql_schema.py)
│   ├── services/
│   │   ├── inference_service.py  # Singleton IntentFitPredictor wrapper + hot policy reload
│   │   ├── batch_service.py      # CSV/JSON parsing, limits, batched inference & export
│   │   └── metrics_service.py    # Live SQLite aggregations vs read-only experimental snapshot
│   └── routers/
│       ├── health.py
│       ├── overview.py
│       ├── triage.py
│       ├── queue.py
│       ├── batches.py
│       ├── model_intelligence.py
│       └── routing_config.py
├── frontend/                # React + TypeScript + Vite + Tailwind CSS
│   ├── index.html
│   ├── package.json
│   ├── vite.config.ts       # Proxies /api -> http://127.0.0.1:8000 in dev
│   └── src/
│       ├── api/             # Typed fetch client + shared contract interfaces (types.ts)
│       ├── components/      # Layout, sidebar, status/risk badges, metric cards, charts
│       ├── pages/
│       │   ├── OverviewPage.tsx
│       │   ├── LiveTriagePage.tsx
│       │   ├── ReviewQueuePage.tsx
│       │   ├── BatchProcessingPage.tsx
│       │   ├── ModelIntelligencePage.tsx
│       │   └── RoutingConfigPage.tsx
│       └── App.tsx
├── scripts/inference.py     # Reused directly — NO duplicated model/routing logic
├── scripts/routing/         # Reused directly — policy, team map, threshold validation
├── configs/                 # Preserved policies, calibration, team map (+ snapshot JSON)
└── tests/
  - `tests/test_backend_*.py` — FastAPI TestClient integration tests (isolated `*_test` PostgreSQL DB)
```

---

## 3. System Architecture Diagram

```mermaid
flowchart LR
    UI["React + TS Console (Vite / Tailwind)"] -->|"JSON / Multipart (/api/v1)"| API["FastAPI Backend"]
    API --> Val["Pydantic v2 Validation & Privacy Layer"]
    Val --> Svc["InferenceService (Singleton, Lifespan)"]
    Svc -->|"Single or Batch Raw Text"| Pred["Existing IntentFitPredictor (EXP-005 + CAL-001)"]
    Pred -->|"Calibrated Probs + Signals + Decision"| Policy["scripts/routing/ (Team Map & Policy JSON)"]
    Val --> DB[("PostgreSQL 18 (Local / SQLAlchemy 2.0 + Psycopg 3)")]
    API --> Snap["Read-Only Model Intelligence Snapshot"]
    API -->|"Live Operational Aggregations"| DB
    Policy -.->|"Hot Policy Swap (No Weight Reload)"| Svc
```

**Design boundaries:**
- **Zero inference duplication:** FastAPI calls `scripts.inference.IntentFitPredictor` directly.
- **No automatic retraining:** Human confirmations, corrections, and reassignments are stored strictly as operational audit records (`ticket_reviews`) — they never mutate model weights, temperature, or policy files automatically.
- **Strict data separation:** API payloads tag metric origin explicitly as `evidence_source`: `"live_operational"`, `"experimental_validation"`, or `"synthetic_diagnostic"`.

---

## 4. Model Loading & Inference Concurrency Strategy

1. **Load once on startup (`lifespan`):** `InferenceService` instantiates a single `IntentFitPredictor` during FastAPI startup (`HF_HUB_OFFLINE=1`, `local_files_only=True`, `use_kernels=False`) and attaches it to `app.state.inference`. Weights are **never** loaded per request.
2. **Thread-safe GPU execution:** Inference runs through `anyio.to_thread.run_sync` guarded by a single `threading.Lock` so concurrent requests serialize cleanly on the 6 GiB RTX 4050 (avoiding CUDA OOM or race conditions) while keeping FastAPI's event loop responsive.
3. **Hot policy switching without weight reload:** Updating `Routing Configuration` swaps `predictor.policy` atomically under the same lock using a newly constructed `RoutingPolicyConfig` (`~1 ms`), preserving the loaded DistilBERT model in VRAM.
4. **Testability / offline CI:** `create_app(predictor=...)` supports dependency injection of a lightweight fake predictor in unit tests when model weights are absent, while real offline integration tests load `EXP-005` on disk.
5. **Graceful readiness:** `GET /api/v1/health` reports `model_loaded`, `device`, `policy_id`, `offline_mode`, and `db_connected` (`503` if startup failed).

---

## 5. Privacy Safeguards & Raw-Text Handling

- **Raw customer text is NOT stored by default:**
  - `INTENTFIT_STORE_RAW_TEXT` defaults to `false` in `.env` / `settings.py`.
  - On triage and batch intake, raw text exists only in memory for tokenization + forward pass.
  - Persisted ticket rows store: `text_sha256` (truncated or full SHA-256 hex for dedup/audit), `text_length_chars`, `text_word_count`, and optional `text_preview_redacted` **only when** `store_raw_text=true` is explicitly enabled (and even then, masked via simple email/card-digit/phone regex scrubbing).
- **Logging:** Structured logs never print raw customer query strings.
- **CSV export safety:** Neutralize leading `=`, `+`, `-`, `@`, `\t`, `\r` characters with a leading `'` to prevent spreadsheet formula injection.
- **No external calls:** Zero telemetry, external LLMs, or cloud API dependencies at runtime.

---

## 6. Database Schema (PostgreSQL 18 + SQLAlchemy 2.0 + Alembic) & Ticket Lifecycle

> **Architecture update (Phase 6B.2):** Replaced the originally planned SQLite store with **PostgreSQL 18**, **SQLAlchemy 2.0 ORM**, **Alembic migrations**, and the **Psycopg 3** driver (`postgresql+psycopg://...`). Connection details are supplied strictly via `DATABASE_URL` / `TEST_DATABASE_URL` in `.env` (gitignored); see [`.env.example`](../.env.example).

All timestamps use `TIMESTAMP WITH TIME ZONE` (UTC). Flexible nested payloads (`uncertainty_signals`, `prediction_metadata`, `batch_metadata`, `effective_thresholds`) use native PostgreSQL `JSONB`. Schema creation and rollback are managed exclusively via `backend/migrations/versions/0001_initial_postgresql_schema.py`.

```sql
CREATE TABLE batches (
    batch_id          TEXT PRIMARY KEY,          -- UUIDv4
    source_filename   TEXT NOT NULL,
    file_format       TEXT NOT NULL CHECK (file_format IN ('csv', 'json')),
    total_rows        INTEGER NOT NULL,
    processed_rows    INTEGER NOT NULL,
    failed_rows       INTEGER NOT NULL,
    policy_id         TEXT NOT NULL,
    high_risk_enabled INTEGER NOT NULL CHECK (high_risk_enabled IN (0, 1)),
    status            TEXT NOT NULL CHECK (status IN ('processing', 'completed', 'failed')),
    created_at        TEXT NOT NULL
);

CREATE TABLE tickets (
    ticket_id             TEXT PRIMARY KEY,      -- UUIDv4
    batch_id              TEXT NULL REFERENCES batches(batch_id),
    source                TEXT NOT NULL CHECK (source IN ('live_triage', 'batch')),
    text_sha256           TEXT NOT NULL,
    text_char_count       INTEGER NOT NULL,
    text_word_count       INTEGER NOT NULL,
    stored_text           TEXT NULL,             -- NULL unless INTENTFIT_STORE_RAW_TEXT=true
    predicted_intent      TEXT NOT NULL,
    support_team          TEXT NOT NULL,
    risk_tier             TEXT NOT NULL CHECK (risk_tier IN ('low', 'medium', 'high')),
    routing_action        TEXT NOT NULL CHECK (routing_action IN (
        'auto_handle', 'clarify_with_top_k', 'human_escalate', 'suspected_oos_review'
    )),
    reason_code           TEXT NOT NULL,
    explanation           TEXT NOT NULL,
    requires_human_review INTEGER NOT NULL CHECK (requires_human_review IN (0, 1)),
    calibrated_confidence REAL NOT NULL,
    top1_top2_margin      REAL NOT NULL,
    normalized_entropy    REAL NOT NULL,
    energy                REAL NOT NULL,
    top_k_json            TEXT NOT NULL,         -- JSON array of Top-3 candidates
    policy_id             TEXT NOT NULL,
    model_id              TEXT NOT NULL,
    temperature           REAL NOT NULL,
    status                TEXT NOT NULL CHECK (status IN (
        'auto_handled', 'pending_clarification', 'pending_human_review',
        'pending_oos_review', 'confirmed', 'corrected', 'reassigned', 'resolved'
    )),
    final_intent          TEXT NULL,
    final_team            TEXT NULL,
    created_at            TEXT NOT NULL,
    updated_at            TEXT NOT NULL
);

CREATE TABLE ticket_reviews (
    review_id      TEXT PRIMARY KEY,             -- UUIDv4
    ticket_id      TEXT NOT NULL REFERENCES tickets(ticket_id),
    decision       TEXT NOT NULL CHECK (decision IN ('confirm', 'correct', 'reassign', 'resolve')),
    previous_intent TEXT NULL,
    new_intent     TEXT NULL,
    previous_team  TEXT NULL,
    new_team       TEXT NULL,
    reviewer_note  TEXT NULL,                    -- Max 500 chars, no auto-retraining
    created_at     TEXT NOT NULL
);

CREATE TABLE routing_config_history (
    change_id         TEXT PRIMARY KEY,          -- UUIDv4
    mode              TEXT NOT NULL CHECK (mode IN ('efficiency', 'balanced', 'strict')),
    policy_id         TEXT NOT NULL,
    high_risk_enabled INTEGER NOT NULL CHECK (high_risk_enabled IN (0, 1)),
    high_risk_msp     REAL NULL,
    high_risk_margin  REAL NULL,
    applied_at        TEXT NOT NULL
);
```

Indexes: `idx_tickets_status (status, created_at DESC)`, `idx_tickets_batch (batch_id)`, `idx_tickets_action (routing_action)`, `idx_tickets_team (support_team)`, `idx_reviews_ticket (ticket_id, created_at DESC)`.

### Ticket Lifecycle

```mermaid
stateDiagram-v2
    [*] --> auto_handled: action == auto_handle
    [*] --> pending_clarification: action == clarify_with_top_k
    [*] --> pending_human_review: action == human_escalate
    [*] --> pending_oos_review: action == suspected_oos_review

    pending_clarification --> confirmed
    pending_clarification --> corrected
    pending_clarification --> reassigned
    pending_human_review --> confirmed
    pending_human_review --> corrected
    pending_human_review --> reassigned
    pending_oos_review --> corrected
    pending_oos_review --> reassigned
    pending_oos_review --> resolved

    confirmed --> resolved
    corrected --> resolved
    reassigned --> resolved
    resolved --> [*]
```

*Note:* Every suspected-OOS ticket enters `pending_oos_review` for clarification or manual review — never silent rejection or deletion.

---

## 7. API Contracts (`/api/v1`)

Base URL (local dev): `http://127.0.0.1:8000/api/v1`  
Error envelope (all `4xx`/`5xx`): `{ "error": { "code": "string", "message": "string", "details": {} } }`.

### 7.1 `GET /api/v1/health`
Returns runtime readiness:
```json
{
  "status": "ok",
  "model_loaded": true,
  "model_id": "EXP-005",
  "calibration_ref": "CAL-001",
  "device": "cuda:0",
  "offline_mode": true,
  "active_policy_id": "POLICY-BALANCED-980",
  "high_risk_protection_enabled": false,
  "store_raw_text": false,
  "db_connected": true
}
```

### 7.2 `GET /api/v1/overview`
Returns **strictly live SQLite aggregations** (zeros if no tickets processed yet — **never** seeded with fake data!):
```json
{
  "evidence_source": "live_operational",
  "active_policy_id": "POLICY-BALANCED-980",
  "total_tickets": 0,
  "auto_handled_count": 0,
  "review_queue_pending": 0,
  "suspected_oos_pending": 0,
  "resolved_count": 0,
  "automation_rate": null,
  "by_routing_action": {
    "auto_handle": 0,
    "clarify_with_top_k": 0,
    "human_escalate": 0,
    "suspected_oos_review": 0
  },
  "by_support_team": {},
  "by_risk_tier": { "low": 0, "medium": 0, "high": 0 },
  "recent_activity": []
}
```

### 7.3 `POST /api/v1/triage`
Request:
```json
{
  "text": "atm ate my crd pls help me get it bck",
  "persist_ticket": true
}
```
Validation: `text` trimmed, `1..2000` characters (`422` if blank/too long).

Response (`200 OK`) — mirrors `IntentFitPredictor.predict()` directly:
```json
{
  "ticket_id": "uuid-or-null",
  "evidence_source": "live_operational",
  "raw_text_stored": false,
  "text_sha256": "...",
  "text_char_count": 37,
  "text_word_count": 9,
  "action": "clarify_with_top_k",
  "status": "pending_clarification",
  "reason_code": "moderate_confidence_and_margin",
  "predicted_intent": "declined_cash_withdrawal",
  "support_team": "card_payments_atm",
  "risk_tier": "medium",
  "calibrated_confidence": 0.5639,
  "top1_top2_margin": 0.3528,
  "normalized_entropy": 0.3767,
  "energy": -4.743,
  "top_k_candidates": [
    { "intent": "declined_cash_withdrawal", "probability": 0.5639, "support_team": "card_payments_atm", "risk_tier": "medium" },
    { "intent": "card_swallowed", "probability": 0.211, "support_team": "fraud_disputes_security", "risk_tier": "high" },
    { "intent": "cash_withdrawal_not_recognised", "probability": 0.0532, "support_team": "fraud_disputes_security", "risk_tier": "high" }
  ],
  "requires_human_review": false,
  "explanation": "Moderate uncertainty on declined_cash_withdrawal (card_payments_atm) (conf=56.4%, margin=35.3%); present top candidates for quick clarification.",
  "limitation_note": "Single-label routing uncertainty does not guarantee detection of multi-intent or cleanly phrased ambiguous queries.",
  "policy_id": "POLICY-BALANCED-980",
  "model_id": "EXP-005",
  "temperature": 1.254235,
  "latency_ms": 6.84
}
```

### 7.4 Review Queue
- `GET /api/v1/queue?status=pending_human_review&action=&team=&risk_tier=&limit=50&offset=0`
  - Returns `{ "items": [TicketRecord], "total": int, "limit": int, "offset": int }`.
- `GET /api/v1/queue/{ticket_id}`
  - Returns `{ "ticket": TicketRecord, "reviews": [ReviewRecord] }` (`404` if missing).
- `PATCH /api/v1/queue/{ticket_id}/review`
  - Request:
    ```json
    {
      "decision": "correct",
      "new_intent": "card_swallowed",
      "new_team": null,
      "reviewer_note": "Customer indicated ATM retained the card."
    }
    ```
  - Rules: `confirm` keeps predicted intent/team; `correct` requires valid BANKING77 `new_intent` (auto-updates `final_team` from `support_team_map.json` unless `new_team` also provided); `reassign` requires valid `new_team` from the 7 teams; `resolve` marks ticket resolved (`409` on invalid state transition).
  - Returns updated `{ "ticket": TicketRecord, "review": ReviewRecord }`.

### 7.5 Batch Processing
- `POST /api/v1/batches` (`multipart/form-data`, field `file`, optional `text_column` defaulting to `"text"`)
  - Formats: `.csv` or `.json` (JSON array of strings or objects containing `text_column`).
  - Guardrails: max file size `5 MiB`, max rows `1,000`, UTF-8 decoding (`413` if oversized, `415` unsupported type, `422` missing column/malformed schema). Empty rows tracked in `failed_rows`.
  - Runs batched inference (`batch_size = 32`) via `InferenceService`, persists `batches` + `tickets`, returns `{ "batch": BatchSummary, "summary": BatchMetrics }`.
- `GET /api/v1/batches` — lists processed batches (`created_at DESC`).
- `GET /api/v1/batches/{batch_id}?action=&team=&risk_tier=&limit=100&offset=0` — batch summary + filterable ticket rows (`404` if missing).
- `GET /api/v1/batches/{batch_id}/export?format=csv|json&action=&team=&risk_tier=` — streams downloadable CSV (formula-neutralized) or JSON matching active filters.

### 7.6 Model Intelligence (Read-Only)
- `GET /api/v1/model-intelligence`
  - Serves verified historical numbers from `configs/model_intelligence_snapshot.json` (plus optional extra local summary metadata if available in `outputs/`), **strictly separated** by `evidence_source`:
    - `baseline_vs_experiments`: `EXP-001`..`EXP-006` leaderboard + selected `EXP-005` summary (`"experimental_validation"`)
    - `calibration`: `CAL-001` raw vs calibrated OOF ECE/MCE/NLL/Brier & `T = 1.254235` (`"experimental_validation"`)
    - `uncertainty_signals`: Phase 5B.1 AUROC/AUPRC/AURC table (`"experimental_validation"`)
    - `robustness_probes`: Phase 5B.2 category accuracies & OOS AUROCs (`"synthetic_diagnostic"` — clearly tagged as synthetic, NOT real traffic!)
    - `routing_optimization`: Phase 5C.2 5-fold cross-fitted metrics & illustrative cost sensitivity (`"experimental_validation"`)
    - `runtime_benchmark`: Phase 5D latency & batch consistency on RTX 4050 (`"runtime_benchmark"`)
    - `limitations`: Multi-intent blind spot, ambiguity overconfidence, typo energy shift, validation reuse caveat, sealed test set notice.

### 7.7 Routing Configuration
- `GET /api/v1/config/routing`
  - Returns active mode (`efficiency` | `balanced` | `strict`), `high_risk_protection_enabled`, effective `RoutingPolicyConfig`, all 3 available preset configs, the proposed enhanced high-risk override values (`0.970 / 0.940`), and recent `routing_config_history`.
- `PUT /api/v1/config/routing`
  - Request: `{ "mode": "balanced", "high_risk_protection_enabled": true }`
  - Loads preset JSON (`policy_efficiency_975.json` / `policy_balanced_980.json` / `policy_strict_990.json`), optionally layers the documented proposed high-risk thresholds (`high_risk_auto_min_msp = 0.970`, `high_risk_auto_min_margin = 0.940` — with explicit note that final blind evaluation is pending), swaps `predictor.policy` atomically, records change in `routing_config_history`, and returns updated config response.

---

## 8. Shared Frontend / Backend Contracts (TypeScript Mirror)

```ts
export type RoutingAction =
  | "auto_handle"
  | "clarify_with_top_k"
  | "human_escalate"
  | "suspected_oos_review";

export type RiskTier = "low" | "medium" | "high";

export type TicketStatus =
  | "auto_handled"
  | "pending_clarification"
  | "pending_human_review"
  | "pending_oos_review"
  | "confirmed"
  | "corrected"
  | "reassigned"
  | "resolved";

export type PolicyMode = "efficiency" | "balanced" | "strict";
export type EvidenceSource =
  | "live_operational"
  | "experimental_validation"
  | "synthetic_diagnostic"
  | "runtime_benchmark";

export interface TopKCandidate {
  intent: string;
  probability: number;
  support_team: string;
  risk_tier: RiskTier;
}
```

Frontend badges **always** render `EvidenceSource` clearly so live console metrics and Phase 1–5 experimental benchmarks are never conflated.

---

## 9. Artifact Management & Offline / Cloud Readiness

- **Local-first offline run:**
  - Backend reads `INTENTFIT_CHECKPOINTS_DIR`, `INTENTFIT_DATA_DIR`, and `HF_HUB_OFFLINE=1` via existing `scripts/env_config.py`.
  - Frontend builds statically to `frontend/dist/` (zero CDN fonts or external network scripts at runtime).
- **Cloud-ready path:**
  - Same FastAPI container can mount read-only `EXP-005` weights (`256 MB`) + `configs/` (including `model_intelligence_snapshot.json`) and switch `INTENTFIT_DB_PATH` to persistent disk/managed DB later without touching API routes.
  - CPU fallback works automatically when CUDA is unavailable (single-query latency will be higher than GPU; document actual CPU latency only if measured).

---

## 10. Incremental Implementation Plan (Phases 6B–6E)

Each phase ships in small, logically scoped commits (`< 600` changed lines / `< 20` files) with Ruff, pytest, and live pre-commit checks:

| Phase | Scope | Key Deliverables | Verification Gate |
| --- | --- | --- | --- |
| **6B — Backend Core & API** | Install `fastapi`, `uvicorn`, `python-multipart`, `httpx`; build `backend/` + `configs/model_intelligence_snapshot.json` | SQLite layer, privacy guard, singleton `InferenceService`, all 7 routers, `tests/test_backend_*.py` | Ruff clean, pytest passing (unit + live offline E2E), zero fake metrics |
| **6C — Frontend Foundation & Triage** | Add `node_modules/` to `.gitignore`; scaffold Vite + React + TS + Tailwind; build Overview, Live Triage, and Routing Configuration pages | Typed API client, clean fintech console shell, EvidenceSource badges | `npm run build` + `tsc --noEmit`, browser E2E check against local API |
| **6D — Operations & Intelligence UI** | Build Review Queue (confirm/correct/reassign/resolve), Batch Processing (CSV/JSON upload/filter/export), and Model Intelligence pages | Full 6-module console, chart views from verified snapshot | `npm run build`, CSV/JSON round-trip + review lifecycle check |
| **6E — Hardening & Readiness Docs** | Error-state polish, local launch script (`scripts/run_console.ps1`), deployment/offline docs, final documentation update | Updated `README.md` & `PROJECT_DOCUMENTATION.md`, end-to-end smoke check | Full pytest + Ruff + frontend build + clean Git status |

*Note:* Final blind evaluation on `data/splits/test.jsonl` remains gated separately for explicit user approval.

---

## 11. Architectural Risks, Open Decisions & Dependencies

| Risk / Decision | Impact | Mitigation / Proposed Default |
| --- | --- | --- |
| **6 GiB VRAM + tight RAM (`0.6–2.4 GiB` free)** | Concurrent GPU requests or heavy batch sizes could OOM or slow host | Serialize inference behind a single `threading.Lock`, cap batch forward chunks to `32`, allow CPU fallback via `INTENTFIT_DEVICE=cpu` |
| **Local-only `outputs/` missing on fresh clone** | Model Intelligence tab would break without `outputs/` | Generate one tiny versioned `configs/model_intelligence_snapshot.json` from verified outputs in Phase 6B |
| **Enhanced high-risk override not yet blind-tested** | `0.970 / 0.940` override is proposed, not default | Default toggle to `false` on startup; label clearly in UI as *"Proposed — pending final blind test evaluation"* |
| **Zero-auth local-first design** | Unsafe if exposed directly on public internet | Bind strictly to `127.0.0.1` by default; document reverse-proxy/auth prerequisite before any public deployment |
| **Raw-text retention UX trade-off** | Review Queue agents see `text_sha256` + predictions rather than raw message when `store_raw_text=false` | Keep `false` as default for privacy; provide explicit opt-in `.env` flag (`INTENTFIT_STORE_RAW_TEXT=true`) with regex redaction for local demos if desired |
| **Open question: `high_risk_protection` vs `strict` mode** | When `mode == strict` (`0.965 / 0.975`), `0.970 / 0.940` has higher MSP (`0.970 > 0.965`) but lower margin (`0.940 < 0.975`) | Compute `max(preset_value, override_value)` per field so enabling high-risk protection **never** relaxes a stricter preset threshold! |
| **Open question: Batch max size (`1,000` rows / `5 MiB`)** | Sufficient for hackathon demos and responsive sync API | Confirm if larger async background batches are needed (not recommended unless requested) |
