# Gritzo

Offline-first banking support intent classification, calibrated uncertainty routing, and multilingual voice-triage console built on **DistilBERT**, **BANKING77**, and **IndicTrans2** for the **NavUtkarsh 2026 Grand Finale · Problem Statement PS-02 (Team 4Prawns / NU-21)**.

![Offline Ready](https://img.shields.io/badge/Inference-Offline%20cuda%3A0-0d9488)
![Active Model](https://img.shields.io/badge/Model-OE--CF--001%20%2B%20CAL--OE--CF--001-d4af37)
![API Contract](https://img.shields.io/badge/OpenAPI-13%20%2Fapi%2Fv1%20routes-0f766e)
![Privacy](https://img.shields.io/badge/Privacy-raw__text__stored%3Dfalse-1e293b)

---

## System Architecture

```mermaid
flowchart LR
    subgraph UI["Browser Console (React 19 · Vite 6 · Tailwind CSS 4)"]
        Pages["Admin Ops (/): BootSplash · Overview · Live Triage\nReview Queue · Batch Processing · Model Intelligence\nRouting Config · Settings"]
        Portal["Customer Portal (/customer)\nChat UI · Animated Orb · Live SSE Queue\n77-Intent Sector Mapper · English TTS"]
        Voice["Voice Loop (useVoiceTriage + useVoiceAgent)\nWeb Speech ASR (hi-IN / mr-IN / en-IN)\n3-Part Reply · Anti-Feedback TTS"]
        Pages <--> Voice
        Portal <--> Voice
    end

    subgraph API["FastAPI Backend (127.0.0.1:8000)"]
        V1["13 /api/v1 OpenAPI Routes\nPOLICY-BALANCED-980 · HR Override"]
        VTTS["Non-Schema /api/voice/*\n/turn (IndicTrans2) · /tts · /status"]
        PRIV["Privacy Gate\nGRITZO_STORE_RAW_TEXT=false\nSHA-256 / Optional HMAC Salt"]
        DB["PostgreSQL (Alembic 0002)\nSQLite Test Support"]
        V1 --> PRIV --> DB
    end

    subgraph ML["Local Offline Inference (cuda:0)"]
        MT["DevanagariBridge (Opt-In)\nai4bharat/indictrans2-indic-en-dist-200M"]
        MOD["DistilBERT (OE-CF-001)\nSHA-256 Verified · local_files_only"]
        CAL["Temperature Calibration\nCAL-OE-CF-001 (T = 1.364035)"]
        MT --> MOD --> CAL
    end

    Pages -- "/api/v1/* (Vite proxy)" --> V1
    Voice -- "POST /api/voice/turn" --> VTTS
    VTTS --> ML
    V1 --> ML
    CAL -- "4-Action Routing Decision" --> V1
```

### End-to-End Data Flow
1. **Admin Ops (`/`) vs. Customer Portal (`/customer`):**
   - **Admin Ops (`/`):** `BootSplash`, `OverviewPage` (monochrome fine-line semicircular sweep with continuous `requestAnimationFrame` rolling, mouse-wheel scrubbing, and context-triggered glass cards), `LiveTriagePage`, `ReviewQueuePage`, `BatchProcessingPage`, `RoutingConfigPage`, `ModelIntelligencePage`, `SettingsPage`, and `DatasetExplainer` run offline using bundled local **Plus Jakarta Sans** and **JetBrains Mono** `.woff2` fonts (`frontend/public/fonts/`).
   - **Customer Portal (`/customer`):** `CustomerPortalPage` provides a clean dark-mode chat interface with a reactive voice/triage orb, `hi-IN` / `mr-IN` / `en-IN` input + Devanagari auto-detection, live SSE queue updates (`/api/voice/queue/stream`), safe sector-forwarding replies via `customerIntentMap.ts` (hiding internal confidence %, entropy, OOS energy, and `bridge_status`), and English TTS playback.
2. **Voice → ASR → IndicTrans2 → Routing → TTS Loop:** `useVoiceTriage` captures microphone audio via Web Speech ASR (`hi-IN`, `mr-IN`, `en-IN`, `en-US`, `en-GB`) and dispatches finalized transcripts to `POST /api/voice/turn`. When `GRITZO_MULTILINGUAL_BRIDGE_ENABLED=true` and Devanagari script is detected, `DevanagariBridge` (`IndicTrans2Translator` using `ai4bharat/indictrans2-indic-en-dist-200M`) translates Hindi/Marathi to English before scoring; otherwise it fails closed to `human_escalate` (`bridge_status: "degraded_offline"`). `useVoiceAgent` speaks the grounded reply via female browser TTS (`rate: 0.98`, `pitch: 1.02`) or optional ElevenLabs `/api/voice/tts`, pausing ASR during `utter.onstart` → `utter.onend` to prevent self-hearing loops.
3. **API & Persistence:** FastAPI serves `13` OpenAPI `/api/v1` endpoints, applies deterministic 4-action routing (`auto_handle`, `clarify_with_top_k`, `human_escalate`, `suspected_oos_review`), stores only SHA-256 (or optional keyed HMAC) metadata when `GRITZO_STORE_RAW_TEXT=false` / `INTENTFIT_STORE_RAW_TEXT=false`, and persists tickets, reviews, batches, and policy state in PostgreSQL (`alembic upgrade head` → `0002_clarify_decision`).
4. **Inference & Calibration:** Runs `distilbert/distilbert-base-uncased` checkpoint `OE-CF-001` offline on `cuda:0` with SHA-256 verification and temperature scaling `CAL-OE-CF-001` (`T = 1.364035`).

---

## Repository Structure

```text
Gritzo/ (repo: IntentFit)
├── .githooks/                # Versioned pre-commit hook (600 lines / 20 files guard)
├── backend/                  # FastAPI app, routers, services, privacy & Alembic migrations
├── configs/                  # Routing presets, calibration JSONs & quarantined research specs
├── docs/                     # Architecture map, handoff & phase 0–6A reports
├── frontend/                 # React 19 + TypeScript + Vite 6 + Tailwind CSS 4 console
├── notebooks/                # Exploration notebooks
├── scripts/                  # Training, calibration, routing, hooks & offline utilities
├── tests/                    # Backend, ML, privacy, voice & quarantine pytest suite
├── .env.example              # Environment variable template (never commit .env)
├── .gitignore                # Excludes weights, .env, .venv, caches & data/ splits
├── alembic.ini               # Alembic migration configuration
├── pyproject.toml            # Ruff & pytest configuration
├── requirements-backend.txt  # FastAPI, SQLAlchemy, Alembic & Psycopg pins
├── requirements-dev.txt      # Lint & test dependencies
├── requirements-lock.txt     # Locked ML/runtime dependencies
├── requirements.txt          # Core ML dependencies
└── README.md
```

> **Out of Git by design:** Model weights/checkpoints (`checkpoints/`), `.env`, `.venv/`, `.cache/`, `outputs/`, `pyre.toml`, `frontend/node_modules/`, `frontend/dist/`, and dataset splits including sealed **`data/splits/test.jsonl` (`3,080` rows)** are strictly excluded by `.gitignore`.

---

## Quickstart (Local Offline Setup)

### 1. Environment & Backend (`127.0.0.1:8000`)

```powershell
python -m venv .venv
Copy-Item .env.example .env
. .\scripts\activate.ps1

# Install ML + backend dependencies
pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -r requirements-backend.txt

# Enable workspace Git pre-commit hook
.\scripts\install_hooks.ps1

# Fetch base offline resources & run PostgreSQL migrations
# (Set DATABASE_URL and TEST_DATABASE_URL in local .env first)
python scripts/fetch_base_resources.py
python scripts/verify_env.py
alembic upgrade head

# Start FastAPI backend
.\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000
```

### 2. Frontend Console (`127.0.0.1:5173`)

```powershell
cd frontend
npm ci
npm run dev   # Proxies /api to http://127.0.0.1:8000
```

### 3. Live Readiness & Voice Check

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/v1/ready
(Invoke-RestMethod http://127.0.0.1:8000/openapi.json).paths.PSObject.Properties.Name.Count  # Expect: 13
Invoke-RestMethod http://127.0.0.1:8000/api/voice/status
```

- **Zero-key Voice Mode:** Browser `window.speechSynthesis` works offline with no API keys (natural female voice ranking, `rate: 0.98`, `pitch: 1.02`, configurable in **Settings** and persisted in `localStorage`).
- **Optional ElevenLabs TTS:** Set `ELEVENLABS_API_KEY`, `ELEVENLABS_VOICE_ID`, and `ELEVENLABS_MODEL_ID` in local `.env` (server-side only; keys are never bundled into `frontend/`). When unset or unavailable, `/api/voice/tts` returns `503` and the UI falls back cleanly to browser TTS / grounded text.

---

## Routing Policy, Calibration & Guardrails

| Component | Active Setting / Policy |
| :--- | :--- |
| **Active Model & Calibration** | `OE-CF-001` + `CAL-OE-CF-001` (`T = 1.364035`), `offline_mode=true`, `cuda:0` |
| **Routing Policy** | `POLICY-BALANCED-980` (`auto_min_msp = 0.92`, `auto_min_margin = 0.85`, `clarify_min_msp = 0.55`, `clarify_min_margin = 0.25`, `oos_energy_threshold = -4.3022`) |
| **High-Risk Override** | Enabled (`max(preset, override)` → **`97.0%` MSP / `94.0%` margin**) |
| **Quarantined Assets** | `EXP-006-HINGE` and Phase 5E semantic relevance / unverified overrides are **blocked from active inference** (enforced by `tests/test_guardrails_quarantine.py`) |
| **Instant Rollback** | Set `INTENTFIT_MODEL_PROFILE=exp005` in env and restart `:8000` to revert to **`EXP-005` + `CAL-001` (`T = 1.254235`)** |
| **Privacy & Batch Limits** | `GRITZO_STORE_RAW_TEXT=false` / `INTENTFIT_STORE_RAW_TEXT=false` (`raw_text_stored=false`), optional `INTENTFIT_HASH_SALT` HMAC metadata, `<= 5 MiB` / `<= 1,000` rows per batch, formula-safe CSV/JSON exports |

### Frozen `13`-Route `/api/v1` OpenAPI Contract
- Health & Readiness: `GET /api/v1/health`, `GET /api/v1/ready`
- Triage & Tickets: `POST /api/v1/triage`, `GET /api/v1/tickets/{ticket_id}`
- Overview & Queue: `GET /api/v1/overview`, `GET /api/v1/queue`, `GET /api/v1/queue/{ticket_id}`, `PATCH /api/v1/queue/{ticket_id}/review`
- Batches: `POST /api/v1/batches`, `GET /api/v1/batches`, `GET /api/v1/batches/{batch_id}`, `GET /api/v1/batches/{batch_id}/export`
- Intelligence & Config: `GET /api/v1/model-intelligence`, `GET /api/v1/config/routing`, `PUT /api/v1/config/routing`
- Non-schema optional voice routes (`include_in_schema=False`): `GET /api/voice/status`, `POST /api/voice/tts`, `POST /api/voice/turn`

---

## Evaluation Snapshot & Known Caveats

Results from the sealed `data/splits/test.jsonl` (`3,080` rows) parity benchmark (`outputs/integration/parity_benchmark.json`) under **`POLICY-BALANCED-980` (with high-risk override)** on `cuda:0`:

| Metric | `OE-CF-001 + CAL-OE-CF-001` (Active) | `EXP-005 + CAL-001` (Rollback) |
| :--- | :---: | :---: |
| **Accuracy** | **92.76%** | 92.08% |
| **Macro-F1** | **92.77%** | 92.09% |
| **Top-3 Recall** | **97.69%** | 97.24% |
| **Calibrated ECE (15-bin)** | **0.0148** | 0.0208 |
| **Auto-Handle Coverage** | **82.24%** | 79.48% |
| **Auto Intent / Team Accuracy** | 97.59% / 99.33% | 97.88% / 99.51% |
| **Homonym OOS Traps Auto-Routed** (`8` probes) | **0 / 8** | 4 / 8 |
| **Batch-32 Throughput** | **914.1 QPS** | 886.3 QPS |
| **Single-Query Latency p50 (p95)** | **5.36 ms** (5.58 ms) | 5.36 ms (5.74 ms) |
| **Peak VRAM (`cuda:0`)** | 352.2 MiB | 351.3 MiB |

### Honest Known Caveats
- **1-Word Bare Stubs:** Ultra-short single-word triggers such as `"Debit"` or `"Pin"` can still bypass review as high-confidence lexical-shortcut `auto_handle` predictions.
- **English-Centric Model:** Trained on English `PolyAI/banking77`; code-mixed or Hinglish queries may produce lower confidence or higher escalation rates.
- **Single-Label Taxonomy:** Each utterance maps to one of `77` intents; multi-intent messages are not split automatically.

---

## Testing & Verification

Latest verified gate outputs on branch `chore/finale-handoff-tejas`:

```powershell
# Backend lint & tests (repo root)
.\.venv\Scripts\ruff.exe check .   # All checks passed! (exit 0)
.\.venv\Scripts\pytest.exe -q       # 100 passed in 20.36s (exit 0)

# Frontend typecheck, unit tests & production build
cd frontend
npm run typecheck                   # 0 errors (exit 0)
npm test -- --run                   # 11 test files, 55 passed in 680ms (exit 0)
npm run build                       # 56 modules transformed, built in 1.73s (exit 0)
```

### Live `/api/voice/turn` Routing Verification (`cuda:0` · `GRITZO_MULTILINGUAL_BRIDGE_ENABLED=true`)

| Locale / Case | Input | `bridge_status` | `translated_english` | Predicted Intent (`conf`) | Action |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `eng_Latn` | `"I lost my debit card"` | `fallback_raw` | `None` | `lost_or_stolen_card` (`0.9536`) | `clarify_with_top_k` |
| `hin_Deva` | `"मेरा कार्ड खो गया है, कृपया इसे तुरंत ब्लॉक करें"` | `ok` | `"Please block my card immediately it is lost."` | `lost_or_stolen_card` (`0.8963`) | `clarify_with_top_k` |
| `mar_Deva` | `"माझे कार्ड हरवले आहे, कृपया ते ताबडतोब ब्लॉक करा"` | `ok` | `"Please block my card immediately if it is lost."` | `lost_or_stolen_card` (`0.8215`) | `clarify_with_top_k` |
| `OOS` (`hin_Deva`) | `"मुझे सेब चाहिए।"` | `ok` | `"I want apples."` | `request_refund` (`0.064`) | `human_escalate` |

---

## Teammate Handoff Pointers

- **Main Repository:** `https://github.com/Tejas-H01/IntentFit.git`
- **Portable Mirror:** `https://github.com/Tejas-H01/IntentFit-Portable-.git`
- **Offline `sujal/` Bundle (`ai4bharat/indictrans2-indic-en-dist-200M`):**
  - Extract the cached HuggingFace snapshot (`d66a2122ad6d28184f3dc3797b652bd80ae3f65f`, `1.84 GB`, `15` files) into:
    `.cache\huggingface\hub\models--ai4bharat--indictrans2-indic-en-dist-200M\snapshots\d66a2122ad6d28184f3dc3797b652bd80ae3f65f`
  - Set `offline_mode=true`, `GRITZO_MULTILINGUAL_BRIDGE_ENABLED=true`, and `GRITZO_STORE_RAW_TEXT=false` in local `.env` (never commit `.env`, `.cache/`, or `sujal/`).

### Documentation
- [Architecture & Process Map](docs/ARCHITECTURE_AND_PROCESS.md) · [Handoff Guide](docs/HANDOFF.md) · [Project Documentation](docs/PROJECT_DOCUMENTATION.md) · [Phase 6A API Architecture](docs/phase6a_architecture.md)
- Phase Reports: [Phase 0 Environment](docs/phase0_environment.md) · [Phase 1 Dataset](docs/phase1_dataset_analysis.md) · [Phase 2 Baseline](docs/phase2_baseline_report.md) · [Phase 3 Errors](docs/phase3_error_analysis.md) · [Phase 4 Improvement](docs/phase4_model_improvement.md) · [Phase 5A Calibration](docs/phase5a_calibration_report.md) · [Phase 5B Uncertainty](docs/phase5b_uncertainty_report.md) · [Phase 5E Semantic Relevance](docs/phase5e_semantic_relevance_report.md)

### Contributing Workflow
- Install `.githooks/pre-commit` (`.\scripts\install_hooks.ps1` or `git config core.hooksPath .githooks`), which monitors commits at **≥ 600 changed lines** or **≥ 20 files**.
- Work on feature branches against `https://github.com/Tejas-H01/IntentFit.git`, keep `main` untouched (no force-push), never commit weights/secrets/splits, and run all 5 verification gates before merging via PR.
