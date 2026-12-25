# IntentFit (PS-02) — Architecture & End-to-End Process Map

> NavUtkarsh 2026 Grand Finale · Team 4Prawns / NU-21 · Reliability-Aware Banking Intent Routing

---

## 1. End-to-End System Architecture

```mermaid
flowchart LR
    UI["React 19 + Vite 6 (:5173)\nPlus Jakarta Sans + JetBrains Mono\nOffline Local Fonts"] --> Proxy["Vite /api Proxy"]
    Proxy --> API["FastAPI (:8000)\n13 /api/v1 Routes\n+ /api/voice/{status,tts}"]
    API --> Inf["Singleton InferenceService\n(threading.Lock, offline cuda:0)"]
    Inf --> Model["EXP-005 DistilBERT\n+ CAL-001 (T = 1.254235)"]
    Model --> Router["Deterministic 4-Action Router\nPOLICY-BALANCED-980\n+ max(preset, override) HR Guard"]
    Router --> Actions["auto_handle | clarify_with_top_k\nhuman_escalate | suspected_oos_review"]
    API --> PG["PostgreSQL (Alembic head:\n0002_clarify_decision)\nstore_raw_text = false"]
    API -.-> TTS["Optional ElevenLabs TTS\n(Server-Side Key Only,\n503 Silent Text Fallback)"]
```

---

## 2. Clean Directory & File Map

```text
IntentFit/
├── backend/
│   ├── main.py                      # FastAPI app factory, CORS, exception handlers, router mount
│   ├── settings.py                  # Env-driven BackendSettings & max(preset, override) helper
│   ├── database.py                  # SQLAlchemy 2.0 pool & session scope
│   ├── repository.py                # PostgreSQL CRUD for tickets, reviews, batches, policies
│   ├── migrations/                  # Alembic revisions (head: 0002_clarify_decision)
│   ├── routers/
│   │   ├── health.py                # /api/v1/health, /api/v1/ready
│   │   ├── triage.py                # /api/v1/triage, /api/v1/tickets/{ticket_id}
│   │   ├── queue.py                 # /api/v1/queue, /api/v1/queue/{ticket_id}{,/review}
│   │   ├── batches.py               # /api/v1/batches{,/{batch_id},/{batch_id}/export}
│   │   ├── overview.py              # /api/v1/overview
│   │   ├── routing_config.py        # /api/v1/config/routing
│   │   ├── model_intelligence.py    # /api/v1/model-intelligence
│   │   └── voice.py                 # /api/voice/{status,tts} (include_in_schema=False)
│   └── services/
│       └── inference_service.py     # Thread-safe offline EXP-005 singleton & hot policy swap
├── configs/
│   ├── policy_{efficiency_975,balanced_980,strict_990}.json
│   ├── calibration_exp005.json      # CAL-001 (T = 1.254235)
│   ├── support_team_map.json        # 77 BANKING77 intents -> 7 teams + risk tiers
│   ├── model_intelligence_snapshot.json
│   ├── probes_{dev,eval}_{5b2,5e}.jsonl
│   ├── contrast_shortcut_benchmark.jsonl  # Isolated 24-row lexical-shortcut benchmark
│   ├── policy_contrast_guard.json         # Shadow-only short-context abstention policy
│   └── exp006_supcon_cf.yaml              # Draft counterfactual + SupCon training spec
├── docs/
│   ├── ARCHITECTURE_AND_PROCESS.md  # This architecture & process index
│   ├── PROJECT_DOCUMENTATION.md     # Living technical reference
│   ├── HANDOFF.md                   # Cross-developer handoff
│   ├── phase0_environment.md ... phase6a_architecture.md
│   └── assets/                      # Verified evaluation charts & UI captures
├── frontend/
│   ├── index.html                   # Offline local font preloads (zero CDN calls)
│   ├── public/fonts/                # plus-jakarta-sans-latin.woff2, jetbrains-mono-latin.woff2
│   ├── vite.config.ts               # /api -> http://127.0.0.1:8000 proxy
│   └── src/
│       ├── App.tsx                  # Route switcher (6 core modules + Settings)
│       ├── index.css                # Tailwind v4 @theme, @font-face, .orb-grid-backdrop
│       ├── api/                     # client.ts, types.ts, uiCache.ts, client.test.ts
│       ├── hooks/                   # useVoiceTriage.ts, useVoiceAgent.ts, useAppSettings.ts (+ tests)
│       ├── components/
│       │   ├── canvas/              # ModelStreamCanvas.tsx, ParticleSphereCore.tsx
│       │   ├── common/              # AppShell.tsx, Badges.tsx, StateViews.tsx, uiTokens.ts
│       │   └── overlays/            # BreakdownDrawer.tsx, DatasetExplainer.tsx, KpiStripOverlay.tsx, OverlayContext.tsx
│       └── pages/
│           ├── OverviewPage.tsx
│           ├── LiveTriagePage.tsx
│           ├── ReviewQueuePage.tsx
│           ├── BatchProcessingPage.tsx
│           ├── ModelIntelligencePage.tsx
│           ├── RoutingConfigPage.tsx
│           └── SettingsPage.tsx
├── scripts/
│   ├── activate.ps1                 # Loads .env & workspace-isolated cache env vars
│   ├── env_config.py                # Portable relative path resolver
│   ├── inference.py                 # Offline IntentFitPredictor wrapper
│   ├── routing/                     # Deterministic 4-action routing policy engine
│   ├── training/                    # Data & label-map helpers
│   ├── eval_blind_test.py           # Portable reproducible blind test runner (test.jsonl)
│   └── eval_contrast_ablation.py    # Isolated lexical-shortcut shadow ablation runner
├── tests/                           # 84 pytest tests (including test_voice_tts.py)
├── checkpoints/                     # (gitignored) EXP-001 & EXP-005 model weights
├── data/splits/                     # (gitignored except label_map.json) train/val/test.jsonl
└── outputs/                         # (gitignored) final_blind_eval/, ablation_contrast/, audit/
```

---

## 3. Phase-by-Phase Process Timeline

| Phase | Scope | Key Artifact / Measured Result |
|---|---|---|
| **Phase 0** | Environment, Python 3.11 `.venv`, CUDA, offline caches | [phase0_environment.md](phase0_environment.md) |
| **Phase 1** | BANKING77 (`77` intents) EDA & stratified split rules | [phase1_dataset_analysis.md](phase1_dataset_analysis.md) (`train=8,002`, `val=2,001`, `test=3,080`) |
| **Phase 2** | Baseline `EXP-001` DistilBERT fine-tuning | [phase2_baseline_report.md](phase2_baseline_report.md) |
| **Phase 3** | Error, calibration & confidence-margin analysis | [phase3_error_analysis.md](phase3_error_analysis.md) |
| **Phase 4** | Continued fine-tuning & `EXP-005` selection | [phase4_model_improvement.md](phase4_model_improvement.md) |
| **Phase 5A–5B** | `CAL-001` temperature scaling & uncertainty/OOS probes | `T = 1.254235`, `energy_q98 = -4.3022` |
| **Phase 5C–5D** | Routing threshold optimization & preset export | `POLICY-EFFICIENCY-975`, `POLICY-BALANCED-980`, `POLICY-STRICT-990` |
| **Phase 5E** | Semantic relevance guardrail study (**quarantined**) | [phase5e_semantic_relevance_report.md](phase5e_semantic_relevance_report.md) — not wired into production |
| **Phase 6A–6B** | FastAPI + PostgreSQL + Alembic `0002_clarify_decision` | `13` `/api/v1` endpoints, `store_raw_text=false` |
| **Phase 6C–6E** | React 19 console (6 modules + Settings), voice agent, offline fonts, edge cases | `413`/`415`/`422`, concurrent bursts, CSV/JSON export parity |
| **Final Blind Eval** | Single approved evaluation on sealed `data/splits/test.jsonl` (`3,080` rows) | `outputs/final_blind_eval/blind_test_report.json`: `92.08%` acc, `0.9209` Macro-F1, `0.0208` calibrated ECE (`79.48%` auto-coverage / `97.88%` auto intent acc / `1` HR residual error with `POLICY-BALANCED-980` + HR override) |
| **Isolated Ablation** | Lexical-shortcut study (`"Debit"`, `"Pin"`, `"I want apple"`, `"I want Google"`) | `outputs/ablation_contrast/contrast_ablation_report.json`: shadow false-auto rate `43.75%` -> `12.50%`, stub abstention `62.5%` -> `100.0%` |

---

## 4. API Surface & Frontend View Map

| UI Module | Primary Backend Endpoints | Notes |
|---|---|---|
| **Operational Overview** | `GET /api/v1/overview`, `GET /api/v1/queue`, `GET /api/v1/model-intelligence` | Orb topology, grid backdrop, drawers, KPI overlay, auto-sync |
| **Live Triage** | `POST /api/v1/triage`, `GET /api/v1/tickets/{ticket_id}`, `POST /api/voice/tts` | Presets (incl. stubs/traps), Top-3 card, trace panel, STT + grounded ElevenLabs/fallback reply |
| **Review Queue** | `GET /api/v1/queue`, `GET /api/v1/queue/{ticket_id}`, `PATCH /api/v1/queue/{ticket_id}/review` | `confirm`, `correct`, `reassign`, `request_clarification`, `resolve`; redacted SHA-256 notice |
| **Batch Processing** | `POST /api/v1/batches`, `GET /api/v1/batches`, `GET /api/v1/batches/{batch_id}{,/export}` | Drag-and-drop CSV/JSON (`<= 5 MiB`, `<= 1,000` rows), formula-safe exports |
| **Model Intelligence** | `GET /api/v1/model-intelligence` | 6 tabs, `EXP-001`–`EXP-006` leaderboard, loss curves, limitation cards |
| **Routing Configuration** | `GET /api/v1/config/routing`, `PUT /api/v1/config/routing` | Hot-swappable policies + `max(preset, override)` high-risk switch |
| **Settings** | `GET /api/v1/health`, `GET /api/voice/status` | Client `localStorage` prefs (mic, locale, tone, motion, refresh cadence, cache) + read-only guardrails |

---

## 5. Non-Negotiable Guardrails & Quarantine

- **Frozen ML artifacts:** Do not modify `EXP-005` weights, `CAL-001` (`T = 1.254235`), or `data/splits/test.jsonl` (`3,080` rows).
- **Quarantine:** Phase 5E / Chat A semantic experiments remain strictly out of `backend/` and `scripts/routing/`.
- **Privacy:** `INTENTFIT_STORE_RAW_TEXT=false` (`stored_text = null`, SHA-256 hash + length metadata only). Optional `INTENTFIT_HASH_SALT` switches `hash_customer_text()` to keyed HMAC-SHA256 (`backend/privacy.py`). `ELEVENLABS_API_KEY` is server-side only and never exposed in browser bundles.
- **Guardrail Tests:** `tests/test_guardrails_quarantine.py` verifies AST import bans, frontend secret isolation, HMAC salt behavior, non-blocking contrast probe checks, and `.githooks/pre-commit` bulk-change limits (`600` lines / `20` files).
- **OpenAPI contract:** `/api/v1/*` stays strictly at `13` documented paths; `/api/voice/{status,tts}` is mounted with `include_in_schema=False`.
- **Git hygiene:** `.githooks/pre-commit` enforces `< 600` changed lines and `< 20` files per commit. Never commit `.env`, `.venv`, `checkpoints/`, `data/splits/{train,val,test}.jsonl`, or `outputs/`.

---

## 6. Clean Startup & Verification Runbook

```powershell
# Terminal 1 — FastAPI Backend (http://127.0.0.1:8000)
. .\scripts\activate.ps1
.\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — React + Vite Frontend (http://127.0.0.1:5173)
cd frontend
npm run dev

# Verification Gate (from repo root)
ruff check .
pytest -q
cd frontend
npm run typecheck
npm test -- --run
npm run build
```
