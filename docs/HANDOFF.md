# IntentFit — Comprehensive Project Handoff

**Last verified:** 2026-12-24 · **Repository:** `https://github.com/Tejas-H01/IntentFit.git` · **Branch:** `main` · **HEAD:** `62ff8bb` (clean working tree)  
**Companion living doc:** [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md) — cross-reference phase reports instead of duplicating raw logs.  
**Sealed data rule:** `data/splits/test.jsonl` (`3,080` rows) has **never** been opened, inspected, or evaluated.

---

## 1. Project Context

- **Competition:** NavUtkarsh 2026 Grand Finale — **PS-02** (financial customer support intent classification).
- **Mandatory resources (confirmed by organizers in Phase 0):**
  - **Dataset:** `PolyAI/banking77` (`https://huggingface.co/datasets/PolyAI/banking77`) — `77` intents. Validation must come exclusively from public `train`; public `test` is reserved strictly for final blind evaluation.
  - **Base model & tokenizer:** `distilbert/distilbert-base-uncased` (`https://huggingface.co/distilbert/distilbert-base-uncased`). No organizer-provided checkpoints, custom splits, or externally fine-tuned BANKING77 models are used.
- **Problem & users:** Fintech support teams receive short natural-language queries across overlapping intents (cards, payments, ATM, disputes, transfers, top-ups, FX, KYC). Target users are support-operations leads, triage agents reviewing escalated tickets, and ML engineers monitoring reliability.
- **Reliability-aware philosophy:** Rather than treating raw softmax scores as truth, IntentFit pairs a calibrated fine-tuned classifier with uncertainty signals, an out-of-scope (`OOS`) energy guardrail, risk-tier thresholds, and human-in-the-loop review queues — **never** silently rejecting suspected OOS messages or presenting confidence as measured accuracy.
- **Differentiating features:** Temperature calibration (`CAL-001`), parameter-free routing (`auto_handle`, `clarify_with_top_k`, `human_escalate`, `suspected_oos_review`), 7-team / 3-risk operational mapping, hot-swappable policy engine with optional high-risk protection, privacy-first PostgreSQL persistence (raw text unstored by default), CSV/JSON batch triage with formula-injection protection, and provenance-tagged Model Intelligence dashboard.

---

## 2. Development Progress (Phase 0 – Phase 6C & Phase 5E)

*Status legend: **Done** = committed & pushed on `main`; **Partial** = core done with documented pending item; **Pending** = not started.*

| Phase | Objective | Key Implementation / Files | Decisions & Measured Results | Status & Commits |
| --- | --- | --- | --- | --- |
| **Init** | Repo bootstrap | `README.md`, `.gitignore` | Clean initial setup, zero secrets/weights | **Done** (`496c01b`) |
| **0** | Offline ML env & base cache | `.env.example`, `scripts/env_config.py`, `scripts/activate.ps1`, `scripts/fetch_base_resources.py`, `scripts/verify_env.py`, `requirements.txt`, `requirements-lock.txt`, [phase0_environment.md](phase0_environment.md) | Isolated caches on `E:` (low `C:`); `torch 2.11.0+cu128` + `transformers 5.27.1`; offline `local_files_only=True` verified | **Done** (`81f3e4d`) |
| **1** | Train-only EDA & split | `scripts/prepare_data.py`, `scripts/eda/`, `scripts/eda_banking77.py`, `notebooks/01_dataset_exploration.ipynb`, `pyproject.toml`, `requirements-dev.txt`, [phase1_dataset_analysis.md](phase1_dataset_analysis.md) | `StratifiedShuffleSplit` 80:20 (`seed=42`); `5.34×` imbalance; max `98` tokens; Ruff & pytest configured | **Done** (`0907dac`, `72f744f`, `6bb4609`, `1400931`) |
| **2** | Unaugmented baseline | `configs/baseline_distilbert.json`, `scripts/training/`, `scripts/train_baseline.py`, `tests/test_training_utils.py`, [phase2_baseline_report.md](phase2_baseline_report.md) | `EXP-001` (3 ep, `lr=2e-5`, FP16): Val Acc `0.8236`, Macro-F1 `0.7932`, `353` errors, `2` zero-F1 classes, `107.3s`, `1,317.6 MiB` VRAM | **Done** (`a9b4cb9`, `31f2120`, `8a06ba3`, `48e3cbc`) |
| **3** | Error & calibration audit | `scripts/error_analysis/`, `scripts/analyze_baseline_errors.py`, `tests/test_error_analysis.py`, [phase3_error_analysis.md](phase3_error_analysis.md) | `ECE=0.3798` (severely under-confident), `NLL=1.0987`, `71.10%` errors in Top-3, `5.9×` margin separation | **Done** (`00dfe36`, `7b9124a`, `8ac91ca`) |
| **4** | Controlled ablations | `.githooks/pre-commit`, `scripts/check_commit_size.py`, `scripts/run_experiments.py`, `configs/phase4_experiments.json`, `scripts/training/experiments.py`, `comparison_plots.py`, [phase4_model_improvement.md](phase4_model_improvement.md) | `EXP-001`–`EXP-006` run sequentially; **`EXP-005` selected** (`Acc=0.9155`, `Macro-F1=0.9154`, `0` zero-F1, `169` errors); `EXP-006` rejected | **Done** (`fc651de`, `0ec6548`, `06d2ccd`, `5aa6c1a`, `8051146`, `edcc2ac`, `6e3d0b9`) |
| **5A** | Post-hoc calibration | `scripts/calibration.py`, `configs/calibration_exp005.json`, `tests/test_calibration.py`, [phase5a_calibration_report.md](phase5a_calibration_report.md) | **`CAL-001`**: 5-fold NLL temp scaling (`T_final=1.254235`), OOF `ECE 0.0415→0.0287`, `NLL 0.3767→0.3498`, `0` rank changes | **Done** (`0156683`, `6619f85`, `a8b1347`) |
| **5B** | Uncertainty & OOS probes | `scripts/uncertainty/`, `scripts/eval_uncertainty_5b1.py`, `scripts/eval_probes_5b2.py`, `configs/probes_{dev,eval}_5b2.jsonl`, [phase5b_uncertainty_report.md](phase5b_uncertainty_report.md) | `margin` (`AUROC=0.9109`) + `msp` (`AUPRC=0.5031`) beat LR combiners; `energy` caught crypto staking (`-6.0431` vs control max `-6.4370`) | **Done** (`5552cde`, `0f19b71`, `e7d073c`, `7b9eb19`) |
| **5C.1** | Deterministic router | `scripts/routing/policy.py`, `scripts/eval_routing_5c1.py`, `configs/routing_policy_exp005.json`, `tests/test_routing_policy.py` | 4-action engine; `ROUTE-CONSERVATIVE`: `85.21%` cov, `97.30%` acc, `72.78%` error catch | **Done** (`224d6bc`, `2e81d52`, `33d082b`) |
| **5C.2** | Optimizer & team map | `configs/support_team_map.json`, `scripts/routing/support_teams.py`, `optimization.py`, `scripts/eval_routing_5c2.py` | 7 teams / 3 risk tiers; 5-fold OOF `energy_guarded@98`: `82.36%` cov, `98.18%` intent acc, `99.39%` team acc, `-47.1%` cost/1k | **Done** (`3d02032`, `32a6331`, `b4157f0`, `6faa436`) |
| **5D** | Runtime integration | `scripts/export_policies_5d.py`, `scripts/inference.py`, `configs/policy_*.json`, `tests/test_inference_integration.py` | `suspected_oos_review` unified; `0/6,003` parity mismatches; `IntentFitPredictor` offline `p50=6.79 ms` single / `0.59 ms`/q batch-16 | **Done** (`df88076`, `2c7a072`, `35c0602`, `a114612`) |
| **6A** | Architecture & contracts | [phase6a_architecture.md](phase6a_architecture.md) | Stack, API contracts, privacy defaults, incremental roadmap (SQLite later upgraded to PG in 6B.2) | **Done** (`a982c28`) |
| **6B.1** | FastAPI foundation | `requirements-backend.txt`, `backend/main.py`, `settings.py`, `schemas.py`, `services/inference_service.py`, `routers/health.py` | Singleton `IntentFitPredictor`, hot swap, uniform error envelope, sanitized `422`s | **Done** (`67f5176`, `0a895e5`) |
| **6B.2** | PostgreSQL & Live Triage | `backend/database.py`, `models.py`, `privacy.py`, `repository.py`, `migrations/0001_*`, `routers/triage.py`, `.env.example` | Replaced SQLite with PG 18.1 + SQLAlchemy 2.0 + Alembic + Psycopg 3; `store_raw_text=false` default | **Done** (`4336cd7`, `24c2e45`, `af493b5`, `26bbc33`, `df4711a`) |
| **6B.3** | Operational features | `migrations/0002_*`, `routers/{queue,batches,overview,routing_config}.py`, `services/{batch,metrics}_service.py` | Review queue, CSV/JSON batch (`5 MiB`/`1,000` rows), live PG overview, persisted policy restore | **Done** (`d513338`, `d411203`, `613b552`, `19a21f9`, `599e63e`) |
| **6B.4–5** | Model Intel & verification | `scripts/build_model_intelligence_snapshot.py`, `configs/model_intelligence_snapshot.json`, `routers/model_intelligence.py`, `scripts/export_openapi.py` | Reproducible snapshot (`missing_artifacts=[]`, SHA-256 `5945be62...`); `openapi.json` gitignored; API latency `p50=9.16 ms` | **Done** (`15b055c`, `b234154`, `caffecb`, `18551d7`) |
| **6C.1–2** | Frontend console & E2E | `frontend/` (React 19, TS 5.8, Vite 6.4, Tailwind 4.1, Vitest 5.1), `docs/assets/phase6c_*.png` | All 6 pages verified live (`0` console errors, `38/38` HTTP `200`); `.env` precedence fix; **direct browser `<input type="file">` pending manual check** | **Partial** (`b71fbfe`..`a301cbb`) |
| **5E** | Semantic relevance study | `scripts/relevance/{scorers,embeddings,plots}.py`, `scripts/eval_relevance_5e.py`, `configs/probes_{dev,eval}_5e.jsonl`, `tests/test_relevance_scorers.py`, [phase5e_semantic_relevance_report.md](phase5e_semantic_relevance_report.md) | Lexical shortcut confirmed (`apple` `53/54`). **No guardrail integrated** (`ft_*` redundant, `pt_*` hurt short/typo + `2×` latency, `tfidf_k5` missed apple/crypto) | **Done** (`91fb4e2`, `e81b2af`, `1ecbf64`, `0bfe7ce`, `62ff8bb`) |

**Abandoned / rejected work:** `EXP-006` (class weighting), learned LR uncertainty combiners (Phase 5B.1), SQLite persistence (upgraded to PostgreSQL in 6B.2), and all Phase 5E post-hoc embedding guardrails (`ft_*`, `pt_*`, `ft_domain`).

---

## 3. Machine Learning Pipeline

### 3.1 Dataset, Splitting & EDA (`PolyAI/banking77`)
- **Splits (`scripts/prepare_data.py`, `StratifiedShuffleSplit`, `seed=42`, raw unmodified text):**
  - `data/splits/train.jsonl`: `8,002` rows (SHA-256 prefix `6abb981974c2`) — training only.
  - `data/splits/val.jsonl`: `2,001` rows (`c62ce47ffd21`, max class prop diff `0.00037`) — validation / selection / calibration / routing fit.
  - `data/splits/test.jsonl`: `3,080` rows (`bb65634edd50`) — **SEALED; never opened.**
- **Label quirks preserved verbatim:** `Refund_not_showing_up` (ID `51`), `reverted_card_payment?` (ID `53`).
- **EDA highlights (official `train`, `n=10,003`):** `77` intents, `min=35` (`contactless_not_working`), `max=187` (`card_payment_fee_charged`), `5.34×` imbalance; `0` missing/raw duplicates; `11` punctuation-stripped `train↔val` variants (`0.55%`, `0` conflicts); `28` TF-IDF pairs ≥ `0.50` cosine (max `0.8315`: `verify_my_identity` ↔ `why_verify_identity`). DistilBERT token length: `median=13`, `p95=37`, `p99=53`, **`max=98`** (`0` > `128`). Raw punctuation/currency (`£`/`$`/`€`) and acronyms (`ATM`, `PIN`, `SWIFT`) are preserved.

### 3.2 Training Experiments & Selection (`n=2,001` `val.jsonl`)
All runs start independently from `distilbert/distilbert-base-uncased` (`6` layers, hidden `768`, `66.36M` encoder params + newly initialized 77-class head), `bs=16`, `max_length=128`, dynamic padding, `AdamW`, `FP16`, `weight_decay=0.01`, `warmup_ratio=0.1`, `seed=42`, `use_kernels=False`. Checkpoint selection metric: validation `macro_f1`.

| ID | Setup | Best Ep | Val Loss | Val Acc | Macro-F1 | W-F1 | ECE (15) | Zero-F1 | Errors | Time | Peak VRAM | Outcome |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `EXP-001` | 3 ep, `lr=2e-5` (baseline) | 3/3 | 1.0987 | 0.8236 | 0.7932 | 0.8127 | 0.3798 | 2 | 353 | 107.3s | 1,317.6 MiB | Preserved |
| `EXP-002` | 6 ep, `lr=2e-5`, ES `p=2` | 6/6 | 0.4113 | 0.8966 | 0.8887 | 0.8955 | 0.0560 | 0 | 207 | 217.9s | 1,317.6 MiB | Superseded |
| `EXP-003` | 8 ep, `lr=2e-5`, ES `p=2` | 6/8 | **0.3720** | 0.9040 | 0.9007 | 0.9034 | **0.0252** | 0 | 192 | 301.7s | 1,320.5 MiB | Superseded |
| `EXP-004` | 8 ep, `lr=3e-5`, ES `p=2` | 6/8 | 0.3727 | 0.9105 | 0.9099 | 0.9106 | 0.0425 | 0 | 179 | 302.8s | 1,320.5 MiB | Superseded |
| **`EXP-005`** | **8 ep, `lr=5e-5`, ES `p=2`** | **5/7** | 0.3767 | **0.9155** | **0.9154** | **0.9152** | 0.0415 | **0** | **169** | 255.3s | 1,320.5 MiB | **SELECTED** |
| `EXP-006` | `EXP-005` + dampened CW (`α=0.25`) | 5/7 | 0.3825 | 0.9130 | 0.9135 | 0.9131 | 0.0428 | 0 | 174 | 263.5s | 1,320.5 MiB | Rejected |

**Why `EXP-005`:** Highest `macro_f1` (`+12.22 pp` vs baseline), highest accuracy (`+9.19 pp`), fewest errors (`-52.1%`), eliminated both zero-F1 tail classes (`card_swallowed` `0.00→0.96`, `virtual_card_not_working` `0.00→0.88`). Checkpoint: `checkpoints/exp005_e8_lr5e5/best/` (`model.safetensors` = `268,063,276` B, gitignored).

### 3.3 Calibration, Uncertainty, Routing & Team Mapping
- **`CAL-001` (`configs/calibration_exp005.json`):** Post-hoc NLL temperature scaling (`T_final = 1.254235`, 5-fold `T_cv = 1.254183 ± 0.006019`). Out-of-fold: `ECE 0.0415→0.0287` (`-30.8%`), `MCE 0.8012→0.2394`, `NLL 0.3767→0.3498`, `Brier 0.1367→0.1321`, `conf>=0.90` errors `72→46` (`-36.1%`), `0` ranking changes across `2,001` rows.
- **Uncertainty signals (`scripts/uncertainty/signals.py`):** `msp_uncertainty = 1 - max(p)` (`AUROC=0.9083`, `AUPRC=0.5031`), `margin_uncertainty = 1 - (p1 - p2)` (`AUROC=0.9109`, `AURC=0.012432`), `normalized_entropy = H(p)/log(77)` (`AUROC=0.9034`), `energy = -T·logsumexp(z/T)` (`AUROC=0.8719` ID error, `1.000` unsupported-vs-control synthetic OOS).
- **Routing rule priority (`scripts/routing/policy.py`):** (1) `energy >= -4.3022` (`val q98`) → `suspected_oos_review` (`requires_human_review=true`, **never** outright rejection); (2) `msp >= auto_min_msp` & `margin >= auto_min_margin` (with optional `max(preset, override)` when `risk_tier == "high"`) → `auto_handle`; (3) `msp >= 0.55` & `margin >= 0.25` → `clarify_with_top_k` (Top-3); (4) else → `human_escalate`.
- **Full-fit runtime policy presets (`val.jsonl` full-fit; see [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md) §12.2 for 5-fold OOF estimates):**

| File | Policy ID | `auto_msp` / `margin` | Energy Thr | Full-Fit Cov | Int. Acc | Team Acc | HR Res. Err |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `configs/policy_efficiency_975.json` | `POLICY-EFFICIENCY-975` | `0.905 / 0.825` | `-4.3022` | 84.71% | 97.52% | 99.17% | 8 |
| **`configs/policy_balanced_980.json` (default)** | **`POLICY-BALANCED-980`** | **`0.920 / 0.850`** | **`-4.3022`** | **82.81%** | **98.07%** | **99.34%** | **6** |
| `configs/policy_strict_990.json` | `POLICY-STRICT-990` | `0.965 / 0.975` | `-4.3022` | 53.52% | 99.44% | 99.91% | 1 |

- **Proposed enhanced high-risk override (NOT default yet):** `high_risk_auto_min_msp=0.970`, `high_risk_auto_min_margin=0.940` on `POLICY-BALANCED-980` → cuts HR residual errors `6→3` (`-50%`), cov `82.8%→79.2%`. Available as a toggle in Routing Config; evaluate on blind test set before promoting to default.
- **7-team / 3-risk map (`configs/support_team_map.json`, `77/77` intents):** `cards_fulfillment` (`13`), `fraud_disputes_security` (`13`), `card_payments_atm` (`12`), `transfers_payments` (`11`), `top_ups_deposits` (`10`), `account_kyc_access` (`9`), `fx_currency` (`9`). Risk tiers: `low` (`37`), `medium` (`28`), `high` (`12`).

### 3.4 Phase 5E Semantic Relevance Findings (Rejected for Production)
- **Root cause:** `"apple"` appears `54` times in `train.jsonl` (`53/54` = `98.1%` in `apple_pay_or_google_pay`); `"crypto"` appears `19` times (`12` `top_up_reverted`, `7` `beneficiary_not_allowed`). `"i want an apple"` hits `97.68%` (`energy=-7.169`), while `"i want a banana"` (`0` occurrences) gets `30.66%` (`energy=-2.046`, caught).
- **Results (`val q02` + `POLICY-BALANCED-980`, `96` unseen `probes_eval_5e.jsonl`):**
  - `ft_proto_*` / `ft_knn_*`: inherit shortcuts (`0` extra `val` auto-flags); `ft_domain` **inverts** (`AUROC=0.2338` OOS vs ID).
  - `pt_knn_k5` (frozen pretrained DistilBERT): catches `"i want an apple"` and Ethereum staking in dev regression, **but** misses the unseen corporate-payroll OOS probe (`FAR=2.78%`), balloons legit-short false reviews `16.67%→58.33%` (typos `66.67%→83.33%`), and adds `+24.35 ms` (`+7.31` encoder + `17.05` kNN).
  - `tfidf_k5` (`0.2805`): `0/36` unseen OOS FAR with `0` extra unseen ID false reviews (`-0.70 pp` val cov), **but** misses `"i want an apple"` (`0.3676`) and crypto staking (`0.3343`) and takes `13.15 ms` unoptimized `.toarray()`.
- **Decision:** Keep `POLICY-BALANCED-980` unchanged; no new guardrail integrated.

### 3.5 Why `test.jsonl` Remains Sealed
All model selection, calibration, routing optimization, and Phase 5E analysis reused `val.jsonl`. Accessing `test.jsonl` prematurely contaminates the only unbiased generalization estimate. Open `test.jsonl` **exactly once** during the final blind evaluation milestone after freezing model weights, `CAL-001`, routing policy, and high-risk override settings.

---

## 4. System Architecture

```mermaid
flowchart LR
  UI["React 19 + TS + Vite<br/>127.0.0.1:5173"] -->|"/api/v1/* (Vite proxy / CORS)"| API["FastAPI Backend<br/>127.0.0.1:8000"]
  API --> SVC["InferenceService<br/>(Singleton + Lock)"]
  SVC --> INF["IntentFitPredictor<br/>(EXP-005 + CAL-001 + Policy)"]
  INF --> GPU["RTX 4050 cuda:0<br/>(offline local_files_only)"]
  API --> DB[("PostgreSQL 18.1<br/>intentfit / intentfit_test")]
  API --> SNAP["configs/model_intelligence_snapshot.json<br/>(read-only)"]
```

```mermaid
sequenceDiagram
  participant U as User / UI
  participant T as POST /api/v1/triage
  participant S as InferenceService
  participant P as PostgreSQL
  U->>T: {text, include_synthetic_text?}
  T->>S: acquire lock -> predict_single(text)
  S-->>T: intent, Top-3, signals, team, risk, action, latency_ms
  T->>P: INSERT tickets (stored_text=NULL by default, SHA-256)
  P-->>T: commit OK (ticket_id)
  T-->>U: 200 JSON decision + policy_id
```

- **Backend stack (`requirements-backend.txt`):** `fastapi==0.168.4`, `uvicorn==0.58.0`, `python-multipart==0.0.37`, `httpx==0.29.0`, `sqlalchemy==2.0.59`, `alembic==1.20.1`, `psycopg[binary]==3.3.11`. **ML pins unchanged:** `torch==2.11.0+cu128`, `transformers==5.27.1`, `datasets==5.2.0`, `scikit-learn==1.9.1`, `pandas==3.1.2`, `numpy==2.4.6`, `matplotlib==3.11.2`, `pydantic==2.14.4`.
- **Frontend stack (`frontend/package.json`):** `react ^19.1.0`, `typescript ^5.8.0`, `vite ^6.3.0` (`6.4.6` resolved), `tailwindcss ^4.1.0`, `vitest ^5.1.2`. Node `v24.19.0`, npm `11.17.0`. Dev server proxies `/api` → `http://127.0.0.1:8000`.
- **PostgreSQL schema (`backend/models.py`, Alembic head `0002_clarify_decision`):**
  - `batches` (`batch_id` PK, `source_filename`, `file_format` `csv|json`, `total/processed/failed_rows`, `policy_id`, `high_risk_protection_enabled`, `status`, `batch_metadata` JSONB, UTC timestamps).
  - `tickets` (`ticket_id` PK, `batch_id` FK `SET NULL`, `source` `live_triage|batch`, `text_sha256`, `text_char/word_count`, `stored_text` nullable/redacted, prediction fields, `uncertainty_signals` & `prediction_metadata` JSONB, policy/model snapshot fields, `status` enum check, `final_intent`/`final_team`).
  - `ticket_reviews` (`review_id` PK, `ticket_id` FK `CASCADE`, `decision` `confirm|correct|reassign|request_clarification|resolve`, previous/new intent & team, `reviewer_note`).
  - `routing_config_history` (`change_id` PK, `mode`, `policy_id`, `high_risk_protection_enabled`, `effective_thresholds` JSONB, `applied_at`).
- **Registered `/api/v1` endpoints (`13` routes, verified live via `/openapi.json`):**
  - Health: `GET /health`, `GET /ready` (verifies both singleton model & PG `SELECT 1`).
  - Triage: `POST /triage` (inference first, transactional write only on success; `422` never echoes raw text; `503` on outage), `GET /tickets/{ticket_id}`.
  - Review Queue: `GET /queue` (filter/sort/paginate), `GET /queue/{ticket_id}`, `PATCH /queue/{ticket_id}/review` (`409` invalid transitions; never auto-retrains).
  - Batches: `POST /batches` (`<= 5 MiB`, `<= 1,000` rows, chunked `32`-row inference), `GET /batches`, `GET /batches/{batch_id}`, `GET /batches/{batch_id}/export?format=csv|json` (formula-injection neutralized).
  - Overview & Config: `GET /overview` (live PG aggregations; `verified_operational_accuracy` strictly from human reviews), `GET`/`PUT /config/routing` (hot-swap under lock, persisted + restored on restart).
  - Intelligence: `GET /model-intelligence` (read-only snapshot JSON).
- **Privacy & security:** Localhost binding (`127.0.0.1`), restricted CORS (`127.0.0.1:5173`, `localhost:5173`), `INTENTFIT_STORE_RAW_TEXT=false` default (SHA-256 + lengths only; PII redaction when enabled), sanitized logs/errors, parameterized SQLAlchemy queries, CSV formula neutralization (`= + - @`), no auth (local prototype scope).

---

## 5. Repository Map

| Path | Role | Git Status |
| --- | --- | --- |
| `backend/` (`main.py`, `database.py`, `models.py`, `privacy.py`, `repository.py`, `schemas.py`, `settings.py`, `routers/`, `services/`, `migrations/`) | FastAPI app, PG ORM, Alembic `0001`/`0002`, singleton inference, batch/metrics services | Committed |
| `frontend/src/` (`App.tsx`, `api/`, `components/`, `pages/`) | React 19 console (6 pages + Vitest tests) | Committed (`node_modules/`, `dist/` ignored) |
| `scripts/` (`inference.py`, `env_config.py`, `prepare_data.py`, `train_baseline.py`, `run_experiments.py`, `calibration.py`, `export_policies_5d.py`, `build_model_intelligence_snapshot.py`, `export_openapi.py`, `eval_*.py`, `check_commit_size.py`, `install_hooks.ps1`) | Entry points & CLI utilities | Committed |
| `scripts/{eda,training,error_analysis,uncertainty,routing,relevance}/` | Modular ML & Phase 5E packages | Committed |
| `configs/*.json`, `configs/probes_*.jsonl` | Training, `CAL-001`, 3 runtime policies, team map, probes, **`model_intelligence_snapshot.json`** | Committed |
| `tests/` (`19` test modules) | Unit, PG integration, API contract, concurrency, Phase 5E scorer/plot tests | Committed |
| `docs/` & `docs/assets/` | Living doc, `HANDOFF.md`, phase reports, compressed PNG evidence | Committed (`docs/api/openapi.json` ignored) |
| `notebooks/01_dataset_exploration.ipynb` | Phase 1 EDA notebook | Committed |
| `.githooks/pre-commit`, `alembic.ini`, `pyproject.toml`, `requirements*.txt`, `.env.example` | Tooling, hook, Alembic, dependency pins, env template | Committed |
| `.env`, `.venv/`, `.cache/`, `data/splits/`, `checkpoints/`, `outputs/` | Secrets, env, HF cache, dataset splits, weights (`EXP-001`–`006`), logs/raw JSON/embeddings | **Gitignored (local only)** |

---

## 6. Environment & Setup

- **Hardware / OS:** Windows 11 (`10.0.26300`), AMD Ryzen 7 7840HS, **`15.29 GiB` RAM** (often tight — `< 1.5 GiB` free when browsers + `uvicorn` run), RTX 4050 Laptop (`6,140 MiB` VRAM, CC `8.9`, driver `610.91`), `C:` tight (`~3.5 GiB` free), `E:` abundant (`~445 GiB` free).
- **One-time setup (PowerShell):**
  ```powershell
  python -m venv .venv
  Copy-Item .env.example .env    # edit DATABASE_URL / TEST_DATABASE_URL (never commit .env)
  . .\scripts\activate.ps1
  python -m pip install --cache-dir .cache\pip torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
  python -m pip install --cache-dir .cache\pip -r requirements.txt -r requirements-dev.txt -r requirements-backend.txt
  python scripts/fetch_base_resources.py
  python scripts/verify_env.py
  .\scripts\install_hooks.ps1    # macOS/Linux: git config core.hooksPath .githooks
  Push-Location frontend; npm ci; Pop-Location
  ```
- **PostgreSQL 18.1 setup (run as `postgres` superuser once; use your own password):**
  ```sql
  CREATE ROLE intentfit_app LOGIN PASSWORD '<strong-password>';
  CREATE DATABASE intentfit OWNER intentfit_app;
  CREATE DATABASE intentfit_test OWNER intentfit_app;
  ```
  Then run `alembic upgrade head`. Never point destructive tests at `intentfit` (pytest asserts `current_database()` ends with `_test`).
- **Key `.env.example` variables (never commit values):** `HF_HOME`, `HF_HUB_CACHE`, `HF_DATASETS_CACHE`, `TORCH_HOME`, `PIP_CACHE_DIR`, `TMPDIR`/`TEMP`/`TMP`, `INTENTFIT_{CHECKPOINTS,OUTPUTS,DATA}_DIR`, `INTENTFIT_API_{HOST,PORT}`, `INTENTFIT_CORS_ORIGINS`, `INTENTFIT_DEFAULT_POLICY_MODE`, `INTENTFIT_STORE_RAW_TEXT=false`, `INTENTFIT_AUTOLOAD_MODEL=true`, `INTENTFIT_DEVICE`, `DATABASE_URL`, `TEST_DATABASE_URL`, `INTENTFIT_DB_POOL_{SIZE,MAX_OVERFLOW,TIMEOUT}`.
- **Env precedence & pitfalls:**
  - `scripts/env_config.py` `load_workspace_env()` defaults to **`override=False`** — explicit process env vars take priority over `.env`.
  - **`transformers 5.27.1` offline quirk:** Always pass `local_files_only=True, use_kernels=False` to `from_pretrained(...)`.
  - **`uv pip install` hang:** Prefer `python -m pip install --cache-dir .cache\pip` on this machine.
  - **Tight host RAM:** Do **not** load two DistilBERT models simultaneously (causes `MemoryError`). Stop `uvicorn` if running heavy offline scripts.
- **Start / stop servers:**
  ```powershell
  # Backend (loads EXP-005 on cuda:0 offline)
  .\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000
  # Frontend (Vite proxy /api -> :8000)
  Push-Location frontend; npm run dev; Pop-Location
  # Verify
  Invoke-RestMethod http://127.0.0.1:8000/api/v1/ready
  Invoke-RestMethod http://127.0.0.1:8000/api/v1/config/routing
  ```
  *Note: As of handoff, both servers were verified running on `127.0.0.1:8000` and `127.0.0.1:5173`.*

---

## 7. Technical Decision Log

| Decision | Alternatives Rejected | Evidence / Trade-off | Lock Status |
| --- | --- | --- | --- |
| Workspace caches on `E:` | Default `%USERPROFILE%\.cache` | `C:` has `~3.5 GiB` free | Keep |
| Raw text preserved (no cleaning) | Lowercasing/punctuation stripping | Currency & acronyms carry intent signal | Keep |
| `max_length=128` + dynamic pad | `256`/`512` fixed padding | `max=98` tokens; `1.3 GiB` VRAM | Keep |
| Pure PyTorch FP16 loop | HF `Trainer` / `accelerate` | Fewer deps, explicit VRAM/RAM/atomic saves | Keep |
| Select by `macro_f1` | Raw accuracy | `5.34×` imbalance masks tail collapse | Keep |
| `EXP-005` unweighted CE | `EXP-006` dampened CW (`α=0.25`) | `0.9154` vs `0.9135` Macro-F1 | Freeze for blind test |
| `CAL-001` temp scaling | Uncalibrated / Platt / isotonic | `ECE 0.0415→0.0287`, rank-preserving | Keep |
| Simple `msp`+`margin`+`energy` | Learned LR combiners | Higher AUROC/AUPRC without overfitting | Keep |
| `suspected_oos_review` action | Outright customer rejection | Protects noisy/typo banking queries (`40%` flagged) | Keep |
| PostgreSQL 18.1 + Alembic | SQLite WAL | Better concurrency, JSONB, production parity | Keep |
| Raw text unstored by default | Store all messages | Privacy-by-design (`SHA-256` + lengths only) | Keep |
| No Phase 5E guardrail | `pt_knn_k5`, `ft_*`, `tfidf_k5` | `pt_*` hurts short/typo + `2×` latency; `ft_*` redundant; `tfidf_k5` misses lexical-overlap traps | Do NOT revisit post-hoc |

---

## 8. Testing & Verification

| Suite / Command | Verified Result | Notes |
| --- | --- | --- |
| `.\.venv\Scripts\ruff.exe check .` | `All checks passed!` | Zero lint/format issues across repo |
| `.\.venv\Scripts\pytest.exe -q` | **`79 passed`** (`50.44s`, `0` skipped) | Re-verified `6/6` in `test_relevance_scorers.py` after `embeddings.py` refactor |
| `frontend`: `npm run typecheck` | Exit `0` | `tsc --noEmit` clean |
| `frontend`: `npm test` | **`4 passed`** (`21 ms`) | `frontend/src/api/client.test.ts` |
| `frontend`: `npm run build` | Exit `0` (`646 ms`) | `295.79 kB` JS (`gzip 84.53 kB`), `23.16 kB` CSS |
| Live Browser E2E (Phase 6C) | `6/6` pages, `0` console errors, `38/38` HTTP `200` | Verified against real PG 18.1 + `EXP-005` on `cuda:0` |
| Live API connectivity (post-5E) | `/api/v1/{health,ready,config/routing,overview}` → `200` | Both direct CORS & Vite proxy verified |
| `python scripts/export_openapi.py` | Exit `0` (`13` routes, `docs/api/openapi.json` gitignored) | Needs no model weights or DB |

- **DB isolation:** `tests/test_backend_*_pg.py` explicitly assert `SELECT current_database()` ends with `_test` before any `TRUNCATE` or Alembic downgrade; app DB `intentfit` is never wiped by tests.
- **App vs ML distinction:** All `13` backend endpoints and `6` frontend pages work cleanly as engineered software; known ML prediction failures (Section 9) are genuine model-level limitations, **not** software bugs.
- **Pending manual check:** Direct browser `<input type="file">` upload of `outputs/phase6c/sample_batch.csv` (properly quoted comma row) could not be automated by the MCP sandbox; backend `parse_batch_upload` unit test covers it.

---

## 9. Known Limitations & Technical Debt

| Issue | Severity | Reproduction / Evidence | Recommended Remedy |
| --- | --- | --- | --- |
| High-confidence OOS via lexical shortcut (`"apple"`) | **High** | `"i want an apple"` → `apple_pay_or_google_pay` (`97.68%`, `energy=-7.169`); `53/54` train occurrences | Training-time OOS / polysemous negative examples or explicit `out_of_scope` class |
| Unsupported crypto request misclassified | **High** | `"Do you offer crypto staking rewards on Ethereum?"` → `beneficiary_not_allowed` (`95.66%`, `energy=-6.062`) | Training-time unsupported-domain negatives |
| Informal/typo banking false-flagged for review | **Medium** | `POLICY-BALANCED-980` flags `66.67%` of `probes_eval_5e` typo probes (e.g. `my crd got declind at the shop`) | Typo augmentation ablation or dedicated typo evaluation on real traffic |
| Synthetic probe scale & validation reuse | **Medium** | `96` probes (`12`/cat, `1` row = `8.33 pp`); `val.jsonl` reused across Phases 4–5E | Blind `test.jsonl` eval once frozen + collect real anonymized pilot queries |
| Local-prototype security scope | **Medium** | No auth/RBAC, HTTP on `127.0.0.1` only | Add auth/TLS/rate limiting before any public deployment |
| Direct browser file upload unverified | **Low** | Pending manual click-upload of `outputs/phase6c/sample_batch.csv` | Verify manually in Phase 6D/6E |
| Stale `README.md` status line | **Low** | `README.md` still says Phase 6C has not started | Refresh `README.md` during Phase 6D/6E |
| `intentfit` contains `30` live E2E/manual tickets | **Info** | `GET /api/v1/overview` returned `total_tickets=30` | Expected local history; do not wipe unless user requests |
| Unoptimized `tfidf_k5` `.toarray()` (`13.15 ms`) | **Info** | Logged candidate only; not integrated | Rewrite with sparse top-`k` only if revisited later |
| Host RAM (`15.29 GiB`) & `C:` free (`~3.5 GiB`) | **Info** | Tight when running Chrome + Vite + `uvicorn` | Keep caches on `E:`; avoid concurrent PyTorch processes |

---

## 10. Remaining Roadmap

| Milestone | Priority | Tasks | Acceptance Criteria |
| --- | --- | --- | --- |
| **Phase 6D — UI/UX Polish** | Mandatory | Refine console typography/spacing/accessibility, verify manual `<input type="file">` upload (`sample_batch.csv`), refresh `README.md` status | All 6 pages polished, `npm run build` + `vitest` pass, manual CSV upload verified |
| **Phase 6E — Integration & Deployment Readiness** | Mandatory | Add clean startup script, healthcheck/offline demo runbook, verify restart recovery & error states, smoke-test batch edge cases | Clean clone + offline startup works end-to-end with zero console/network errors |
| **Model & Policy Freeze** | Mandatory | Decide whether to enable proposed high-risk override (`0.970 / 0.940`) as default vs `POLICY-BALANCED-980` | Freeze decision recorded in `configs/` & `PROJECT_DOCUMENTATION.md` |
| **Official Blind Test Evaluation** | Mandatory | Run **single** evaluation script on sealed `data/splits/test.jsonl` (`3,080` rows) for `EXP-001`, `EXP-005`, `CAL-001`, and frozen policy | Honest blind metrics appended to `PROJECT_DOCUMENTATION.md` without tuning on test |
| **Load & Offline Demo Readiness** | Recommended | Sustained concurrent triage check (e.g., 50–100 reqs), verify zero internet dependency, rehearse demo prompts | Stable latency, zero PG pool errors, crisp demo flow |
| **Hackathon Presentation Evidence** | Mandatory | Package architecture diagram, baseline→EXP-005 delta, calibration, risk-coverage, honest limitations, live demo script | Judge-ready slides & verified screenshots |
| **Optional Future ML** | Optional | Retrain with curated OOS/polysemous negatives & typo augmentation (post-hackathon or if approved) | Beats `EXP-005` on val + reduces lexical-shortcut FAR without hurting ID recall |

**Exact next action:** Begin **Phase 6D** by auditing `frontend/src/` UI polish opportunities and asking the user to confirm completion of manual `<input type="file">` upload testing against `outputs/phase6c/sample_batch.csv` (keep `test.jsonl` sealed until the Model & Policy Freeze step).

---

## 11. Git & Collaboration Rules

- **Remote / branch:** `origin` = `https://github.com/Tejas-H01/IntentFit.git`, branch `main` (HEAD `62ff8bb`, clean).
- **Pre-commit hook (`.githooks/pre-commit` + `scripts/check_commit_size.py`):** Blocks commits reaching **`>= 600` changed lines** OR **`>= 20` files**. Contributors install via `.\scripts\install_hooks.ps1` (Windows) or `git config core.hooksPath .githooks` (POSIX).
- **Rules:** Small, independently functional, dependency-ordered commits; never commit secrets/`.env`/datasets/checkpoints/`outputs/`; never artificially split cohesive code to dodge monitoring; never force-push or rewrite history; never commit/push without explicit user approval (except when explicitly requested).
- **Only prior approved `ALLOW_LARGE_COMMIT=1` exceptions (2 total):**
  1. `caffecb` — `configs/model_intelligence_snapshot.json` (machine-generated experimental evidence snapshot, SHA-256 `5945be62...`, required for fresh clones).
  2. `baba2c8` — `frontend/package-lock.json` (npm-generated reproducible lockfile).

---

## 12. Incoming Agent Instructions

1. Read `docs/HANDOFF.md` and `docs/PROJECT_DOCUMENTATION.md` first before editing anything.
2. Audit `git status`, `git log -n 5 --oneline`, and running services; treat repository evidence as source of truth.
3. Preserve completed, tested ML artifacts (`EXP-005`, `CAL-001`, `POLICY-BALANCED-980`, `configs/model_intelligence_snapshot.json`) and passing backend/frontend modules.
4. Do **not** repeat completed experiments or integrate rejected Phase 5E post-hoc embedding guardrails.
5. **NEVER open or read `data/splits/test.jsonl`** until explicit final freeze & blind-evaluation approval.
6. Never read/print `.env` credentials or run destructive SQL against `intentfit` (only `_test` DBs).
7. Keep changes incremental, Ruff/pytest/Vitest/tsc verified, hook-compliant, and update `docs/PROJECT_DOCUMENTATION.md` after every milestone.
8. Resume from **Phase 6D** (Section 10).

---

## 13. Quick Reference

- **Selected model / calibration:** `EXP-005` (`checkpoints/exp005_e8_lr5e5/best/`, `val Acc=91.55%`, `Macro-F1=91.54%`) + `CAL-001` (`T_final=1.254235`, `OOF ECE=0.0287`).
- **Active routing policy:** `POLICY-BALANCED-980` (`configs/policy_balanced_980.json`: `msp>=0.920`, `margin>=0.850`, `energy<-4.3022`; `val` cov `82.81%`, int acc `98.07%`, team acc `99.34%`).
- **Servers & URLs:** Backend `http://127.0.0.1:8000` (`.\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000`) · Frontend `http://127.0.0.1:5173` (`Push-Location frontend; npm run dev`).
- **Checks:** `.\.venv\Scripts\ruff.exe check .` · `.\.venv\Scripts\pytest.exe -q` · `Push-Location frontend; npm run typecheck; npm test; npm run build; Pop-Location`.
- **Current milestone / next step:** Phase 5E & 6C complete (HEAD `62ff8bb`) → **Next: Phase 6D (UI/UX refinement & manual CSV upload check), then 6E, freeze, and single blind `test.jsonl` evaluation.**
