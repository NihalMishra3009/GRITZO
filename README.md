# IntentFit

IntentFit is our NavUtkarsh 2026 Grand Finale project (PS-02), built around banking intent classification using DistilBERT and the BANKING77 dataset.

## Problem Statement Overview

Banking support queries span many distinct and closely related intents. Classifying short natural language messages accurately into the right intent category is difficult when classes overlap in phrasing and domain vocabulary.

This repository serves as the workspace for NavUtkarsh 2026 — PS-02.

## Objectives

- Establish a reproducible baseline using the supplied DistilBERT model and BANKING77 dataset.
- Improve and evaluate intent classification performance across fine-grained banking intents.
- Document methodology, evaluation findings, and key design decisions as development progresses.

## Foundation

- **Model:** `distilbert/distilbert-base-uncased`
- **Dataset:** `PolyAI/banking77` (`train` split for training/validation, `test` split reserved for final evaluation)
- **Competition:** NavUtkarsh 2026 — PS-02

## Environment Setup

Phase 0 uses Python 3.11 with an isolated `.venv` and workspace-local caches configured via `.env` (template in `.env.example`).

```powershell
python -m venv .venv
Copy-Item .env.example .env
. .\scripts\activate.ps1
pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python scripts/fetch_base_resources.py
python scripts/verify_env.py
```

Full setup notes, installed versions, and verification results are documented in [docs/phase0_environment.md](docs/phase0_environment.md).

### Git Pre-Commit Hook (All Contributors)

Enable the versioned commit-size hook (blocks commits reaching **600 changed lines** or **20 files** unless explicitly overridden with `ALLOW_LARGE_COMMIT=1` and explained in the commit message):

```powershell
# Windows (PowerShell)
.\scripts\install_hooks.ps1

# macOS / Linux / Git Bash
git config core.hooksPath .githooks
```

## Backend & PostgreSQL Setup (Phase 6B)

The local-first FastAPI backend uses **PostgreSQL**, **SQLAlchemy 2.0**, **Alembic**, and **Psycopg 3** alongside the existing offline `EXP-005` model (`scripts/inference.py`).

```powershell
# 1. Install backend packages without changing ML dependency pins
pip install -r requirements-backend.txt

# 2. One-time PostgreSQL setup (run as postgres superuser in psql)
# CREATE ROLE intentfit_app LOGIN PASSWORD '<strong-password>';
# CREATE DATABASE intentfit OWNER intentfit_app;
# CREATE DATABASE intentfit_test OWNER intentfit_app;

# 3. Configure DATABASE_URL and TEST_DATABASE_URL in .env (never commit .env)
#    Template keys are documented in .env.example

# 4. Run database migrations
alembic upgrade head

# 5. Start the local offline API (binds to 127.0.0.1 only)
uvicorn backend.main:app --host 127.0.0.1 --port 8000

# 6. Optional: export OpenAPI 3.1 contract on demand (gitignored, <1s, no weights/DB needed)
python scripts/export_openapi.py

# 7. Run tests (live PG tests require TEST_DATABASE_URL ending with '_test')
pytest
```

## Documentation

- Living technical documentation & experiment history: [docs/PROJECT_DOCUMENTATION.md](docs/PROJECT_DOCUMENTATION.md)
- Product architecture & API contracts: [docs/phase6a_architecture.md](docs/phase6a_architecture.md)
- Phase reports: [Phase 0 Environment](docs/phase0_environment.md) · [Phase 1 Dataset Analysis](docs/phase1_dataset_analysis.md) · [Phase 2 Baseline Report](docs/phase2_baseline_report.md) · [Phase 3 Error Analysis](docs/phase3_error_analysis.md) · [Phase 4 Model Improvement](docs/phase4_model_improvement.md) · [Phase 5A Calibration](docs/phase5a_calibration_report.md) · [Phase 5B Uncertainty](docs/phase5b_uncertainty_report.md)

## Project Status

Phase 6B complete and verified (`EXP-005` val Acc `0.9155`, Macro-F1 `0.9154`; `CAL-001` calibration; PostgreSQL 18.1 + Alembic `0002_clarify_decision`; all `13` `/api/v1` endpoints verified incl. `GET /api/v1/model-intelligence` + exported `docs/api/openapi.json`; `71 passed`, `0` skipped, `0` warnings; API end-to-end latency `p50 = 9.16 ms`; official `test.jsonl` untouched). Frontend implementation (Phase 6C) has not started yet.
