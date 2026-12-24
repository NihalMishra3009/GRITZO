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

## Documentation

- Living technical documentation & experiment history: [docs/PROJECT_DOCUMENTATION.md](docs/PROJECT_DOCUMENTATION.md)
- Phase reports: [Phase 0 Environment](docs/phase0_environment.md) · [Phase 1 Dataset Analysis](docs/phase1_dataset_analysis.md) · [Phase 2 Baseline Report](docs/phase2_baseline_report.md)

## Project Status

Phase 2 baseline complete (`distilbert-base-uncased` validation Accuracy `0.8236`, Macro-F1 `0.7932` on `val.jsonl`; official `test.jsonl` untouched). Error analysis and iterative improvements have not started yet.
