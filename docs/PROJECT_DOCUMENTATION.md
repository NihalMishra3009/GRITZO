# IntentFit — Living Technical Documentation

**Competition:** NavUtkarsh 2026 Grand Finale — PS-02  
**Last updated:** 2026-12-24 (through Phase 6C & Phase 5E; see [HANDOFF.md](HANDOFF.md) for onboarding)  
**Supporting phase reports:** [Project Handoff](HANDOFF.md) · [Phase 0 Environment](phase0_environment.md) · [Phase 1 Dataset Analysis](phase1_dataset_analysis.md) · [Phase 2 Baseline Report](phase2_baseline_report.md) · [Phase 3 Error Analysis](phase3_error_analysis.md) · [Phase 4 Model Improvement](phase4_model_improvement.md) · [Phase 5A Calibration](phase5a_calibration_report.md) · [Phase 5B Uncertainty](phase5b_uncertainty_report.md) · [Phase 5E Semantic Relevance](phase5e_semantic_relevance_report.md) · [Phase 6A Architecture](phase6a_architecture.md)

> **Living document rule:** Update this document after every subsequent phase. Append new experiments to the Experiment History table without overwriting previous results. Keep detailed logs and per-phase analyses in their respective phase reports.

---

## 1. Problem Statement & Organizer Clarifications

Financial customer support receives short natural language queries spanning **77 fine-grained banking intents** (such as card delivery, declined payments, disputed charges, identity verification, exchange rates, and top-up failures). Many intents share closely related phrasing and domain terminology, making reliable classification challenging.

**Official organizer clarifications (confirmed in Phase 0):**
- No organizer-prepared checkpoints, custom dataset splits, or baseline scores are distributed.
- **Mandatory dataset:** `PolyAI/banking77` (`https://huggingface.co/datasets/PolyAI/banking77`).
- **Mandatory base model & tokenizer:** `distilbert/distilbert-base-uncased` (`https://huggingface.co/distilbert/distilbert-base-uncased`).
- Externally fine-tuned BANKING77 checkpoints are **not** used.
- Validation data must come **exclusively** from the public `train` split; the public `test` split must remain reserved strictly for final evaluation.

## 2. Project Objectives & Methodology

1. Build a clean, reproducible, offline-capable ML workflow around `distilbert-base-uncased` and `PolyAI/banking77`.
2. Characterize the dataset strictly on the official `train` split before modeling (Phase 1).
3. Establish an honest, unaugmented supervised baseline with standard cross-entropy loss (Phase 2).
4. In subsequent phases, perform structured error analysis on validation predictions and run controlled ablations — keeping the official `test` split blind until final evaluation.

**Data-hygiene boundaries:**
- Phase 1 corpus profiling ran on the full official `train` split (`10,003` rows) prior to modeling.
- All training-specific decisions (vocabulary/typo stats, class weights, centroids, augmentation, threshold tuning, error analysis) use `train.jsonl` (`8,002` rows) exclusively; `val.jsonl` (`2,001` rows) is used solely for model selection and validation reporting.
- `test.jsonl` (`3,080` rows) has never been opened, inspected, or evaluated during Phases 0–2.

## 3. Environment & Hardware Specifications

Full audit details: [phase0_environment.md](phase0_environment.md).

| Component | Verified Specification |
| --- | --- |
| OS | Windows 11 64-bit (`10.0.26300`) |
| CPU | AMD Ryzen 7 7840HS w/ Radeon 780M Graphics (8 cores / 16 logical threads) |
| RAM | `15.29 GiB` total (`0.93–2.43 GiB` free during setup/training) |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU (Ada Lovelace, CC `8.9`, `6,140 MiB` VRAM) |
| Driver / CUDA | Driver `610.91`, CUDA UMD `13.3` (PyTorch bundles CUDA `12.8` runtime) |
| Python | `3.11.6` inside isolated `<repo-root>/.venv` |
| Core Stack | `torch 2.11.0+cu128`, `transformers 5.27.1`, `datasets 5.2.0`, `scikit-learn 1.9.1`, `pandas 3.1.2`, `numpy 2.4.6`, `matplotlib 3.11.2`, `jupyterlab 4.7.0`, `ipykernel 7.4.0` |
| Dev / QA | `ruff 0.17.8`, `pytest 9.2.0` (`73` passing tests, `0` skipped, `0` warnings — incl. live PG 18.1), `vitest 5.1.2` (`4` passing tests) |
| Storage | Workspace `.venv`, `.cache/huggingface` (`257.67 MB`), `data/`, `checkpoints/`, and `outputs/` isolated on the project drive (`445.77 GiB` free post-Phase 2) via `.env`, `scripts/env_config.py`, `scripts/activate.ps1`, and the `intentfit-venv` Jupyter kernelspec |

Both mandatory Hugging Face assets (`PolyAI/banking77` and `distilbert/distilbert-base-uncased`) were verified to load offline in a fresh subprocess (`HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, `local_files_only=True`).

## 4. Dataset Statistics, Splitting & Preprocessing

Full 77-intent table and heuristic details: [phase1_dataset_analysis.md](phase1_dataset_analysis.md) · Interactive notebook: [`notebooks/01_dataset_exploration.ipynb`](../notebooks/01_dataset_exploration.ipynb).

### 4.1 Deterministic Split (`scripts/prepare_data.py`)

`StratifiedShuffleSplit`, `val_size=0.2`, `seed=42`, raw unmodified text (no cleaning, deduplication, or augmentation):

| Split File (gitignored) | Rows | SHA-256 (prefix) | Role |
| --- | ---: | --- | --- |
| `data/splits/train.jsonl` | `8,002` | `6abb981974c2` | Model training (80% of official train) |
| `data/splits/val.jsonl` | `2,001` | `c62ce47ffd21` | Model selection / validation (20% of official train) |
| `data/splits/test.jsonl` | `3,080` | `bb65634edd50` | Official test split (preserved untouched) |

- Max class proportion difference between `train.jsonl` and `val.jsonl`: **`0.00037`**.
- Re-running `prepare_data.py` produced byte-identical SHA-256 checksums across all files.
- Exact label quirks preserved verbatim: `Refund_not_showing_up` (capitalized, ID `51`) and `reverted_card_payment?` (trailing `?`, ID `53`).

### 4.2 Class Distribution & Imbalance (`n = 10,003` Official Train Split)

- `77` classes | `min = 35` (`contactless_not_working`, `7` val rows) | `max = 187` (`card_payment_fee_charged`, `38` val rows) | `mean = 129.91` | `median = 127.0` | `std = 32.73` | **`5.34x` max/min imbalance ratio**.
- `virtual_card_not_working` has only `41` rows (`33` train / `8` val); `card_swallowed` has `61` rows (`49` train / `12` val).

![BANKING77 Class Distribution](assets/phase1_class_distribution.png)

### 4.3 Length & DistilBERT Token Distributions

- Characters: `median = 47`, `p95 = 152`, `p99 = 221`, `max = 433` (`mean = 59.47`).
- Words: `median = 10`, `p95 = 29`, `p99 = 43`, `max = 79` (`mean = 11.95`).
- DistilBERT tokens (incl. `[CLS]`/`[SEP]`): `median = 13`, `p95 = 37`, `p99 = 53`, **`max = 98`** (`mean = 16.21`). Only `30` rows (`0.30%`) exceed `64` tokens; **`0` rows exceed `128`**.

![BANKING77 Length Distributions](assets/phase1_length_distributions.png)

### 4.4 Intent Similarity, Quality & Language Patterns

- **Missing / empty values:** `0`.
- **Duplicates:** `0` exact raw duplicates; `4` lowercased+whitespace duplicates (leading/trailing `\n` only, `0` conflicts, `1` crosses `train↔val` = `0.05%`); `31` punctuation-stripped duplicates (`11` cross `train↔val` = `0.55%`, `0` conflicting labels across splits; `1` conflicting pair `source_index 2002`/`3160` resides wholly inside `train.jsonl`).
- **Closely related intents (unsupervised TF-IDF centroid cosine similarity):** `28` pairs ≥ `0.5`, `11` pairs ≥ `0.6`, `4` pairs ≥ `0.7` (max `0.8315`: `verify_my_identity` ↔ `why_verify_identity`). `2,078` rows (`20.77%`) lie closer to another intent's bag-of-words centroid than their own. Representative inspection also revealed `get_physical_card` contains PIN-delivery queries (explaining its `0.6411` similarity to `pin_blocked`).

![Top-20 Intent Similarity Heatmap](assets/phase1_intent_similarity_heatmap.png)

- **Informal language & typos:** Apostrophe contractions (`21.66%`), domain acronyms (`15.49%`, incl. `"id"`), no ending punctuation (`13.19%`), question-word start without `?` (`6.84%`, upper bound), all lowercase (`4.40%`), digits/currency (`2.12%`), missing-apostrophe contractions (`1.07%`, `"id"` excluded to prevent double-counting), repeated punctuation (`0.55%`), chat abbreviations (`0.53%`), non-ASCII (`0.52%`, mainly `£`/`€`), all uppercase (`0.10%`). Edit-distance-1 scan surfaced `60` singleton typo candidates (including `acount`, `moeney`, `transger`, `trasfer`, `paymet`, `exchage`, `witdrawal`, `indentity`, `recived`, `currecy`, `verifacation`, `mastecard`).

![Informal Language, Formatting and Duplicate Overlap Signals](assets/phase1_noise_and_patterns.png)

### 4.5 Preprocessing Policy (Baseline)

No destructive text cleaning, lowercasing overrides, punctuation/currency stripping, deduplication, or augmentation is applied in the baseline. Currency symbols (`£`/`$`/`€`), digits, punctuation, and domain acronyms (`ATM`, `PIN`, `SWIFT`, `SEPA`) are preserved verbatim.

## 5. Model Architecture & Training Configuration

- **Base model:** `distilbert/distilbert-base-uncased` (`DistilBertModel` backbone: `6` transformer layers, hidden dim `768`, `66,362,880` encoder parameters, `BertTokenizer` vocab `30,522`).
- **Classification head:** Newly initialized `DistilBertForSequenceClassification` 77-class head (`pre_classifier` + `classifier`) mapped with verified `data/splits/label_map.json`.
- **Pipeline:** Modular pure-PyTorch FP16 loop under [`scripts/training/`](../scripts/training/) driven by [`scripts/train_baseline.py`](../scripts/train_baseline.py) and [`configs/baseline_distilbert.json`](../configs/baseline_distilbert.json):
  - `epochs = 3`, `learning_rate = 2e-5` (linear warmup `10%`, linear decay), `weight_decay = 0.01` (`0.0` on bias / LayerNorm), `max_grad_norm = 1.0`
  - `train_batch_size = 16`, `eval_batch_size = 16`, `max_length = 128`, dynamic batch padding (`DataCollatorWithPadding`)
  - `AdamW`, standard unweighted cross-entropy loss, `FP16` autocast + `GradScaler`, `seed = 42`, `dataloader_num_workers = 0`
  - Best checkpoint retained by validation `macro_f1` (`save_total_limit = 1`, `checkpoints/baseline_distilbert/best/` = `256.34 MB`)
  - `use_kernels=False` passed to `from_pretrained(...)` so `transformers 5.27.1` never fetches remote Hub kernels offline.

## 6. Baseline Metrics & Experimental Evidence

Full report: [phase2_baseline_report.md](phase2_baseline_report.md).

### 6.1 Validation Curves & Metrics (`n = 2,001`, Best Epoch = `3`)

| Epoch | Duration (s) | Train Loss | Val Loss | Val Acc | Val Macro-F1 | Val Weighted-F1 | Peak VRAM (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 38.38 | 3.5736 | 2.3763 | 0.5862 | 0.5104 | 0.5331 | 1,317.6 |
| 2 | 30.16 | 1.8880 | 1.3477 | 0.8001 | 0.7583 | 0.7852 | 1,317.6 |
| **3 (best)** | **36.48** | **1.2480** | **1.0987** | **0.8236** | **0.7932** | **0.8127** | **1,317.6** |

Aggregate metrics at best checkpoint (Epoch 3): `accuracy = 0.8236` (`353` errors / `2,001`), `macro_f1 = 0.7932`, `weighted_f1 = 0.8127`, `macro_precision = 0.8193`, `macro_recall = 0.7977`, `weighted_precision = 0.8289`, `weighted_recall = 0.8236`, total duration `107.32s` (~`1m 47s`), peak VRAM `1,317.6 MiB` (`~21.5%` of `6,140 MiB`).

![DistilBERT Baseline Training and Validation Curves](assets/phase2_training_curves.png)

### 6.2 Confusion Matrices

![Full 77x77 Row-Normalized Confusion Matrix](assets/phase2_confusion_matrix_full.png)

![Top-20 Most-Confused Intents Matrix](assets/phase2_confusion_matrix_top20.png)

### 6.3 Verbatim CLI Evidence (Sanitized)

GPU FP16 smoke test (`python scripts/train_baseline.py --smoke-test`):
```text
Device: cuda:0 | FP16: True
=== Running GPU Smoke Test (64 train / 64 val, 2 steps, no checkpoint saved) ===
  Epoch 1/1 | step   1/2 | loss=4.4109 | lr=1.00e-05 | VRAM=1046/1302MiB | RAM_free=0.61GiB
  Epoch 1/1 | step   2/2 | loss=4.3660 | lr=0.00e+00 | VRAM=1045/1302MiB | RAM_free=0.61GiB
SMOKE TEST PASSED | duration=3.02s | peak_VRAM=1302.3MiB
```

Full 3-epoch baseline summary (`python scripts/train_baseline.py`):
```text
[Epoch 1/3] time=38.4s | train_loss=3.5736 | val_loss=2.3763 | val_acc=0.5862 | val_macro_f1=0.5104 | val_weighted_f1=0.5331 *BEST*
[Epoch 2/3] time=30.2s | train_loss=1.8880 | val_loss=1.3477 | val_acc=0.8001 | val_macro_f1=0.7583 | val_weighted_f1=0.7852 *BEST*
[Epoch 3/3] time=36.5s | train_loss=1.2480 | val_loss=1.0987 | val_acc=0.8236 | val_macro_f1=0.7932 | val_weighted_f1=0.8127 *BEST*
Baseline complete | best_epoch=3 | val_acc=0.8236 | val_macro_f1=0.7932 | val_weighted_f1=0.8127 | time=107.3s | peak_VRAM=1317.6MiB
```

Fresh-subprocess offline checkpoint reload (`python scripts/train_baseline.py --verify-checkpoint`):
```json
{
  "val_loss": 1.098721,
  "val_metrics": {
    "accuracy": 0.8236,
    "macro_f1": 0.7932,
    "weighted_f1": 0.8127,
    "macro_precision": 0.8193,
    "macro_recall": 0.7977,
    "weighted_precision": 0.8289,
    "weighted_recall": 0.8236,
    "total_samples": 2001,
    "num_errors": 353
  }
}
```

## 7. Observed Failure Patterns & Limitations

1. **Baseline underfitting:** Both `train_loss` (`3.57 → 1.89 → 1.25`) and `val_loss` (`2.38 → 1.35 → 1.10`) were still dropping sharply when the linear LR reached `0` at Epoch 3. Training longer and/or tuning LR is the clearest next lever.
2. **Tail-class collapse (`0.0000` F1):** Both zero-F1 classes — `virtual_card_not_working` (`n=8`, `6` predicted as `getting_virtual_card`) and `card_swallowed` (`n=12`, `10` predicted as `declined_cash_withdrawal`) — are among the 4 smallest classes (`33` and `49` training rows).
3. **Fine-grained semantic confusions:** Top off-diagonal errors mirror Phase 1 clusters: `card_delivery_estimate → card_arrival` (`16`), `card_swallowed → declined_cash_withdrawal` (`10`), `topping_up_by_card → top_up_failed` (`10`), `pin_blocked → get_physical_card` (`9`), `beneficiary_not_allowed → failed_transfer` (`8`), `transfer_not_received_by_recipient → balance_not_updated_after_bank_transfer` (`8`).
4. **Validation noise on rare intents:** With `7`–`8` validation rows in `contactless_not_working` and `virtual_card_not_working`, single-example flips move per-class recall by `12–14%`.
5. **Minor near-duplicate `train↔val` overlap:** `10 / 2,001` (`~0.50%`) validation rows are punctuation/whitespace/casing variants of training rows (all same-label; tail classes unaffected).
6. **System constraints:** Low available host RAM (`0.93–1.06 GiB` free during training) and low free space on `C:` (`3.46 GiB` free due to a Windows-managed `13.10 GiB` pagefile and pre-existing user temp/Recycle Bin files). All caches and artifacts stay on `E:`.

## 8. Phase 3 — Error, Calibration & Routing Analysis (`exp-001`)

Full analysis: [phase3_error_analysis.md](phase3_error_analysis.md) · Scripts: [`scripts/error_analysis/`](../scripts/error_analysis/), [`scripts/analyze_baseline_errors.py`](../scripts/analyze_baseline_errors.py).

- **Exact calibration metrics (read-only offline forward pass on `val.jsonl`, `n = 2,001`):** `NLL = 1.098727`, multi-class `Brier = 0.417715`, `ECE (15 bins) = 0.379836`, `MCE = 0.486938`, **`mean_signed_gap = -0.379836`** (severely under-confident across every bin; `max` predicted confidence is `0.8052`).
- **Top-3 recovery & zero-F1 classes:** **`251 / 353` (`71.10%`)** errors have the true label in Top-3. Both zero-F1 classes sit at median rank `3.0`: `card_swallowed` (`10/12` in Top-3, mean prob `0.0705`, `10` predicted as `declined_cash_withdrawal`) and `virtual_card_not_working` (`5/8` in Top-3, mean prob `0.0247`, `6` predicted as `getting_virtual_card`).
- **Primary error buckets (`n = 353`):** `low_margin_ambiguity` (`139`), `semantic_similarity_overlap` (`125`), `class_imbalance_tail_collapse` (`81`), `underfitting_or_other` (`5`), `linguistic_variation_or_short` (`3`). Overlapping confirmed tags: `low_margin_or_ambiguous` (`338`), `high_semantic_similarity` (`158`), `predicted_class_larger_support` (`100`), `true_class_low_support_tail` (`86`), `oov_or_possible_typo` (`51`).
- **Margin separation & selective routing (`AURC = 0.0434`):** Correct predictions show a **`5.9x`** higher median Top-1−Top-2 margin (`0.3961` vs `0.0676`). Only `7` errors exceed `0.50` confidence (`2` ≥ `0.70`, `0` ≥ `0.80`). At `thr = 0.35`, `65.67%` auto-routed achieves **`95.28%`** accuracy while catching **`82.44%`** of errors in human review (`34.33%` review rate).

![Confidence and Margin Distributions](assets/phase3_confidence_and_margin_distributions.png)

![Reliability Diagram](assets/phase3_reliability_diagram.png)

![Risk-Coverage Curve and Threshold Trade-off](assets/phase3_risk_coverage_and_thresholds.png)

![Error Categories and Weakest 15 Intents](assets/phase3_error_categories_and_weakest_intents.png)

## 9. Experiment History & Performance Comparison

*Append new experiments below without overwriting prior rows. Official `test.jsonl` stays untouched until final evaluation.*

| Exp ID | Phase | Model / Variant | Key Changes vs Baseline | Best Ep | Val Loss | Val Acc | Val Macro-F1 | Val W-F1 | ECE (15) | Zero-F1 | Errors | Time (s) | Peak VRAM | Commit / Status |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `EXP-001` | Phase 2 | `distilbert-base-uncased` (baseline) | 3 ep, `lr=2e-5`, `bs=16`, `max_len=128`, FP16, CE loss, no weights | 3/3 | 1.0987 | 0.8236 | 0.7932 | 0.8127 | 0.3798 | 2 | 353 | 107.3 | 1,317.6 MiB | `a9b4cb9` / preserved |
| `EXP-002` | Phase 4 | `distilbert-base-uncased` | 6 ep, `lr=2e-5`, early stopping (`p=2`) | 6/6 | 0.4113 | 0.8966 | 0.8887 | 0.8955 | 0.0560 | 0 | 207 | 217.9 | 1,317.6 MiB | `8051146` |
| `EXP-003` | Phase 4 | `distilbert-base-uncased` | 8 ep, `lr=2e-5`, early stopping (`p=2`) | 6/8 | **0.3720** | 0.9040 | 0.9007 | 0.9034 | **0.0252** | 0 | 192 | 301.7 | 1,320.5 MiB | `8051146` |
| `EXP-004` | Phase 4 | `distilbert-base-uncased` | 8 ep, `lr=3e-5`, early stopping (`p=2`) | 6/8 | 0.3727 | 0.9105 | 0.9099 | 0.9106 | 0.0425 | 0 | 179 | 302.8 | 1,320.5 MiB | `8051146` |
| **`EXP-005`** | **Phase 4** | **`distilbert-base-uncased` (selected)** | **8 ep, `lr=5e-5`, early stopping (`p=2`)** | **5/7** | 0.3767 | **0.9155** | **0.9154** | **0.9152** | 0.0415 | **0** | **169** | 255.3 | 1,320.5 MiB | **`8051146` (selected)** |
| `EXP-006` | Phase 4 | `distilbert-base-uncased` (negative ablation) | `EXP-005` + dampened class weights (`α=0.25`, train-only) | 5/7 | 0.3825 | 0.9130 | 0.9135 | 0.9131 | 0.0428 | 0 | 174 | 263.5 | 1,320.5 MiB | `8051146` (rejected) |
| `CAL-001` | Phase 5A | `EXP-005` + Temperature Scaling (5-fold OOF) | Post-hoc NLL scaling (`T_cv=1.2542±0.0060`, `T_final=1.2542`), weights unchanged | — | **0.3498** | **0.9155** | **0.9154** | **0.9152** | **0.0287** | **0** | **169** | — | — | `0156683` |

Full Phase 4 methodology, LR schedule analysis, `EXP-006` trigger decision, and per-intent breakdown: [phase4_model_improvement.md](phase4_model_improvement.md).

**Selected model highlights (`EXP-005` vs `EXP-001`):** Accuracy **`+9.19` pts** (`82.36% → 91.55%`), Macro-F1 **`+12.22` pts** (`79.32% → 91.54%`), errors **`-52.1%`** (`353 → 169`), both zero-F1 intents eliminated (`card_swallowed`: `0.00 → 0.96`; `virtual_card_not_working`: `0.00 → 0.88`), ECE **`9.2x` lower** (`0.3798 → 0.0415`, now mildly over-confident with `mean_signed_gap = +0.0406`). `EXP-006` (mild class weighting) slightly underperformed unweighted CE (`0.9135` vs `0.9154` Macro-F1) and was rejected. Offline reload of `checkpoints/exp005_e8_lr5e5/best/` verified exact metrics (`val_loss = 0.376702`, `macro_f1 = 0.9154`).

![Phase 4 Metrics Comparison](assets/phase4_experiment_metrics_comparison.png)

![Phase 4 Training and Validation Loss Curves](assets/phase4_experiment_loss_curves.png)

![Baseline vs Selected Model Confusion Matrices](assets/phase4_baseline_vs_best_confusion.png)

![Per-Intent F1 Change vs Baseline](assets/phase4_per_intent_f1_delta.png)

![Calibration and Risk-Coverage Comparison](assets/phase4_calibration_and_risk_coverage_comparison.png)

![Efficiency and Calibration Summary](assets/phase4_efficiency_comparison.png)

## 10. Phase 5A — Confidence Calibration (`EXP-005`)

Full report: [phase5a_calibration_report.md](phase5a_calibration_report.md) · Saved temperature parameter: [`configs/calibration_exp005.json`](../configs/calibration_exp005.json).

- **Method:** Post-hoc temperature scaling optimizing NLL via bounded 1D search, evaluated with **stratified 5-fold cross-fitting** (`seed = 42`). Weights untouched (`EXP-005`).
- **Stability:** `T_cv = 1.2542 ± 0.0060` across 5 folds (`T_final = 1.254235`); every fold improved out-of-fold NLL.
- **Measured out-of-fold improvements (`EXP-005` raw → calibrated OOF):**
  - `ECE (15 bins)`: `0.0415 → 0.0287` (`-30.8%`) | `MCE`: `0.8012 → 0.2394` (`-70.1%`)
  - `NLL`: `0.3767 → 0.3498` (`-7.1%`) | `Brier`: `0.1367 → 0.1321` (`-3.4%`)
  - `mean_confidence`: `0.9562 → 0.9266` (`mean_signed_gap: +0.0406 → +0.0111`)
  - High-confidence errors: `≥ 0.80`: `89 → 76` (`-14.6%`); `≥ 0.90`: `72 → 46` (`-36.1%`)
- **Invariance verified:** `2,001 / 2,001` Top-1 predictions **and** full 77-class rankings identical (`Acc = 0.9155`, `Macro-F1 = 0.9154`).

![Reliability Diagram Before vs After Temperature Scaling](assets/phase5a_reliability_raw_vs_calibrated.png)

![Confidence Distributions Before vs After Temperature Scaling](assets/phase5a_confidence_raw_vs_calibrated.png)

## 11. Phase 5B — Multi-Signal Uncertainty & Out-of-Scope Evaluation

Full report: [phase5b_uncertainty_report.md](phase5b_uncertainty_report.md).

### 11.1 Milestone 5B.1 — In-Distribution Error Detection (`val.jsonl`, `n = 2,001`)

Implementation commit: `5552cde`.

Evaluated strictly on cached `EXP-005` validation logits (`outputs/phase5a/calibration/val_logits.npy`, `n = 2,001`, `T_final = 1.254235`, `169` errors = `8.45%` prevalence). Positive class: **misclassification (`pred != y_true`)**. All signals oriented so **higher = more uncertain**.

- **Signal definitions:** `msp_uncertainty = 1 - max(p)`, `margin_uncertainty = 1 - (p1 - p2)`, `normalized_entropy = H(p) / log(77)`, `energy = -T * logsumexp(z / T)`.
- **Validation reuse caveat:** `val.jsonl` was previously used for Phase 4 model selection (`EXP-005`) and Phase 5A temperature fitting (`CAL-001`). LR combinations use 5-fold cross-fitting (`seed = 42`), but mild selection bias remains until final blind `test.jsonl` evaluation.

| Signal | AUROC | AUPRC | AURC | Risk@80% | Risk@90% |
| --- | ---: | ---: | ---: | ---: | ---: |
| `margin_uncertainty` (`1 - (p1 - p2)`) | **0.9109** | 0.4729 | **0.012432** | 0.0169 | 0.0416 |
| `combo_avg_msp_margin` (equal avg, no fit) | 0.9103 | 0.4996 | 0.012556 | 0.0162 | 0.0416 |
| `msp_uncertainty` (`1 - max(p)`) | 0.9083 | **0.5031** | 0.012873 | **0.0156** | 0.0428 |
| `normalized_entropy` (`H(p) / log(77)`) | 0.9034 | 0.4800 | 0.013495 | 0.0162 | 0.0444 |
| `combo_lr_all4_oof` (5-fold LR) | 0.8889 | 0.4525 | 0.016184 | 0.0187 | **0.0411** |
| `combo_lr_msp_energy_oof` (5-fold LR) | 0.8879 | 0.4726 | 0.016451 | 0.0181 | 0.0422 |
| `energy` (`-T * logsumexp(z / T)`) | 0.8719 | 0.4236 | 0.017898 | 0.0244 | 0.0466 |

**Key takeaway:** Simple probability-based signals (`margin_uncertainty` and `msp_uncertainty`, or their parameter-free average) clearly outperform fitted LR combinations and raw free energy for **in-distribution** error detection (`98.44%` accuracy at `80%` coverage with `msp_uncertainty`).

![Uncertainty Signal Comparison Curves](assets/phase5b1_signal_comparison_curves.png)

![Base Uncertainty Signal Distributions](assets/phase5b1_signal_distributions.png)

### 11.2 Milestone 5B.2 — Robustness & Out-of-Scope Probes (Synthetic `eval`, `n = 90`)

Implementation commit: `e7d073c`.

> **Synthetic evidence note:** Evaluated on `90` independently authored, source-tagged synthetic probes (`15` × 6 categories, strictly disjoint from `24` `dev` probes; **not** real customer traffic). Small sample sizes provide directional evidence only. Official `test.jsonl` remained sealed.

| Binary Task (`pos / neg`) | `msp_unc.` AUROC | `margin_unc.` AUROC | `norm_entropy` AUROC | `energy` AUROC | `combo_avg_msp_margin` AUROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| `unrelated_vs_control` (`15 / 15`) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `unsupported_vs_control` (`15 / 15`) | 0.978 | 0.978 | 0.978 | **1.000** | 0.978 |
| `all_oos_vs_all_inscope` (`30 / 30`) | 0.911 | **0.921** | 0.909 | 0.909 | 0.918 |
| `all_flagged_vs_control` (`60 / 15`) | 0.938 | **0.941** | 0.932 | 0.933 | 0.939 |

- **Category behavior:** Clean controls achieved **`100.0%`** Top-1 accuracy (energy `[-8.87, -6.44]`, conf `[0.92, 0.99]`). Informal/typo queries dropped to **`66.7%`** Top-1 (`80.0%` Top-3). Multi-intent queries put both expected intents in Top-2 only **`20.0%`** of the time (`46.7%` Top-3) with `9/15` emitting `conf ≥ 0.80`; ambiguous probes had `5/15` emitting `conf ≥ 0.80`.
- **Overconfident OOS failure caught by energy:** `eval_unsup_13` (*"Do you support crypto staking rewards on Bitcoin deposits?"*) hit `96.66%` calibrated confidence (`beneficiary_not_allowed`), yet its energy (`-6.0431`) remained strictly above every clean control (`max = -6.4370`).
- **Recommended Phase 5C strategy:** Skip learned LR combiners. Combine calibrated **`margin_uncertainty` + `msp_uncertainty`** (or `combo_avg_msp_margin`) as the primary parameter-free uncertainty score with a secondary **`energy`** OOS guardrail (thresholds tuned strictly on in-distribution validation quantiles in Phase 5C). Do not rely on Top-2 disagreement alone to detect multi-intent queries.

![Uncertainty Signal Profiles by Category](assets/phase5b2_category_signal_robustness.png)

![OOS and Review Detection AUROC](assets/phase5b2_oos_detection_comparison.png)

## 12. Phase 5C.1 — Intelligent Routing Policy Engine (`ROUTE-CONSERVATIVE`)

Implementation commits: `224d6bc` (engine + tests), `2e81d52` (val calibration + config).

Config: [`configs/routing_policy_exp005.json`](../configs/routing_policy_exp005.json) · Engine: [`scripts/routing/`](../scripts/routing/) · Evaluator: [`scripts/eval_routing_5c1.py`](../scripts/eval_routing_5c1.py).

Implements the parameter-free strategy recommended in Phase 5B: (1) free-energy OOS guardrail checked first (`energy >= val q98 = -4.3022`), (2) `auto_handle` when calibrated `msp >= 0.90` and `margin >= 0.80`, (3) `clarify_with_top_k` (Top-3 suggestions) when `msp >= 0.55` and `margin >= 0.25`, and (4) `human_escalate` otherwise. Thresholds were derived strictly from in-distribution `val.jsonl` cached logits (`EXP-005` + `CAL-001`, `T = 1.254235`); `test.jsonl` remained sealed and synthetic probes were **never** used for tuning.

| Profile | OOS Energy Thr | `auto` Thr (`msp` / `margin`) | Auto Cov | Auto Acc | Err Catch | ID OOS False Rej |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| **`ROUTE-CONSERVATIVE` (selected)** | **-4.3022 (`q98`)** | **0.90 / 0.80** | **85.21%** | **97.30%** | **72.78%** | **2.05%** |
| `ROUTE-BALANCED` | -4.3022 (`q98`) | 0.85 / 0.70 | 87.76% | 96.75% | 66.27% | 2.05% |
| `ROUTE-HIGH-COV` | -3.6573 (`q99`) | 0.75 / 0.55 | 90.95% | 95.33% | 49.70% | 1.05% |
| `ROUTE-STRICT-OOS` | -5.1693 (`q95`) | 0.85 / 0.70 | 87.71% | 96.81% | 66.86% | 5.05% |

- **Selected tier breakdown (`val.jsonl`, `n = 2,001`):** `auto_handle`: `1,705` (`85.21%`, `97.30%` acc, `46` errors) · `clarify_with_top_k`: `185` (`9.25%`, `67.57%` Top-1, **`91.35%` Top-3 recall**) · `human_escalate`: `70` (`3.50%`, `42.86%` Top-1) · `out_of_scope_reject`: `41` (`2.05%`, `43.90%` Top-1). Intercepts **`123 / 169` (`72.78%`)** of all validation errors.
- **Diagnostic-only synthetic probe replay (`n = 90`, not used for tuning):** `in_scope_control`: `15/15` `auto_handle`; `unrelated_request`: `12` `oos_reject`, `2` `clarify`, `1` `escalate` (`0` auto); `unsupported_banking`: `12` `oos_reject`, `2` `escalate`, `1` `auto` (`eval_unsup_13` crypto staking); `informal_typo_abbrev`: `4` `auto`, `5` `clarify`, `6` `oos_reject` (showing why `requires_human_review = True` on OOS prevents silent drops of noisy queries); `multi_intent`: `7` `auto`, `4` `clarify`, `3` `escalate`, `1` `oos_reject`; `ambiguous_message`: `5` `auto`, `6` `clarify`, `2` `escalate`, `2` `oos_reject`.

![Phase 5C.1 Candidate Routing Policy Trade-offs](assets/phase5c1_routing_tier_tradeoff.png)

### 12.2 Phase 5C.2 — Cross-Fitted Optimization, Team Mapping & Cost Sensitivity

Implementation commits: `3d02032` (team map), `32a6331` (optimizer + tests), `b4157f0` (evaluation runner).

Support-team map: [`configs/support_team_map.json`](../configs/support_team_map.json) (`7` operational teams, `3` risk tiers: `37` low / `28` medium / `12` high, `77/77` intents verified) · Optimizer: [`scripts/routing/optimization.py`](../scripts/routing/optimization.py) · Evaluator: [`scripts/eval_routing_5c2.py`](../scripts/eval_routing_5c2.py).

- **Protocol & disclosures:** Strict **5-fold stratified cross-fitting** (`seed = 42`) on `val.jsonl` (`EXP-005` + `CAL-001`, `T = 1.254235`): thresholds are fit strictly on `4/5` and evaluated on the held-out `1/5`. Suspected OOS queries route to `suspected_oos_review` (clarification or manual review), **never** outright customer rejection. Synthetic Phase 5B.2 probes were **never** used for threshold tuning. **Validation reuse caveat:** `val.jsonl` was previously used for Phase 4 selection, Phase 5A calibration, Phase 5B.1 evaluation, and Phase 5C cross-fitting — treat OOF figures as slightly optimistic until final blind `test.jsonl` evaluation.

| Policy Family | Target | OOF Cov | Human Work | OOF Intent Acc | OOF Team Acc | Res. Errors (Int / Team) | High-Risk Res. | Cost / 1k (Illustrative) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `always_route` | base | 100.00% | 0.00% | 91.55% | **97.05%** | 169 / 59 | 22 | 7,021.99 |
| `confidence_only` | 97.5% | 84.41% | 15.59% | 97.63% | 99.23% | 40 / 13 | 8 | 3,915.04 |
| `confidence_only` | 98.0% | 82.46% | 17.54% | 98.12% | 99.33% | 31 / 11 | 6 | 3,740.63 |
| `confidence_only` | 99.0% | 55.17% | 44.83% | 99.09% | 99.82% | 10 / 2 | 1 | 5,371.81 |
| `confidence_margin` | 97.5% | 84.26% | 15.74% | 97.63% | 99.17% | 40 / 14 | 8 | 3,941.03 |
| **`confidence_margin`** | **98.0%** | **82.36%** | **17.64%** | **98.18%** | **99.39%** | **30 / 10** | **6** | **3,712.14** |
| `confidence_margin` | 99.0% | 53.52% | 46.48% | 99.44% | 99.91% | 6 / 1 | 1 | 5,395.30 |
| `energy_guarded (q98)` | 97.5% | 84.26% | 15.74% | 97.63% | 99.17% | 40 / 14 | 8 | 3,941.03 |
| **`energy_guarded (q98)`** | **98.0%** | **82.36%** | **17.64%** | **98.18%** | **99.39%** | **30 / 10** | **6** | **3,712.14** |
| `energy_guarded (q98)` | 99.0% | 53.52% | 46.48% | 99.44% | 99.91% | 6 / 1 | 1 | 5,395.30 |

- **Key operational finding:** Every target (`97.5%`, `98.0%`, `99.0%`) was satisfied on `5/5` fit folds and exceeded out-of-fold. `65.1%` of `always_route` intent errors (`110/169`) still land in the **right support team**. On in-distribution `val.jsonl`, `energy_guarded (q98)` produces identical auto-coverage to `confidence_margin` while explicitly tagging **`40` (`2.0%`)** of review items as `suspected_oos_review` (`tau_energy = -4.3047`).
- **Illustrative cost model & sensitivity** *(assumptions only, not bank billing data: `auto=1`, `review=10`, `wrong_auto=50 × {low:1.0, med:1.5, high:2.5}`)*: At base costs (`5x` ratio), `confidence_margin@98` / `energy_guarded@98` cut illustrative cost by **`47.1%`** (`7,021.99 → 3,712.14` / 1k). Sensitivity across `review ∈ {5, 10, 20}` and `wrong_auto ∈ {20, 50, 100, 200}`: `always_route` wins only at `1x`; `confidence_only@97.5` wins at `2x–2.5x`; `confidence_margin@98` / `energy_guarded@98` win at **`4x–10x`**; `confidence_margin@99` / `energy_guarded@99` win at **`≥ 20x`**.
- **Diagnostic-only OOS false-accept replay** (`n = 30` synthetic OOS probes, not tuned on): `always_route` `30/30` (`100.0%`), all selective policies `@98.0%` **`1/30` (`3.33%`)** (`eval_unsup_13` crypto staking), and `@99.0%` `0/30` (`0.0%`, but clean control auto-rate drops to `53.3%`). `energy_guarded@98` flags **`24/30` (`80%`)** of OOS probes — and `6/15` (`40%`) of typo probes — as `suspected_oos_review` for manual triage rather than silent rejection.

![Phase 5C.2 Cross-Fitted Coverage vs Accuracy](assets/phase5c2_policy_coverage_vs_accuracy.png)

![Phase 5C.2 Cost Sensitivity and Residual Errors](assets/phase5c2_cost_sensitivity_analysis.png)

![Phase 5C.2 Diagnostic OOS False-Accept Replay](assets/phase5c2_oos_false_accept_diagnostic.png)

## 13. Phase 5D — Final Reliability Evaluation & Runtime Integration

Implementation commits: `df88076` (OOS review naming + high-risk overrides), `2c7a072` (exported policies + parity audit), `35c0602` (offline predictor + integration tests).

Exporter & parity audit: [`scripts/export_policies_5d.py`](../scripts/export_policies_5d.py) · Offline runtime predictor: [`scripts/inference.py`](../scripts/inference.py) · Integration tests: [`tests/test_inference_integration.py`](../tests/test_inference_integration.py).

- **Optimizer ↔ runtime consistency audit:** Unified suspected-OOS action naming to `suspected_oos_review` (clarification or manual review, **never** outright customer rejection) across [`scripts/routing/policy.py`](../scripts/routing/policy.py) and [`scripts/eval_routing_5c1.py`](../scripts/eval_routing_5c1.py). Verified **`0` mismatches** across all `2,001 × 3 = 6,003` row decisions between `optimization.predict_policy_masks` and `policy.route_batch`.
- **Full-fit runtime policy configs** *(fitted on full `val.jsonl`, `fit_scope = "dev_val_full_fit"`; use Section 12.2 5-fold cross-fitted metrics for unbiased generalization estimates; `test.jsonl` remains sealed)*:

| Policy File | Policy ID | `auto_min_msp` / `margin` | OOS Energy (`q98`) | Full-Fit Cov | Full-Fit Int. Acc | Full-Fit Team Acc | High-Risk Res. |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [`configs/policy_efficiency_975.json`](../configs/policy_efficiency_975.json) | `POLICY-EFFICIENCY-975` | `0.905 / 0.825` | `-4.3022` | 84.71% | 97.52% | 99.17% | 8 |
| **[`configs/policy_balanced_980.json`](../configs/policy_balanced_980.json) (default)** | **`POLICY-BALANCED-980`** | **`0.920 / 0.850`** | **`-4.3022`** | **82.81%** | **98.07%** | **99.34%** | **6** |
| [`configs/policy_strict_990.json`](../configs/policy_strict_990.json) | `POLICY-STRICT-990` | `0.965 / 0.975` | `-4.3022` | 53.52% | 99.44% | 99.91% | 1 |

- **High-risk stricter override sweep on `POLICY-BALANCED-980` (`12` high-risk intents):**

| Override Variant | `high_risk` (`msp` / `margin`) | Auto Cov | Int. Acc | Team Acc | High-Risk Res. Errors | High-Risk Overrides |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `uniform_balanced_980` | *(none)* | 82.8% | 98.07% | 99.34% | 6 | 0 |
| `high_risk_msp95_mrg90` | `0.950 / 0.900` | 81.7% | 98.16% | 99.33% | 4 (`-33%`) | 23 |
| `high_risk_msp97_mrg94` *(proposed)* | `0.970 / 0.940` | 79.2% | 98.23% | 99.31% | 3 (`-50%`) | 73 |
| `high_risk_msp985_mrg97` | `0.985 / 0.970` | 74.3% | 98.25% | 99.33% | 2 (`-67%`) | 170 |

> **Proposed enhanced high-risk protection configuration (requires final evaluation):** Layering `high_risk_auto_min_msp = 0.970` and `high_risk_auto_min_margin = 0.940` onto `POLICY-BALANCED-980` is documented as a **proposed runtime variant** rather than yet promoted to default. On `val.jsonl`, it halves high-risk residual errors (`6 → 3`, `-50%`) and raises auto intent accuracy (`98.07% → 98.23%`) while trimming automation coverage by `3.6` percentage points (`82.8% → 79.2%`, `73` overrides). Confirm this variant against the uniform default during final blind `test.jsonl` evaluation before deployment sign-off.

- **Integrated offline inference (`IntentFitPredictor`, `cuda:0` RTX 4050, `POLICY-BALANCED-980`):**
  - Accepts raw customer text and returns calibrated intent, Top-3 suggestions (each enriched with `support_team` and `risk_tier`), uncertainty signals, `action`, `requires_human_review`, `reason_code`, human-readable `explanation`, and `limitation_note`.
  - Verified strictly offline (`HF_HUB_OFFLINE=1`, `local_files_only=True`, `use_kernels=False`).
  - **Latency (`32` single runs, `batch = 16`):** Single-query **`mean = 7.75 ms`**, **`p50 = 6.79 ms`**, **`p95 = 9.36 ms`** (`min = 6.17 ms`, `max = 22.66 ms`); Batch-16 **`9.48 ms` total (`0.59 ms`/query)**.
  - **Single-vs-batch consistency:** `16/16` intent matches, `16/16` routing-action matches, **`max_abs_confidence_diff = 0.0`**.

## 14. Phase 6A — Product Architecture & API Contracts

Specification commit: `a982c28`.

Full specification (diagrams, SQLite DDL, JSON contracts, risks, Phase 6B–6E plan): [phase6a_architecture.md](phase6a_architecture.md).

- **Stack:** React + TypeScript + Vite + Tailwind CSS (`node v24.19.0`, `npm 11.17.0` verified) · FastAPI + Pydantic (`pydantic 2.14.4` installed; `fastapi`, `uvicorn`, `python-multipart`, `httpx` to be added in Phase 6B) · SQLite WAL (`stdlib sqlite3`).
- **Core architectural commitments:** Reuse `IntentFitPredictor` directly via a single `lifespan`-loaded instance serialized with a `threading.Lock` (hot policy swaps without reloading DistilBERT); tag every metric payload with `evidence_source` (`live_operational`, `experimental_validation`, `synthetic_diagnostic`, `runtime_benchmark`); keep raw customer text **unpersisted by default** (`INTENTFIT_STORE_RAW_TEXT=false`, SHA-256 + length metadata stored); never auto-retrain from human review feedback; bind locally to `127.0.0.1` without unnecessary auth/LLM/infra complexity; keep `test.jsonl` sealed.
- **No implementation yet:** Phase 6A covers architecture and contracts only; Phase 6B (Backend) proceeds incrementally starting with Milestone 6B.1 below.

### 14.1 Milestone 6B.1 — Backend Foundation

Implementation commit: `67f5176`.

- **Backend dependencies installed ([`requirements-backend.txt`](../requirements-backend.txt), ML pins unchanged):** `fastapi==0.168.4`, `uvicorn==0.58.0`, `python-multipart==0.0.37`, `httpx==0.29.0` (verified `torch==2.11.0+cu128`, `transformers==5.27.1`, `datasets==5.2.0`, `scikit-learn==1.9.1`, `pandas==3.1.2`, `numpy==2.4.6`, `matplotlib==3.11.2`, `scipy==1.17.1`, `pydantic==2.14.4` unchanged).
- **Implemented:** `backend/settings.py` (localhost `127.0.0.1`, restricted CORS, `store_raw_text=False`, `5 MiB`/`1,000` row caps, `max(preset, override)` high-risk rule), `backend/schemas.py`, `backend/services/inference_service.py` (thread-safe singleton `IntentFitPredictor` wrapper + hot policy swap without reloading weights), `backend/routers/health.py` (`/api/v1/health`, `/api/v1/ready`), `backend/main.py` (`StarletteHTTPException` uniform error envelope, sanitized validation errors without echoing raw customer text), and `tests/test_backend_health.py`.
- **Verification:** Ruff clean (`60` files formatted), pytest `60 passed in 10.30s` (includes real offline `EXP-005` load, hot swap to `strict` + high-risk `0.970 / 0.975`, and live single-query prediction).

### 14.2 Milestone 6B.2 — PostgreSQL Persistence & Live Triage

Implementation commits: `4336cd7` (PG deps/settings/privacy), `24c2e45` (ORM/pool/repository), `af493b5` (Alembic migration), `26bbc33` (Live Triage + readiness).

- **Database stack update (replaces SQLite plan):** Local **PostgreSQL Server 18.1** (`postgresql-x64-18`, running on `127.0.0.1:5432`, accepting connections, password auth enabled) + **`sqlalchemy==2.0.59`**, **`alembic==1.20.1`**, **`psycopg[binary]==3.3.11`** recorded in [`requirements-backend.txt`](../requirements-backend.txt). All existing ML and FastAPI dependency pins verified identical.
- **Persistence & migrations:** `backend/models.py` (`batches`, `tickets`, `ticket_reviews`, `routing_config_history` with `JSONB`, UTC `DateTime(timezone=True)`, `CheckConstraint`s, foreign keys, and indexes), `backend/database.py` (pooled engine, `pool_pre_ping=True`, `session_scope()` auto-rollback, credential-safe `SELECT 1` health check), `backend/privacy.py` (SHA-256 hashing, PII redaction, CSV formula neutralization), `backend/repository.py` (lifecycle transition checks, transactional writes), and reproducible Alembic migration `0001_initial_postgresql_schema.py` (offline `upgrade`/`downgrade` SQL emit verified exit `0`).
- **Live Triage & readiness:** `POST /api/v1/triage` (runs singleton inference **first**, persists transactionally only on success, returns calibrated intent, Top-3 candidates, uncertainty signals, support team, risk tier, explanation, effective policy thresholds, latency, and `ticket_id`; returns `503` on DB/model outage and `422` without echoing raw text on invalid input), `GET /api/v1/tickets/{ticket_id}`, and updated `/api/v1/health` + `/api/v1/ready` verifying **both** model singleton and PostgreSQL connectivity.
- **Live PostgreSQL 18.1 verification (PASSED):**
  - Connectivity verified (no credentials exposed) to both `intentfit` and `intentfit_test` (`127.0.0.1:5432`, user `intentfit_app`, `server_version = 18.1`).
  - `alembic upgrade head` applied `0001_initial_pg` to `intentfit` (`['alembic_version', 'batches', 'routing_config_history', 'ticket_reviews', 'tickets']`; `0` test rows written — verified `tickets=0, reviews=0, batches=0, config_history=0`).
  - Exclusively on `intentfit_test`: Alembic `upgrade head → downgrade base → upgrade head` passed, invalid `CHECK` constraint transaction rolled back (`batches=0`), `/api/v1/ready` returned `200`, real offline `EXP-005` Live Triage persisted transactionally and matched `GET /api/v1/tickets/{ticket_id}` (`stored_text = NULL` by default; redacted `[EMAIL]` when `store_raw_text=True`), review lifecycle transition and `routing_config_history` audit rows verified (`tickets=2, reviews=1, config_history=1`).
  - **Ruff:** `All checks passed!` (`68` files formatted). **pytest:** **`64 passed, 0 skipped in 11.09s`**.

### 14.3 Milestone 6B.3 — Operational Features

Implementation commits: `d513338` (migration `0002` + Alembic fix), `d411203` (Review Queue), `613b552` (Batch Processing), `19a21f9` (Overview + Routing Config).

- **Migration & warning fix:** Added `path_separator = os` to [`alembic.ini`](../alembic.ini) (zero deprecation warnings) and created Alembic revision `0002_clarify_decision` allowing `request_clarification` in `ticket_reviews.decision`. Applied cleanly to `intentfit` (`tickets=0, batches=0, reviews=0, config_history=0`).
- **Implemented APIs (all reusing singleton `IntentFitPredictor` & repository layer):**
  - **Review Queue (`backend/routers/queue.py`):** `GET /api/v1/queue` (filters, allow-listed sorting, pagination), `GET /api/v1/queue/{ticket_id}`, `PATCH /api/v1/queue/{ticket_id}/review` (`confirm`, `correct`, `reassign`, `request_clarification`, `resolve`; `409` on invalid transitions, `422` on unknown intents/teams, zero auto-retraining).
  - **Batch Processing (`backend/services/batch_service.py`, `backend/routers/batches.py`):** `POST /api/v1/batches` (CSV/JSON `<= 5 MiB`, `<= 1,000` rows, per-row errors, chunked `32`-row batched singleton inference), `GET /api/v1/batches`, `GET /api/v1/batches/{batch_id}`, `GET /api/v1/batches/{batch_id}/export?format=csv|json` (formula-injection neutralized).
  - **Operational Overview (`backend/services/metrics_service.py`, `backend/routers/overview.py`):** `GET /api/v1/overview` returning strictly PostgreSQL aggregations (empty states when 0 rows; `verified_operational_accuracy` computed strictly from human `confirm`/`correct` reviews with `evaluated_count`).
  - **Routing Configuration (`backend/routers/routing_config.py` + startup restore in `backend/main.py`):** `GET`/`PUT /api/v1/config/routing` supporting `efficiency`, `balanced`, `strict` + optional enhanced high-risk protection (`max(preset, override)` independently per threshold), hot-swapped without reloading model weights, persisted in `routing_config_history`, and restored on backend restart.
- **Verification:** Ruff clean (`76` files formatted), pytest **`66 passed in 13.58s` (`0` skipped, `0` warnings)** including full isolated `intentfit_test` workflow, partial batch failures, CSV export safety, concurrent triage under singleton lock, and restart config restoration. Fixed `backend/migrations/env.py` to prioritize `config.attributes["db_url"]` during programmatic Alembic runs.

### 14.4 Milestones 6B.4 & 6B.5 — Model Intelligence & Backend Verification

Implementation commit: `15b055c` (snapshot builder, Model Intelligence API, OpenAPI exporter).

- **Model Intelligence snapshot & API (6B.4):** [`scripts/build_model_intelligence_snapshot.py`](../scripts/build_model_intelligence_snapshot.py) reproducibly generates `configs/model_intelligence_snapshot.json` (`136,207` bytes, `4,414` lines, **`missing_artifacts = []`**, SHA-256 `5945be6289d297c6a3bfa9b7f2ade63b8d268cb9bb64fd1155458c14a5af09f7`, byte-identical across consecutive runs) from verified Phase 1–5D JSONs under `outputs/` and `configs/support_team_map.json`. Covers dataset stats, `EXP-001` vs `EXP-005`, 6-experiment leaderboard, 77-intent F1 table, training curves, confusion pairs, `CAL-001` calibration, Phase 5B.1 uncertainty signals, Phase 5B.2 synthetic probes (`evidence_source = "synthetic_diagnostic"`), Phase 5C.2 cross-fitted routing & illustrative cost sensitivity, Phase 5D high-risk override sweep & latency benchmark, and curated limitations. Served read-only via `GET /api/v1/model-intelligence` (`404` honestly if absent).
- **OpenAPI contract & endpoint inventory (6B.5):** [`scripts/export_openapi.py`](../scripts/export_openapi.py) reproducibly generates `docs/api/openapi.json` (`67,592` bytes, `2,481` lines, `13` paths, SHA-256 `d8e7e5add8dff4310ad192c24dd04216ea1ae93de023da9306e15752e793a9c0`, byte-identical across consecutive runs) with zero model weights or DB credentials required: `/health`, `/ready`, `/triage`, `/tickets/{ticket_id}`, `/queue`, `/queue/{ticket_id}`, `/queue/{ticket_id}/review`, `/batches`, `/batches/{batch_id}`, `/batches/{batch_id}/export`, `/overview`, `/config/routing`, `/model-intelligence` (all under `/api/v1`).
- **Artifact distribution status:**
  - `docs/api/openapi.json`: **Gitignored & generated on demand** (`python scripts/export_openapi.py` or live `/openapi.json`) — zero weight/DB dependency, avoids redundant large diffs in Git.
  - `configs/model_intelligence_snapshot.json`: **Committed at `caffecb`** (approved exception via `ALLOW_LARGE_COMMIT=1` strictly for this readable, reproducible experimental evidence artifact; normal commit-size protections remain enabled for all application code).
- **End-to-end backend verification (6B.5):**
  - **Ruff:** `All checks passed!` (`81` files formatted).
  - **pytest:** **`71 passed`** (`0` skipped, `0` warnings) across unit, OpenAPI contract, upload limits (`413`/`415`/`422`), privacy/redaction, concurrency + live policy switching, offline model inference, and isolated `intentfit_test` PostgreSQL tests.
  - **Dependency pins:** `0` mismatches across all `16` verified ML + backend packages.
  - **Measured API-level latency (`n = 24`, FastAPI HTTP + `EXP-005` on `cuda:0` + PostgreSQL 18.1 write):** **`mean = 9.41 ms`**, **`p50 = 9.16 ms`**, **`p95 = 11.24 ms`**, `max = 13.87 ms` (model-only inside API: `mean = 5.42 ms`, `p50 = 5.28 ms`, `p95 = 5.93 ms`).
  - **Database isolation:** `intentfit` verified clean (`tickets=0, batches=0, ticket_reviews=0, routing_config_history=0`).

## 15. Phase 6C.1 — Frontend Foundation (`frontend/`)

- **Stack (offline-capable, zero CDN deps):** React `19`, TypeScript `5.8`, Vite `6.4`, Tailwind CSS `4.1` (proxying `/api` → `http://127.0.0.1:8000` in dev; builds statically to gitignored `frontend/dist/`).
- **Implemented:**
  - Typed API client & contracts: [`frontend/src/api/types.ts`](../frontend/src/api/types.ts), [`frontend/src/api/client.ts`](../frontend/src/api/client.ts) (uniform `ApiError` parsing, zero fake fallback data).
  - Shell & shared UI: `AppShell.tsx` (slate-navy sidebar, live `/api/v1/health` indicator, active policy chip, sealed `test.jsonl` note), `Badges.tsx` (`ActionBadge`, `RiskBadge`, `StatusBadge`, `EvidenceBadge`), `StateViews.tsx` (`ErrorBanner`, `EmptyState`, `LoadingState`).
  - Pages: `OverviewPage.tsx` (live PostgreSQL stats & honest empty state), `LiveTriagePage.tsx` (real offline inference, Top-3 candidates, 4 uncertainty signals, explanation, privacy flag, labeled synthetic demo chips), `RoutingConfigPage.tsx` (`Efficiency`/`Balanced`/`Strict` + proposed Enhanced High-Risk Protection toggle using `max(preset, override)`, persisted change history), and honest Phase 6D placeholders for Review Queue, Batch Processing, and Model Intelligence.
- **Verification:** `npm run typecheck` (`tsc --noEmit`) exit `0`; `npm run build` exit `0` (`957 ms`, `dist/assets/index-*.js` `252.83 kB` / `gzip 76.48 kB`, `index-*.css` `20.10 kB` / `gzip 4.72 kB`).

### 15.2 Phase 6C — Complete Modules, Vitest & Live Browser E2E Verification

Implementation commits (dependency order): `ddc84ca` (`.env` precedence + PG isolation tests), `4c23df5` (`vitest` + `package-lock.json`), `6952b18` (API client/types/Vitest/favicon), `3559cc8` (Review Queue), `c8997aa` (Batch Processing), `9640719` (Model Intelligence), `7639245` (App wiring + UTC format).

- **Completed modules:**
  - `ReviewQueuePage.tsx`: filters (`status`, `team`, `risk_tier`, `action`), client-side page search, allow-listed sort, pagination, split master-detail breakdown, privacy-aware message display, `confirm` / `correct` (77-intent dropdown) / `reassign` / `request_clarification` / `resolve`, review history.
  - `BatchProcessingPage.tsx`: CSV/JSON upload (`<= 5 MiB`, `<= 1,000` rows), validation & processing states, batch history, distributions, per-record error table, filtering, formula-safe CSV/JSON export links.
  - `ModelIntelligencePage.tsx`: `6` provenance-tagged tabs (`Experiments & Curves` with inline SVG loss charts, `Dataset & Intents`, `Calibration & Signals`, `Synthetic Probes`, `Routing & Latency`, `Limitations`) fed strictly by `GET /api/v1/model-intelligence`.
  - Foundational Vitest suite: [`frontend/src/api/client.test.ts`](../frontend/src/api/client.test.ts) (`4 passed in 21 ms`).
- **Live desktop browser verification (`1440×900`, FastAPI + `EXP-005` on `cuda:0` + Vite + PostgreSQL 18.1):**
  - All `6` pages exercised interactively against real API responses; **`0` console errors** and **`0` failed network requests (`38/38` HTTP `200`)** after fixes.
  - **Live issues caught & fixed during verification:**
    1. `ModelIntelligencePage` schema key alignment (`total_train_split_rows`, `distilbert_token_length.p100`, `ece_15_bins`, `mce_15_bins`, `predicted_label`) — fixed both missing values and React duplicate-key warnings.
    2. `index.html` inline SVG favicon added to eliminate `favicon.ico` `404`.
    3. `RoutingConfigPage` timestamp formatted cleanly as UTC ISO (`Z`) to match its column label.
  - **Honest operational notes & follow-up corrections:**
    - **Direct browser `<input type="file">` upload is pending manual verification** (the DevTools MCP sandbox blocked access to files outside its configured workspace roots; `sample_batch.csv` was uploaded via `POST /api/v1/batches` and verified in the Batch Processing UI).
    - The initial E2E `sample_batch.csv` row 1 contained an unquoted comma; `csv.DictReader` faithfully parsed `"My new debit card arrived today"`. Properly quoted comma-containing CSV messages are now verified by unit regression tests (`parse_batch_upload`).
    - `.env` precedence fixed in [`scripts/env_config.py`](../scripts/env_config.py): `load_workspace_env()` now defaults to `override=False` so explicitly supplied environment variables (`DATABASE_URL`, etc.) take priority over `.env`. PostgreSQL test isolation regression tests now also verify `SELECT current_database()` ends with `_test` before any destructive `TRUNCATE` or migration downgrade (and never automatically delete application DB records).
- **Final frontend checks:** `npm run typecheck` exit `0`, `npm test` **`4 passed`**, `npm run build` exit `0` (`646 ms`, `295.79 kB` JS / `gzip 84.53 kB`, `23.16 kB` CSS / `gzip 5.18 kB`).

![IntentFit Operational Overview](assets/phase6c_overview.png)

![IntentFit Live Triage](assets/phase6c_live_triage.png)

![IntentFit Review Queue](assets/phase6c_review_queue.png)

![IntentFit Batch Processing](assets/phase6c_batch_processing.png)

![IntentFit Model Intelligence](assets/phase6c_model_intelligence.png)

![IntentFit Routing Configuration](assets/phase6c_routing_config.png)

## 15.1 Phase 5E: Semantic Relevance & OOS Hardening (Finalized — No Guardrail Integrated)

**Detailed report:** [`docs/phase5e_semantic_relevance_report.md`](phase5e_semantic_relevance_report.md) — **finalized as investigation and evaluation only; `EXP-005`, `CAL-001`, and `POLICY-BALANCED-980` remain unchanged, with no production inference or frontend modifications.**  
**Commits:** `91fb4e2` (`scripts/relevance/` scorers + disjoint probes), `e81b2af` (`embeddings.py` + standalone `plots.py`), `1ecbf64` (`scripts/eval_relevance_5e.py`, 466 lines after modular refactor from 1,014 lines), `0bfe7ce` (`tests/test_relevance_scorers.py`, `6 passed`).

- **Root cause confirmed in `train.jsonl`:** `"apple"` appears `54` times (`53/54` = `98.1%` in `apple_pay_or_google_pay`), explaining `"i want an apple"` → `97.68%` confidence (`energy = -7.169`). By contrast, `"i want a banana"` (`0` occurrences) scores `30.66%` (`energy = -2.046`) and is cleanly flagged. `"crypto"` appears `19` times (`12` `top_up_reverted`, `7` `beneficiary_not_allowed`), explaining high-confidence crypto staking misclassification (`95.66%`).
- **Controlled evaluation (`val.jsonl` quantiles only; `test.jsonl` sealed):**
  - `configs/probes_dev_5e.jsonl` (`36` probes incl. `4` manual regressions) and strictly disjoint `configs/probes_eval_5e.jsonl` (`96` unseen probes, `12 × 8` categories).
  - **Fine-tuned embeddings (`ft_proto_*`, `ft_knn_*`)** inherit spurious shortcuts and flag **`0`** additional `val` auto-handles at `q02`. **`ft_domain` inverts** (`AUROC = 0.2338` OOS vs ID; centroid norm `0.4222`).
  - **Frozen pretrained DistilBERT (`pt_knn_k5 q02`)** catches both manual regressions (`"i want an apple"`, crypto staking) **but fails unseen generalization**: misses the unseen corporate-payroll OOS failure (`eval OOS FAR = 2.78%`), jumps legitimate short-banking false reviews from `16.67%` → **`58.33%`** (and typos `66.67%` → **`83.33%`**), and nearly doubles GPU forward latency (`+7.31 ms` extra encoder + `17.05 ms` kNN).
  - **TF-IDF lexical baseline (`tfidf_k5 q02 = 0.2805`)** achieves **`0.00%` unseen OOS FAR** (`0/36`) with **`0` extra unseen ID false reviews** (`-0.70 pp` val coverage), strong lexical-trap AUROC (`tfidf_k1 = 0.9491`), yet still misses `"i want an apple"` (`0.3676`) and crypto staking (`0.3343`) and takes `13.15 ms` unoptimized.
- **Decision & remaining limitations:** **Do not integrate any new guardrail into production inference right now.** Keep `POLICY-BALANCED-980` as default. Remaining limitations:
  1. **Spurious lexical shortcuts persist** in fine-tuned `EXP-005` (`"apple"`, `"crypto"`); fixing them cleanly requires training-time remedies (curated OOS / polysemous negative examples or an explicit `out_of_scope` class) in a future retraining phase rather than post-hoc embedding thresholds or hardcoded word lists.
  2. **Validation reuse:** `val.jsonl` was reused across model selection, `CAL-001`, policy optimization, and Phase 5E quantile fitting (`q01`/`q02`/`q05`); `data/splits/test.jsonl` remains sealed.
  3. **Synthetic probe scale:** `probes_eval_5e.jsonl` (`96` rows, `12` per category) is small and synthetic (`1` query shifts a category rate by `8.33 pp`), so `0%` probe FAR must not be interpreted as a production guarantee.
  4. **Latency / candidate note:** `tfidf_k5` (`val q02 = 0.2805`) remains logged as a future benchmark candidate only (needs sparse top-`k` scoring to eliminate the `13.15 ms` `.toarray()` cost, and still misses `"i want an apple"` / crypto staking).
  5. **Pending manual UI check:** Direct browser `<input type="file">` upload remains pending manual verification against `outputs/phase6c/sample_batch.csv`.

![Phase 5E AUROC comparison](assets/phase5e_signal_auroc.png)

![Phase 5E OOS FAR vs ID false review trade-off](assets/phase5e_policy_tradeoff.png)

![Phase 5E auto-handle rate by unseen category](assets/phase5e_category_rates.png)

## 16. Key Technical Decisions & Supporting Evidence

| Decision | Evidence / Rationale |
| --- | --- |
| Workspace-isolated storage on `E:` (`.env` + `scripts/env_config.py` + kernel `env`) | System drive `C:` has only `~3.5 GiB` free; project drive has `~446 GiB` free. Verified `0` bytes in `%USERPROFILE%\.cache\huggingface`. |
| Install `torch==2.11.0+cu128` explicitly from PyTorch index first | Combined index dry-run selected CPU-only `torch 2.16.0` from PyPI; `cu128` ensures CUDA on RTX 4050 (CC `8.9`) with broader driver compatibility than `cu130`. |
| Preserve raw text (no stripping of punctuation, currency, acronyms) | Phase 1 showed `£`/`$`/`€` and acronyms (`ATM`, `PIN`, `SWIFT`, `SEPA`) carry semantic intent signal; `distilbert-base-uncased` handles casing natively. |
| `max_length=128` + dynamic batch padding (`DataCollatorWithPadding`) | Phase 1 measured `max=98` tokens (`0` rows > `128`), `median=13`, `p95=37`; yields zero truncation and `1.3 GiB` peak VRAM at `bs=16`. |
| Pure PyTorch FP16 loop (no Hugging Face `Trainer` / `accelerate`) | Avoids unnecessary dependencies, ensures explicit VRAM/RAM/disk monitoring, atomic `save_total_limit=1`, and strict `test.jsonl` guard. |
| `use_kernels=False` on `from_pretrained(...)` | Fixes `transformers 5.27.1` offline error where `model.train()` tries to fetch `kernels-community/activation` from the Hub. |
| Select best checkpoint by validation `macro_f1` | `5.34x` class imbalance makes raw accuracy under-weight tail classes (`35`–`61` rows). |
| Separate modular packages (`scripts/eda/`, `scripts/training/`, `scripts/uncertainty/`, `scripts/routing/`, `scripts/relevance/`) + Ruff/pytest | Keeps each responsibility cohesive and independently testable (`79` passing tests, Ruff clean). |

## 17. Ongoing Documentation & Repository Workflow

- Update this document after every subsequent phase (Phase 5B onward): record new findings, append to Section 9, add compressed real visuals to `docs/assets/` when useful, and link the detailed phase report.
- Never overwrite baseline metrics (`exp-001`) or fabricate results.
- Never commit secrets, `.env`, `.venv/`, `.cache/`, datasets, checkpoints, or generated outputs under `outputs/`.
- All contributors should enable the versioned commit-size pre-commit hook (`.githooks/pre-commit`) via `.\scripts\install_hooks.ps1` (or `git config core.hooksPath .githooks`). It checks staged changes with `scripts/check_commit_size.py` and blocks commits reaching `>= 600` changed lines or `>= 20` files unless intentionally overridden with `ALLOW_LARGE_COMMIT=1` and justified in the commit message. Never split cohesive work artificially to bypass monitoring.
