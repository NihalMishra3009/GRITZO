# Phase 4 — Automated Controlled Experiments Report

Date: 2026-12-24  
Base model (initialized independently per run): `distilbert/distilbert-base-uncased` (no externally fine-tuned checkpoints; never initialized from prior experiments).  
Splits: `data/splits/train.jsonl` (`8,002` rows) and `data/splits/val.jsonl` (`2,001` rows). **The official `test.jsonl` split was never accessed.**  
Preserved baseline: `EXP-001` (`checkpoints/baseline_distilbert/best/` and Phase 2 metrics remain untouched).

## 1. Controlled Setup & LR Schedule Interaction

Shared parameters across all experiments (`configs/phase4_experiments.json` extending `configs/baseline_distilbert.json`): `seed = 42`, `batch_size = 16`, `max_length = 128`, dynamic batch padding, `AdamW` (`weight_decay = 0.01`, `0.0` on bias/LayerNorm), `warmup_ratio = 0.1`, `max_grad_norm = 1.0`, `FP16` mixed precision on RTX 4050, `early_stopping_patience = 2` (Macro-F1, `EXP-002..EXP-006`). Validation loss is always **unweighted** cross-entropy so `val_loss` stays directly comparable across runs.

**How total epochs change the LR schedule:** With `warmup_ratio = 0.1` and `get_linear_schedule_with_warmup`, increasing `epochs` from `3 → 6 → 8` lengthens `total_steps` (`1,503 → 3,006 → 4,008`) and warmup (`150 → 300 → 400` steps). At the end of Epoch 3, `EXP-001` had already decayed to `LR = 0`, whereas `EXP-002` still retained `~55.6%` of its peak LR and `EXP-003` retained `~69.4%`. Gains between `EXP-001`, `EXP-002`, and `EXP-003` therefore reflect **both** additional training epochs **and** a slower linear LR decay.

## 2. Experiment Leaderboard (`val.jsonl`, `n = 2,001`, Ranked by Macro-F1)

| Rank | Exp ID | Epochs (Best/Ran) | LR | CW | Val Loss | Accuracy | **Macro-F1** | W-F1 | Macro P / R | Top-3 Acc | Errors | Zero-F1 | ECE (15) | NLL | Brier | AURC | Err ≥ 0.80 | Time | Peak VRAM |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **#1** | **`EXP-005`** | 8 (`5/7`, ES) | `5e-5` | No | 0.3767 | **0.9155** | **0.9154** | **0.9152** | 0.9222 / 0.9142 | **0.9710** | **169** | **0** | 0.0415 | 0.3767 | **0.1367** | 0.0124 | 89 | 255s | 1,320.5 MiB |
| #2 | `EXP-006` | 8 (`5/7`, ES) | `5e-5` | Yes (`α=0.25`) | 0.3825 | 0.9130 | 0.9135 | 0.9131 | 0.9205 / 0.9116 | 0.9695 | 174 | 0 | 0.0428 | 0.3825 | 0.1381 | 0.0124 | 92 | 263s | 1,320.5 MiB |
| #3 | `EXP-004` | 8 (`6/8`, ES) | `3e-5` | No | 0.3727 | 0.9105 | 0.9099 | 0.9106 | 0.9180 / 0.9084 | 0.9700 | 179 | 0 | 0.0425 | 0.3727 | 0.1427 | **0.0119** | 94 | 303s | 1,320.5 MiB |
| #4 | `EXP-003` | 8 (`6/8`, ES) | `2e-5` | No | **0.3720** | 0.9040 | 0.9007 | 0.9034 | 0.9091 / 0.8990 | 0.9685 | 192 | 0 | **0.0252** | **0.3720** | 0.1449 | 0.0138 | 59 | 302s | 1,320.5 MiB |
| #5 | `EXP-002` | 6 (`6/6`) | `2e-5` | No | 0.4113 | 0.8966 | 0.8887 | 0.8955 | 0.9046 / 0.8865 | 0.9700 | 207 | 0 | 0.0560 | 0.4113 | 0.1543 | 0.0152 | 36 | 218s | 1,317.6 MiB |
| #6 | `EXP-001` | 3 (`3/3`) | `2e-5` | No | 1.0987 | 0.8236 | 0.7932 | 0.8127 | 0.8193 / 0.7977 | 0.9490 | 353 | 2 | 0.3798 | 1.0987 | 0.4177 | 0.0434 | 0 | 107s | 1,317.6 MiB |

*ES = early stopping triggered (`patience = 2` on Macro-F1).*

## 3. Hypotheses, Outcomes & `EXP-006` Trigger Decision

- **`EXP-002` (6 ep, `2e-5`):** Confirmed Phase 3's underfitting hypothesis — **Macro-F1 jumped `+9.55` pts** (`0.7932 → 0.8887`), **zero-F1 dropped `2 → 0`**, and **ECE dropped `0.3798 → 0.0560`**. Still improving at Epoch 6 (`best_epoch = 6`).
- **`EXP-003` (8 ep, `2e-5`):** Further improved Macro-F1 (`+1.20` pts vs `EXP-002`, to `0.9007`), achieved the **lowest raw `val_loss` (`0.3720`) and lowest raw `ECE` (`0.0252`, `mean_signed_gap = -0.0020`)**. Early-stopped at Epoch 8 (`best_epoch = 6`).
- **`EXP-004` (8 ep, `3e-5`):** Improved Macro-F1 to `0.9099` (`+0.92` pts vs `EXP-003`) and achieved the **lowest `AURC` (`0.0119`)**. Early-stopped at Epoch 8 (`best_epoch = 6`).
- **`EXP-005` (8 ep, `5e-5`) — SELECTED WINNER:** Achieved highest **Macro-F1 (`0.9154`, `+12.22` pts vs baseline)**, **Accuracy (`0.9155`, `+9.19` pts)**, **Weighted-F1 (`0.9152`, `+10.25` pts)**, **Top-3 Accuracy (`0.9710`)**, lowest **Brier (`0.1367`)**, fewest **errors (`169`, `-52.1%` vs baseline)**, and fastest converged runtime (`255s`, early-stopped at Epoch 7 with `best_epoch = 5`).
- **`EXP-006` (`EXP-005` + mild dampened class weighting, `α = 0.25`):**
  - **Trigger (`outputs/phase4/exp006_decision.json`):** `triggered = true` because `contactless_not_working` (`train = 28`, `val = 7`) sat at `F1 = 0.83 < 0.85` (overall `mean tail F1 = 0.9163`).
  - **Train-only weights:** `min = 0.9020`, `max = 1.3700` (ratio `1.519x`, normalized mean `1.0`).
  - **Outcome (negative ablation — rejected):** Slightly **underperformed `EXP-005`** on every aggregate metric (`Macro-F1: 0.9135 vs 0.9154`, `Acc: 0.9130 vs 0.9155`, `val_loss: 0.3825 vs 0.3767`, `ECE: 0.0428 vs 0.0415`) and dropped `card_swallowed` F1 from `0.9565 → 0.9167` (`virtual_card_not_working` unchanged at `0.8750`). Standard unweighted CE wins once the model converges.

## 4. Selected Model (`EXP-005`) vs Baseline (`EXP-001`)

- **Zero-F1 elimination:**
  - `card_swallowed` (`tr=49`, `val=12`): `0.0000 → 0.9565` (`P=1.0000`, `R=0.9167`)
  - `virtual_card_not_working` (`tr=33`, `val=8`): `0.0000 → 0.8750` (`P=0.8750`, `R=0.8750`)
- **Weakest 5 intents remaining in `EXP-005`** (none are zero-F1; weakest is now a high-support intent):
  1. `pending_transfer` (`0.7407`, `n=30`)
  2. `pending_top_up` (`0.8070`, `n=30`)
  3. `transfer_not_received_by_recipient` (`0.8116`, `n=34`)
  4. `balance_not_updated_after_bank_transfer` (`0.8197`, `n=34`)
  5. `top_up_failed` (`0.8197`, `n=29`)
- **Offline checkpoint reload verification (`selected_model_verification.json`):** **PASSED** — reloaded `checkpoints/exp005_e8_lr5e5/best/` offline and reproduced exact validation metrics (`val_loss = 0.376702`, `accuracy = 0.9155`, `macro_f1 = 0.9154`, `weighted_f1 = 0.9152`, `num_errors = 169`).

## 5. Calibration Trade-Off & Next Step (Phase 5)

While `EXP-005` reduced ECE by **`9.2x`** (`0.3798 → 0.0415`) and cut AURC by **`3.5x`** (`0.0434 → 0.0124`), convergence flipped calibration from severe **under-confidence** (`mean_signed_gap = -0.3798`, `0` errors `≥ 0.80`) to mild **over-confidence** (`mean_signed_gap = +0.0406`, `mean_conf = 0.9562`, `89` errors `≥ 0.80`, `104` errors `≥ 0.70`). Because `EXP-005` has the strongest ranking/Macro-F1/Brier/Top-3 accuracy, **Phase 5 should apply post-hoc temperature scaling to `EXP-005`** before choosing final human-in-the-loop routing thresholds — **still without touching `test.jsonl`**.

## 6. Generated Artifacts (Gitignored, on `E:`)

- `outputs/phase4/experiment_history.json`, `leaderboard.json`, `leaderboard.csv`, `exp006_decision.json`, `selected_model_verification.json`
- Per-experiment folders under `outputs/phase4/<experiment_name>/` (`val_probs.npy`, `confusion_matrix.npy`, `val_predictions.jsonl`, `metrics_summary.json`)
- Single-best checkpoints under `checkpoints/<experiment_name>/best/` (`save_total_limit = 1` per experiment)
- Plots under `outputs/phase4/plots/` (compressed copies in `docs/assets/phase4_*.png`)
