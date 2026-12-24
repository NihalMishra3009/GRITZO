# Phase 5A — Post-Hoc Confidence Calibration (`EXP-005`)

Date: 2026-12-24  
Model: `checkpoints/exp005_e8_lr5e5/best/` (read-only, weights untouched, no retraining).  
Saved parameter (separate from weights): [`configs/calibration_exp005.json`](../configs/calibration_exp005.json) (`T_final = 1.254235`).  
Data isolation: Evaluated strictly on `data/splits/val.jsonl` (`2,001` rows). **The official `test.jsonl` split was never accessed.**

## 1. Protocol

- Extracted exact raw FP32 logits (`outputs/phase5a/calibration/val_logits.npy`, shape `(2001, 77)`) in a single read-only offline forward pass.
- Fit scalar temperature `T > 0` by minimizing exact negative log-likelihood (`scipy.optimize.minimize_scalar`, bounded `[0.1, 10.0]`).
- Evaluated honestly via **stratified 5-fold cross-fitting** (`seed = 42`), so every sample's calibrated probability uses a temperature fit strictly on the other 4 folds.
- Fit final deployment temperature `T_final` across all `2,001` validation logits and verified exact ranking invariance.

### 5-Fold Cross-Fitting Stability

| Fold | Fit Rows | Eval Rows | Temperature `T` | Raw NLL | Calibrated NLL |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,600 | 401 | `1.261201` | 0.349704 | **0.330164** |
| 2 | 1,601 | 400 | `1.249721` | 0.386375 | **0.354753** |
| 3 | 1,601 | 400 | `1.260637` | 0.339274 | **0.319220** |
| 4 | 1,601 | 400 | `1.253534` | 0.401738 | **0.373451** |
| 5 | 1,601 | 400 | `1.245820` | 0.406473 | **0.371360** |

Mean `T_cv = 1.254183 ± 0.006019` (`±0.48%` CV std); `T_final = 1.254235`. Every single fold improved out-of-fold NLL.

## 2. Raw vs Calibrated Comparison (`val.jsonl`, `n = 2,001`)

| Metric | Raw `EXP-005` (`T = 1.00`) | **Calibrated OOF (5-Fold)** | Calibrated Full-Fit (`T = 1.2542`) | Delta (OOF vs Raw) |
| --- | ---: | ---: | ---: | ---: |
| Accuracy | 0.9155 | **0.9155** | 0.9155 | `0.0000` (preserved) |
| Macro-F1 | 0.9154 | **0.9154** | 0.9154 | `0.0000` (preserved) |
| Weighted-F1 | 0.9152 | **0.9152** | 0.9152 | `0.0000` (preserved) |
| Errors | 169 | **169** | 169 | `0` (preserved) |
| **ECE (15 bins)** | 0.0415 | **0.0287** | 0.0283 | **`-0.0128` (`-30.8%`)** |
| **MCE (15 bins)** | 0.8012 | **0.2394** | 0.2398 | **`-0.5619` (`-70.1%`)** |
| **NLL** | 0.3767 | **0.3498** | 0.3496 | **`-0.0269` (`-7.1%`)** |
| **Brier score** | 0.1367 | **0.1321** | 0.1321 | **`-0.0047` (`-3.4%`)** |
| Mean confidence | 0.9562 | **0.9266** | 0.9266 | `-0.0295` |
| Mean signed gap | +0.0406 | **+0.0111** | +0.0111 | **`-0.0295` (`-72.7%`)** |
| Errors with `conf ≥ 0.70` | 104 | **88** | 88 | `-16` (`-15.4%`) |
| Errors with `conf ≥ 0.80` | 89 | **76** | 76 | `-13` (`-14.6%`) |
| Errors with `conf ≥ 0.90` | 72 | **46** | 46 | `-26` (`-36.1%`) |

## 3. Ranking & Accuracy Invariance Check

- **Top-1 predictions identical:** **`2,001 / 2,001`** (both OOF and full fit).
- **Full 77-class ranking identical:** **`2,001 / 2,001`** (both OOF and full fit).

## 4. Visual Evidence & Saved Artifacts

Compressed charts committed under `docs/assets/`:
- `phase5a_reliability_raw_vs_calibrated.png`
- `phase5a_confidence_raw_vs_calibrated.png`

Gitignored outputs on `E:` under `outputs/phase5a/calibration/`:
- `val_logits.npy`, `val_probs_calibrated_oof.npy`, `calibration_summary.json`, and raw PNG charts.

## 5. Limitation Noted

Temperature scaling corrects global over-confidence cleanly without altering accuracy or rankings, but it cannot change which samples are misclassified or separate genuinely ambiguous sibling pairs. Uncertainty-based rejection/routing (Phase 5B) should now build on these calibrated probabilities (`T_final = 1.254235`).
