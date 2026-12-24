# Phase 3 — Baseline Error, Calibration & Routing Analysis

Date: 2026-12-24  
Evaluated checkpoint: `checkpoints/baseline_distilbert/best/` (read-only, weights unchanged, Epoch 3).  
Data isolation: Metrics and predictions evaluated strictly on `data/splits/val.jsonl` (`2,001` rows). All reference statistics (class support, tail threshold, TF-IDF centroids, vocabulary, near-duplicate set) were fit **exclusively** on `data/splits/train.jsonl` (`8,002` rows). **The official `test.jsonl` split was never accessed.**

Exact 77-class probabilities (`outputs/phase3/error_analysis/val_probs.npy`) were extracted in a single read-only offline forward pass and verified to reproduce Phase 2 metrics (`353` errors / `2,001`, `accuracy = 0.8236`, `macro_f1 = 0.7932`, `NLL = 1.098727` vs Phase 2 `val_loss = 1.098721`).

## 1. Error Overview & True-Label Ranking (`n = 353` Errors)

- **Total validation errors:** `353 / 2,001` (`17.64%` error rate).
- **True label inside Top-3:** **`251 / 353` (`71.10%`)** — strong evidence that the encoder ranks the right intent near the top despite failing Top-1 argmax.
- **Most frequent confusion pairs** (confirmed from Phase 2 matrix): `card_delivery_estimate → card_arrival` (`16`), `card_swallowed → declined_cash_withdrawal` (`10`), `topping_up_by_card → top_up_failed` (`10`), `pin_blocked → get_physical_card` (`9`), `beneficiary_not_allowed → failed_transfer` (`8`), `transfer_not_received_by_recipient → balance_not_updated_after_bank_transfer` (`8`), `top_up_by_bank_transfer_charge → transfer_fee_charged` (`6`), `virtual_card_not_working → getting_virtual_card` (`6`).

## 2. Error Categorization: Confirmed Observations vs Suspected Causes

Using train-only reference stats (`tail_threshold_p20 = 85` training examples, TF-IDF `(1, 2)`-gram centroid cosine similarity):

### Primary Category Breakdown (Mutually Exclusive, `sum = 353`)

| Primary Category | Errors | Share |
| --- | ---: | ---: |
| `low_margin_ambiguity` (`margin < 0.15` or `conf < 0.45`) | 139 | 39.4% |
| `semantic_similarity_overlap` (`train cosine sim >= 0.40`) | 125 | 35.4% |
| `class_imbalance_tail_collapse` (`true_tr <= 85` & `pred_tr > true_tr`) | 81 | 22.9% |
| `underfitting_or_other` | 5 | 1.4% |
| `linguistic_variation_or_short` | 3 | 0.8% |

### Overlapping Evidence Tags (Confirmed Observations, Non-Exclusive)

| Confirmed Tag | Errors | % of 353 |
| --- | ---: | ---: |
| `low_margin_or_ambiguous` | 338 | 95.8% |
| `high_semantic_similarity` (`train sim >= 0.40`) | 158 | 44.8% |
| `predicted_class_larger_support` (`pred_tr > 1.3x true_tr`) | 100 | 28.3% |
| `true_class_low_support_tail` (`true_tr <= 85`) | 86 | 24.4% |
| `moderate_semantic_similarity` (`0.25–0.40`) | 81 | 22.9% |
| `oov_or_possible_typo` | 51 | 14.4% |
| `informal_or_short_phrasing` | 42 | 11.9% |

**Suspected causes (hypotheses for Phase 4 — not yet proven causally):**
1. *Under-training / premature LR decay:* Stopping at 3 epochs (`lr=2e-5`) leaves 77-way logits unsharpened and tail boundaries under-separated.
2. *Majority-neighbor logit bias:* Larger semantically adjacent intents dominate cross-entropy gradients early in training, suppressing rare classes (`card_swallowed`, `virtual_card_not_working`).
3. *Surface-keyword shortcuts:* Long multi-clause or ambiguous queries trigger dominant lexical cues (e.g., `"cancelled my direct debit... transfer... not reached her yet"` → `direct_debit_payment_not_recognised`).
4. *Intrinsic annotation ambiguity:* A small subset of very short/generic queries lacks enough context to separate sibling intents (`"Explain pending transactions."`, `"Which currencies do you handle?"`).

## 3. Deep Dive: Zero-F1 Classes

### `card_swallowed` (`ID 18`, `train = 49`, `val = 12`, F1 = `0.0000`)
- **Predicted as:** `declined_cash_withdrawal` (`10/12`, `train = 138` = `2.82x` larger, train cosine sim `0.4678`), `card_not_working` (`1/12`), `card_arrival` (`1/12`).
- **True-class probability:** mean **`0.0705`**, max **`0.0979`** | **In Top-3:** **`10 / 12` (`83.3%`)** | **Median rank:** **`3.0`**.
- **Representative failures:**
  - `"How can I get my card out of the stupid ATM that ate it?"` → `declined_cash_withdrawal` (`0.2352`), true rank `2` (`0.0979`).
  - `"Why did the ATM eat my card?"` → `declined_cash_withdrawal` (`0.3058`), true rank `2` (`0.0811`).
  - `"My card is stuck inside the ATM."` → `declined_cash_withdrawal` (`0.2902`), true rank `2` (`0.0878`).
  - `"Will you please help me get my card back?"` (no "ATM" cue) → `card_arrival` (`0.1513`), true rank `27` (`0.0051`).

### `virtual_card_not_working` (`ID 72`, `train = 33`, `val = 8`, F1 = `0.0000`)
- **Predicted as:** `getting_virtual_card` (`6/8`, `train = 78` = `2.36x` larger, train cosine sim **`0.7815`**), `get_disposable_virtual_card` (`2/8`, `train = 78`, sim `0.6892`).
- **True-class probability:** mean **`0.0247`**, max **`0.0310`** | **In Top-3:** **`5 / 8` (`62.5%`)** | **Median rank:** **`3.0`**.
- **Representative failures:**
  - `"I can't get the virtual card to work"` → `getting_virtual_card` (`0.4214`), true rank `3` (`0.0310`).
  - `"Help me get the virtual card working."` → `getting_virtual_card` (`0.4408`), true rank `3` (`0.0277`).
  - `"I can't use my virtual disposable card"` → `get_disposable_virtual_card` (`0.3431`), true rank `4` (`0.0140`).
  - `"Can I use my virtual card to complete transactions for memberships?"` → `getting_virtual_card` (`0.4666`), true rank `4` (`0.0218`).

**Confirmed conclusion:** Neither zero-F1 class is unrepresented internally — both sit at median rank `3` behind larger, lexically overlapping neighbors and are starved of probability mass after only 3 epochs.

## 4. Confidence, Margins & Calibration Analysis

| Metric | Value |
| --- | ---: |
| Negative Log-Likelihood (NLL, exact) | **`1.098727`** |
| Multi-class Brier score (exact) | **`0.417715`** |
| ECE (`15` equal-width bins) | **`0.379836`** |
| MCE (`15` equal-width bins) | **`0.486938`** |
| Mean signed gap (`mean_conf - accuracy`) | **`-0.379836`** (**severely under-confident**) |
| Mean Top-1 confidence vs accuracy | `0.4438` vs `0.8236` |
| AURC (Risk-Coverage area) | **`0.043396`** (vs `0.1764` full-coverage error rate) |

Every single non-empty calibration bin sits **far above** the diagonal (`17–49` percentage points under-confident). For example: bin `[0.40, 0.47)` has `90.7%` actual accuracy (`n=279`), `[0.47, 0.53)` has `97.7%` (`n=220`), and `[0.60, 0.67)` has `100.0%` (`n=233`). **Zero** validation predictions reach confidence `>= 0.87` (`max = 0.8052`).

### Confidence & Top-1 vs Top-2 Margin Separation

| Group | Count | Mean Conf | Median Conf | p90 Conf | Mean Margin | Median Margin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Correct | 1,648 | 0.4846 | 0.4801 | 0.7019 | 0.3916 | **0.3961** |
| Incorrect | 353 | 0.2530 | 0.2469 | 0.4006 | 0.1082 | **0.0676** |

Correct predictions exhibit a **`5.9x` larger median Top-1−Top-2 margin** than errors (`0.3961` vs `0.0676`).

### High-Confidence Errors

- `conf >= 0.90`: `0` | `conf >= 0.80`: `0` | `conf >= 0.70`: `2` | `conf >= 0.60`: `2` | `conf >= 0.50`: `7`.
- Highest-confidence errors:
  1. `"You can use it anywhere that accepts Mastercard."` — true `card_acceptance` (`0.0175`, rank 2) vs predicted `visa_or_mastercard` (`0.7386`).
  2. `"I would like to re-activate my card, it was previously reported lost but I found it this morning."` — true `card_linking` (`0.0293`, rank 2) vs predicted `activate_my_card` (`0.7026`).
  3. `"When I was in a restaurant today my card was declined and payment wouldn't go through..."` — true `card_not_working` (`0.0210`, rank 3) vs predicted `declined_card_payment` (`0.5615`).
  4. `"i need to trace a deposit"` — true `verify_source_of_funds` (`0.0141`, rank 10) vs predicted `balance_not_updated_after_cheque_or_cash_deposit` (`0.5452`).
  5. `"|I moved out of my old house... cancelled my direct debit... transfer... not reached her yet..."` — true `transfer_not_received_by_recipient` (`0.0259`, rank 2) vs predicted `direct_debit_payment_not_recognised` (`0.5448`).

## 5. Confidence Thresholds & Human-in-the-Loop Routing

| Threshold | Auto-Routed (%) | Auto Accuracy (%) | Auto Errors | Human Review (%) | Errors Caught (%) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `0.00` | 100.00% (`2,001`) | 82.36% | 353 | 0.00% (`0`) | 0.00% |
| `0.25` | 83.21% (`1,665`) | 89.79% | 170 | 16.79% (`336`) | 51.84% |
| **`0.35`** | **65.67% (`1,314`)** | **95.28%** | **62** | **34.33% (`687`)** | **82.44%** |
| **`0.45`** | **48.28% (`966`)** | **98.45%** | **15** | **51.72% (`1,035`)** | **95.75%** |
| `0.50` | 37.98% (`760`) | 99.08% | 7 | 62.02% (`1,241`) | 98.02% |
| `0.60` | 24.84% (`497`) | 99.60% | 2 | 75.16% (`1,504`) | 99.43% |
| `0.75` | 4.25% (`85`) | 100.00% | 0 | 95.75% (`1,916`) | 100.00% |
| `0.85+` | 0.00% (`0`) | N/A | 0 | 100.00% (`2,001`) | 100.00% |

*Because the baseline is severely under-confident, raw thresholds like `0.80` reject nearly all valid traffic; **re-evaluate thresholds only after full convergence and post-hoc temperature scaling.***

## 6. Generated Artifacts (Gitignored, on `E:`)

- `outputs/phase3/error_analysis/val_probs.npy` — exact `(2001, 77)` float32 probability matrix
- `outputs/phase3/error_analysis/error_records.jsonl` — all 353 annotated errors
- `outputs/phase3/error_analysis/zero_f1_deep_dive.json` — all 20 rows across both zero-F1 classes
- `outputs/phase3/error_analysis/error_analysis_summary.json` — full metrics, bins, thresholds, top errors
- Plots (compressed copies in `docs/assets/phase3_*.png`): `confidence_and_margin_distributions.png`, `reliability_diagram.png`, `risk_coverage_and_thresholds.png`, `error_categories_and_weakest_intents.png`

## 7. Prioritized, Evidence-Based Improvement Plan (Phase 4+)

1. **Priority 1 — Converge the model cleanly (controlled hyperparameter run):** Test longer training (`6`–`8` epochs) and slightly higher LR (`3e-5`–`5e-5`) with standard CE loss first. *Expected impact:* directly attacks the `338/353` low-margin errors, both zero-F1 classes (already at median rank `3`), and the `-0.38` under-confidence gap with minimal complexity.
2. **Priority 2 — Post-hoc temperature scaling (on `val.jsonl` after convergence):** Optimize a single scalar temperature `T` to minimize NLL before setting any routing threshold. *Expected impact:* dramatically lowers ECE/NLL and makes confidence thresholds interpretable for human-in-the-loop routing without altering Top-1 accuracy.
3. **Priority 3 — Class-imbalance ablation (only if tail F1 lags after convergence):** Test mild dampened class weighting (e.g., inverse sqrt frequency) or focal loss strictly against the converged CE run, monitoring `virtual_card_not_working`, `card_swallowed`, `contactless_not_working`, and Macro-F1.
4. **Priority 4 — Regularization / label-smoothing & fine-grained confusion checks:** If the converged model becomes over-confident on sibling pairs (`card_delivery_estimate ↔ card_arrival`, `pin_blocked ↔ get_physical_card`, `why_verify_identity ↔ verify_my_identity`), test mild label smoothing (`0.05`) or margin/cosine ablations.
5. **Priority 5 — Targeted error audit of remaining linguistic/long-query cases:** Only consider light typo-robust augmentation or preprocessing ablations if OOV/typo errors remain significant after convergence (`51/353` currently carry the `oov_or_possible_typo` tag, mostly confounded with ambiguity).
