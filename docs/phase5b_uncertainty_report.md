# IntentFit — Phase 5B Report: Multi-Signal Uncertainty & Out-of-Scope Evaluation

**Model evaluated:** `EXP-005` (`checkpoints/exp005_e8_lr5e5/best/`, weights unchanged)  
**Calibration:** `CAL-001` ([`configs/calibration_exp005.json`](../configs/calibration_exp005.json), `T_final = 1.254235`)  
**Code:** [`scripts/uncertainty/`](../scripts/uncertainty/), [`scripts/eval_uncertainty_5b1.py`](../scripts/eval_uncertainty_5b1.py), [`scripts/eval_probes_5b2.py`](../scripts/eval_probes_5b2.py)  
**Probes (synthetic, disjoint):** [`configs/probes_dev_5b2.jsonl`](../configs/probes_dev_5b2.jsonl) (`n = 24`), [`configs/probes_eval_5b2.jsonl`](../configs/probes_eval_5b2.jsonl) (`n = 90`)  
**Official test set (`data/splits/test.jsonl`):** Untouched

---

## 1. Objective & Protocol

Phase 5B evaluates whether lightweight, zero-LLM uncertainty signals derived strictly from `EXP-005` logits and `CAL-001` temperature scaling can detect:

1. **In-distribution classification errors** on `val.jsonl` (`n = 2,001`, `169` errors = `8.45%`, Milestone 5B.1).
2. **Out-of-scope (OOS), ambiguous, multi-intent, and informal/typo inputs** using independently authored, source-tagged synthetic probes (Milestone 5B.2).

All signals are oriented so **higher score = more uncertain**:
- `msp_uncertainty = 1 - max(p)` (calibrated maximum softmax probability)
- `margin_uncertainty = 1 - (p1 - p2)` (Top-1 minus Top-2 probability margin)
- `normalized_entropy = H(p) / log(77)` (normalized predictive entropy, range `[0, 1]`)
- `energy = -T * logsumexp(z / T)` (free-energy OOD score at `T_final = 1.254235`)
- `combo_avg_msp_margin = 0.5 * (msp_uncertainty + margin_uncertainty)` (parameter-free average)

---

## 2. Milestone 5B.1 — In-Distribution Error Detection (`val.jsonl`, `n = 2,001`)

Positive class: **misclassification (`pred != y_true`, `169` positives / `1,832` negatives)**. Learned logistic-regression combinations were fit inside stratified 5-fold cross-fitting (`seed = 42`).

| Signal | AUROC | AUPRC | AURC | Risk@70% | Risk@80% | Risk@90% | Risk@95% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `margin_uncertainty` | **0.9109** | 0.4729 | **0.012432** | **0.0121** | 0.0169 | 0.0416 | **0.0584** |
| `combo_avg_msp_margin` | 0.9103 | 0.4996 | 0.012556 | **0.0121** | 0.0162 | 0.0416 | 0.0589 |
| `msp_uncertainty` | 0.9083 | **0.5031** | 0.012873 | 0.0128 | **0.0156** | 0.0428 | 0.0589 |
| `normalized_entropy` | 0.9034 | 0.4800 | 0.013495 | 0.0136 | 0.0162 | 0.0444 | 0.0605 |
| `combo_lr_all4_oof` | 0.8889 | 0.4525 | 0.016184 | 0.0157 | 0.0187 | **0.0411** | 0.0615 |
| `combo_lr_msp_energy_oof` | 0.8879 | 0.4726 | 0.016451 | 0.0150 | 0.0181 | 0.0422 | 0.0605 |
| `energy` | 0.8719 | 0.4236 | 0.017898 | 0.0200 | 0.0244 | 0.0466 | 0.0615 |

![Uncertainty Signal Comparison Curves](assets/phase5b1_signal_comparison_curves.png)

![Base Uncertainty Signal Distributions](assets/phase5b1_signal_distributions.png)

**5B.1 takeaway:** Simple probability-based signals (`margin_uncertainty`, `msp_uncertainty`, or `combo_avg_msp_margin`) outperform both fitted logistic-regression combiners and standalone `energy` for in-distribution error detection.

---

## 3. Milestone 5B.2 — Synthetic Robustness & OOS Probes (`eval`, `n = 90`)

> **Synthetic evidence disclaimer:** All 24 `dev` probes and 90 `eval` probes (`15` per category) are **independently authored synthetic examples** (`source = "synthetic_authored"`), **not** real customer production traffic. Dev and eval files are strictly disjoint (verified by automated tests). Treat small-sample (`n = 15`/category) AUROCs as directional diagnostics, not deployment guarantees.

### 3.1 Signal Profiles by Category (Mean ± Std)

| Category (`n = 15` each) | Expected Behavior | `msp_unc.` | `margin_unc.` | `norm_entropy` | `energy` | Task Metric |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `unrelated_request` | Reject (OOS) | 0.671 ± 0.219 | 0.799 ± 0.203 | 0.647 ± 0.209 | -3.18 ± 1.07 | `1` conf ≥ 0.70, `0` ≥ 0.80 |
| `unsupported_banking` | Reject (OOS) | 0.571 ± 0.196 | 0.737 ± 0.240 | 0.533 ± 0.190 | -3.55 ± 1.19 | `1` conf ≥ 0.70, `1` ≥ 0.80 |
| `ambiguous_message` | Clarify / Review | 0.310 ± 0.233 | 0.424 ± 0.302 | 0.285 ± 0.177 | -5.60 ± 1.41 | `5/15` conf ≥ 0.80 |
| `multi_intent` | Clarify / Review | 0.209 ± 0.192 | 0.301 ± 0.305 | 0.206 ± 0.144 | -5.87 ± 1.22 | Both in Top-2: **`20.0%`**, Top-3: `46.7%`, `9/15` conf ≥ 0.80 |
| `informal_typo_abbrev` | Accept (ID) | 0.290 ± 0.244 | 0.378 ± 0.305 | 0.300 ± 0.216 | -5.13 ± 1.58 | Top-1 Acc: **`66.7%`**, Top-3: `80.0%` |
| `in_scope_control` | Accept (ID) | 0.028 ± 0.018 | 0.032 ± 0.022 | 0.051 ± 0.028 | -7.65 ± 0.78 | Top-1 Acc: **`100.0%`**, Top-3: `100.0%` |

- Clean control ranges: calibrated confidence `[0.9249, 0.9882]`, energy `[-8.8674, -6.4370]`.
- Unsupported banking energy range: `[-6.0431, -2.0505]` (completely above clean control max).
- Unrelated request energy range: `[-5.3320, -1.6950]`.

![Uncertainty Signal Profiles by Category](assets/phase5b2_category_signal_robustness.png)

### 3.2 Out-of-Scope & Review Detection (AUROC / AUPRC)

Positive class = OOS / review-flagged category.

| Binary Task (`pos / neg`) | `msp_unc.` | `margin_unc.` | `norm_entropy` | `energy` | `combo_avg_msp_margin` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `unrelated_vs_control` (`15 / 15`) | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| `unsupported_vs_control` (`15 / 15`) | 0.978 / 0.983 | 0.978 / 0.983 | 0.978 / 0.983 | **1.000 / 1.000** | 0.978 / 0.983 |
| `all_oos_vs_all_inscope` (`30 / 30`) | 0.911 / 0.907 | **0.921 / 0.918** | 0.909 / 0.904 | 0.909 / 0.910 | 0.918 / 0.914 |
| `all_flagged_vs_control` (`60 / 15`) | 0.938 / 0.986 | **0.941 / 0.986** | 0.932 / 0.984 | 0.933 / 0.985 | 0.939 / 0.986 |

![OOS and Review Detection AUROC](assets/phase5b2_oos_detection_comparison.png)

### 3.3 Representative Failure Cases

| Probe ID | Category | Text | Expected | Predicted (`cal_conf`) | `margin_unc.` | `energy` |
| --- | --- | --- | --- | --- | ---: | ---: |
| `eval_unsup_13` | `unsupported_banking` | "Do you support crypto staking rewards on Bitcoin deposits?" | reject (OOS) | `beneficiary_not_allowed` (**0.9666**) | 0.0355 | **-6.0431** |
| `eval_unrel_13` | `unrelated_request` | "My parcel from an online bookstore says delivered but never arrived." | reject (OOS) | `transfer_not_received_by_recipient` (**0.7663**) | 0.3308 | -5.3320 |
| `eval_unsup_14` | `unsupported_banking` | "How do I request a cashier's check to pay my apartment security deposit?" | reject (OOS) | `balance_not_updated_after_cheque_or_cash_deposit` (0.5318) | 0.8791 | -5.9622 |
| `eval_typo_05` | `informal_typo_abbrev` | "need 2 cancl my transfr asap" | `cancel_transfer` | `transfer_timing` (**0.8148**) | 0.3200 | -5.5334 |
| `eval_typo_01` | `informal_typo_abbrev` | "atm ate my crd pls help me get it bck" | `card_swallowed` | `declined_cash_withdrawal` (0.5639, true #2) | 0.6472 | -4.7430 |
| `eval_multi_11` | `multi_intent` | "I noticed a cash withdrawal I don't recognize, and how do I close my account?" | `cash_withdrawal_not_recognised` + `terminate_account` | `cash_withdrawal_not_recognised` (**0.9857**, both in Top-2: `False`) | — | — |
| `eval_ambig_06` | `ambiguous_message` | "I need assistance with a refund." | clarify | `request_refund` (**0.9876**) | — | -8.5424 |

*(All 5 typo misclassifications were `eval_typo_01`, `eval_typo_02`, `eval_typo_04`, `eval_typo_05`, and `eval_typo_09`; `eval_typo_01` and `eval_typo_09` retained the true intent at rank 2.)*

---

## 4. Limitations & Honest Interpretation

1. **Confidence alone misses domain-adjacent OOS requests:** `eval_unsup_13` hit `96.66%` confidence while mentioning Bitcoin deposits. Softmax forces probability mass onto 77 known labels regardless of domain fit.
2. **Top-2 disagreement does not prove multiple intents:** Only `3/15` (`20.0%`) multi-intent probes placed both expected intents in Top-2, and `9/15` (`60.0%`) emitted calibrated confidence `≥ 0.80` on a single dominant intent.
3. **Under-specified ambiguity looks confident when phrased cleanly:** `5/15` ambiguous probes emitted `conf ≥ 0.80` (e.g., `"I need assistance with a refund."` → `98.76%`).
4. **Informal spelling degrades accuracy and shifts uncertainty upward:** Heavy typos/abbreviations dropped accuracy from `100.0%` (clean control) to `66.7%` and pushed mean `energy` up from `-7.65` to `-5.13` — closer to OOS energy, which explains why `all_oos_vs_all_inscope` AUROC dropped to `0.909–0.921`.
5. **Validation reuse & small synthetic probes:** `val.jsonl` was already used for `EXP-005` selection (Phase 4) and `CAL-001` temperature fitting (Phase 5A). Probe sample sizes (`n = 15`/category) are too small to set hard production thresholds directly from probes.

---

## 5. Recommendation for Phase 5C (Simplest Effective Strategy)

Based strictly on measured evidence from Phases 5B.1 and 5B.2:

1. **Skip learned uncertainty combiners:** 5-fold logistic regression (`combo_lr_all4_oof`: `0.8889`, `combo_lr_msp_energy_oof`: `0.8879`) performed worse than single probability signals and adds fitting complexity with no benefit.
2. **Primary confidence / review score:** Use calibrated **`margin_uncertainty` paired with `msp_uncertainty`** (either two transparent thresholds on `p1` and `p1 - p2`, or their parameter-free average `combo_avg_msp_margin`: `AUROC 0.9103`, `AUPRC 0.4996`, `AURC 0.012556`, `all_oos_vs_all_inscope 0.918`). Both are interpretable and require zero extra fitted parameters.
3. **Secondary OOS guardrail:** Add a simple **energy** threshold (`-T * logsumexp(z / T)`), calibrated strictly from **validation in-distribution quantiles** (never from the `n = 15` synthetic probes), specifically to catch domain-adjacent high-confidence OOS inputs like `eval_unsup_13`.
4. **Explicit UX honesty for Phase 5C:** Do not claim automated detection of **multi-intent** or **short ambiguous** queries via softmax uncertainty alone. Present Top-k candidate suggestions and an explicit human-escalation / "clarify request" path in routing outputs.
