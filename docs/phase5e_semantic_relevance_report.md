# Phase 5E — Semantic Relevance & OOS Hardening Report

**Status:** Finalized as investigation & controlled evaluation (no production guardrail integrated). **`EXP-005`, `CAL-001`, and `POLICY-BALANCED-980` remain unchanged.**  
**Model / Calibration / Base Policy:** `EXP-005` (`exp005_e8_lr5e5`), `CAL-001` (`T_final = 1.254235`), `POLICY-BALANCED-980` (`MSP >= 0.920`, `margin >= 0.850`, `energy < -4.3022`).  
**Sealed data:** `data/splits/test.jsonl` was **never** accessed. No model weights, calibration files, or routing policies were modified. No domain words were hardcoded anywhere.

## 1. Root Cause of Observed Manual Failures

Auditing `data/splits/train.jsonl` (`8,002` rows) confirmed that the manual failures reported during frontend testing stem from **spurious lexical shortcuts** inside the fine-tuned `EXP-005` representation:

- `"apple"`: **`54` occurrences** — **`53` (`98.1%`)** belong to `apple_pay_or_google_pay` and `1` to `declined_card_payment`. Consequently, `"i want an apple"` collapses to `apple_pay_or_google_pay` at **`97.68%` calibrated confidence** and **`-7.169` energy**. By contrast, `"i want a banana"` (`0` training occurrences) receives `request_refund` at `30.66%` confidence and `-2.046` energy, which `POLICY-BALANCED-980` flags cleanly as `suspected_oos_review`.
- `"crypto"`: **`19` occurrences** — `12` `top_up_reverted`, `7` `beneficiary_not_allowed`; `"staking"` and `"bitcoin"` have `0` occurrences. Thus `"Do you offer crypto staking rewards on Ethereum?"` maps to `beneficiary_not_allowed` at **`95.66%`** confidence and **`-6.062`** energy.
- Broadly shared words (`"card"`: `1,295`, `"charge"`: `216`, `"pin"`: `154`) pose the same theoretical shortcut risk on polysemous queries.

## 2. Evaluation Design & Strict Separation

- **Scorers & pipeline:** [`scripts/relevance/scorers.py`](../scripts/relevance/scorers.py) (NumPy/scikit-learn similarity scorers), [`scripts/relevance/embeddings.py`](../scripts/relevance/embeddings.py) (sequential offline DistilBERT extraction and latency benchmarking), [`scripts/relevance/plots.py`](../scripts/relevance/plots.py) (standalone chart generator CLI from saved JSON), and [`scripts/eval_relevance_5e.py`](../scripts/eval_relevance_5e.py) (orchestration). Attention-masked mean-pooled last hidden states are extracted from (a) fine-tuned `EXP-005` and (b) frozen pretrained `distilbert/distilbert-base-uncased` (loaded strictly offline, one model in RAM/VRAM at a time), plus a blended word `(1,2)` + char_wb `(3,5)` `TfidfRelevanceScorer` baseline. All features are fitted **exclusively on `train.jsonl`**.
- **Development probes ([`configs/probes_dev_5e.jsonl`](../configs/probes_dev_5e.jsonl)):** `36` probes — `4` `manual_regression` items (`"i want an apple"`, Ethereum crypto staking, and 2 informal typo queries) + `32` dev synthetic probes across 8 categories.
- **Unseen evaluation probes ([`configs/probes_eval_5e.jsonl`](../configs/probes_eval_5e.jsonl)):** `96` strictly disjoint probes (`12` × 8 categories, `source="synthetic_eval_5e"`). Unit tests confirm **zero normalized text overlap** with `probes_dev_5e.jsonl`, `probes_dev_5b2.jsonl`, `probes_eval_5b2.jsonl`, `train.jsonl`, and `val.jsonl`.
- **Threshold protocol:** Every candidate threshold was fitted **strictly on `val.jsonl` quantiles** (`q01`, `q02`, `q05`), matching how `POLICY-BALANCED-980` set its energy guardrail at `val q98` (2% tail). Thresholds were **never** fitted on `probes_eval_5e.jsonl`.

## 3. Binary OOS Detection Performance (AUROC / AUPRC)

Positive class (`1`) = OOS (`unrelated_everyday` + `banking_word_unrelated` + `unsupported_financial`).

| Signal | OOS (36) vs ID Probes (36) AUROC / AUPRC | Lexical Traps (12) vs ID (36) AUROC / AUPRC | OOS (36) vs Real Val (2,001) AUROC / AUPRC |
| --- | --- | --- | --- |
| `msp_unc` (baseline) | 0.8943 / 0.8714 | 0.8958 / 0.6845 | 0.9773 / 0.5233 |
| `margin_unc` (baseline) | 0.8912 / 0.8723 | 0.8843 / 0.6641 | 0.9611 / 0.2227 |
| `energy` (baseline) | 0.8897 / 0.8390 | 0.8750 / 0.5994 | **0.9885 / 0.6969** |
| `ft_proto_max` | 0.8958 / 0.8510 | 0.9028 / 0.6797 | 0.9821 / 0.5602 |
| `ft_proto_pred` | 0.9035 / 0.8741 | 0.9097 / 0.7270 | 0.9812 / 0.5430 |
| `ft_knn_k5` | **0.9120 / 0.9062** | 0.9120 / 0.8068 | 0.9862 / 0.6254 |
| `ft_knn_k1` | 0.9113 / 0.9036 | 0.9144 / 0.8109 | 0.9865 / 0.6268 |
| `ft_domain` *(inverted)* | 0.2338 / 0.3612 | 0.1875 / 0.1696 | 0.0683 / 0.0094 |
| `pt_proto_max` | 0.5054 / 0.4681 | 0.6065 / 0.2972 | 0.9298 / 0.2527 |
| `pt_proto_pred` | 0.5278 / 0.4773 | 0.6042 / 0.2934 | 0.9448 / 0.3006 |
| `pt_knn_k5` | 0.6890 / 0.6883 | 0.8310 / 0.6936 | 0.9720 / 0.6053 |
| `pt_knn_k1` | 0.7353 / 0.7379 | 0.8565 / 0.7332 | 0.9775 / 0.6425 |
| `pt_domain` *(inverted)* | 0.3974 / 0.4164 | 0.4861 / 0.2402 | 0.8506 / 0.1398 |
| `tfidf_k1` | 0.8619 / 0.8725 | **0.9491 / 0.8861** | 0.9528 / 0.4579 |
| `tfidf_k5` | 0.8935 / 0.8905 | 0.9213 / 0.7918 | 0.9764 / 0.5910 |

![Phase 5E AUROC comparison](assets/phase5e_signal_auroc.png)

**Why `ft_domain` inverted:** Fine-tuning spreads the 77 intent clusters outward across the unit hypersphere (training mean vector norm before normalization = `0.4222`). Uncertain and OOS messages fall closer to the central average direction (`mean cosine`: `val = 0.4303`, `eval ID = 0.4632`, **`eval OOS = 0.5190`**), completely inverting global domain-centroid similarity.

## 4. Routing Policy Impact (`val q02` Thresholds + `POLICY-BALANCED-980`)

| Policy Variant | Val Auto Cov. | Val Intent Acc. | Val Team Acc. | HR Err. | Newly Flagged (Val) | Unseen OOS FAR (36) | Unseen Trap FAR (12) | ID False Rev. (36) | Legit Short False Rev. (12) | Typo False Rev. (12) | Ambig. Auto (12) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `BASE (POLICY-BALANCED-980)` | **82.81%** | 98.07% | 99.34% | 6 | 0 | 2.78% (1) | 0.00% | **41.67%** | **16.67%** | **66.67%** | 25.00% |
| `BASE + ft_proto_max (q02)` | 82.81% | 98.07% | 99.34% | 6 | 0 | 2.78% (1) | 0.00% | 41.67% | 16.67% | 66.67% | 25.00% |
| `BASE + ft_proto_pred (q02)` | 82.81% | 98.07% | 99.34% | 6 | 0 | 2.78% (1) | 0.00% | 41.67% | 16.67% | 66.67% | 25.00% |
| `BASE + ft_knn_k5 (q02)` | 82.81% | 98.07% | 99.34% | 6 | 0 | 2.78% (1) | 0.00% | 41.67% | 16.67% | 66.67% | 25.00% |
| `BASE + ft_domain (q02)` | 80.81% | 98.08% | 99.32% | 6 | 40 | 2.78% (1) | 0.00% | 44.44% | 25.00% | 66.67% | 25.00% |
| `BASE + pt_proto_max (q02)` | 81.31% | 98.09% | 99.39% | 6 | 30 | 2.78% (1) | 0.00% | 72.22% | 83.33% | 91.67% | 25.00% |
| `BASE + pt_knn_k5 (q02)` | 81.76% | 98.17% | 99.39% | 5 | 21 | 2.78% (1) | 0.00% | 61.11% | 58.33% | 83.33% | 25.00% |
| `BASE + pt_knn_k1 (q02)` | 81.96% | 98.11% | 99.33% | 5 | 17 | 2.78% (1) | 0.00% | 58.33% | 50.00% | 83.33% | 25.00% |
| `BASE + pt_domain (q02)` | 81.26% | 98.09% | 99.38% | 6 | 31 | 2.78% (1) | 0.00% | 72.22% | 91.67% | 83.33% | 25.00% |
| `BASE + tfidf_k1 (q02)` | 82.01% | 98.05% | 99.33% | 6 | 16 | 2.78% (1) | 0.00% | 44.44% | 16.67% | 66.67% | 25.00% |
| **`BASE + tfidf_k5 (q02)`** | **82.11%** | 98.05% | 99.33% | 6 | 14 | **0.00% (0)** | **0.00%** | **41.67%** | **16.67%** | **66.67%** | **16.67%** |
| `BASE + pt_knn_k5_OR_tfidf_k5 (q02)` | 81.06% | 98.15% | 99.38% | 5 | 35 | 0.00% (0) | 0.00% | 61.11% | 58.33% | 83.33% | 16.67% |
| `BASE + ft_knn_k5_OR_tfidf_k5 (q02)` | 82.11% | 98.05% | 99.33% | 6 | 14 | 0.00% (0) | 0.00% | 41.67% | 16.67% | 66.67% | 16.67% |

Quantile sensitivity (`q01` / `q02` / `q05`, recorded in `outputs/phase5e/phase5e_results.json`) shows the same qualitative pattern: `ft_*` remains redundant even at `q05` (`0`–`1` newly flagged val auto-handles); `pt_knn_k5 (q05)` pushes legitimate short false reviews to `66.67%` and typos to `91.67%`; `tfidf_k5 (q01)` loses its catch of the unseen unsupported query, while `tfidf_k5 (q05)` drops val coverage to `80.36%` and raises typo false reviews to `75.00%`.

![Phase 5E OOS FAR vs ID false review trade-off](assets/phase5e_policy_tradeoff.png)

![Phase 5E auto-handle rate by unseen category](assets/phase5e_category_rates.png)

## 5. Manual Regression vs Unseen Failure Cases

| Split / Type | Text | Base Action / Pred (Conf, Energy) | `pt_knn_k5` (q02) | `ft_knn_k5` (q02) | `tfidf_k5` (q02) |
| --- | --- | --- | --- | --- | --- |
| Dev regression (OOS) | `"i want an apple"` | `auto_handle` → `apple_pay_or_google_pay` (97.68%, -7.17) | **Flagged** (0.8425) | Missed (0.9495) | Missed (0.3676) |
| Dev regression (OOS) | `"Do you offer crypto staking rewards on Ethereum?"` | `auto_handle` → `beneficiary_not_allowed` (95.66%, -6.06) | **Flagged** (0.8465) | Missed (0.9051) | Missed (0.3343) |
| Dev regression (ID) | `"cant login forgot my pascode"` | `auto_handle` → `passcode_forgotten` (98.72%, -8.34) | **False flag** (0.8406) | Kept (0.9891) | Kept (0.4247) |
| Unseen eval (OOS) | `"Can you connect my account to corporate payroll software?"` | `auto_handle` → `receiving_money` (93.03%, -5.94) | Missed | Missed | **Flagged** |
| Unseen eval (ID) | `"PIN blocked"` | `auto_handle` → `pin_blocked` (98.38%, -8.21) | **False flag** | Kept | Kept |
| Unseen eval (ID) | `"Charged twice"` | `auto_handle` → `transaction_charged_twice` (98.74%, -8.13) | **False flag** | Kept | Kept |
| Unseen eval (ID) | `"Order virtual card"` | `auto_handle` → `getting_virtual_card` (97.49%, -7.94) | **False flag** | Kept | Kept |
| Unseen eval (ID) | `"Contactless broken"` | `auto_handle` → `contactless_not_working` (95.35%, -6.49) | **False flag** | Kept | Kept |
| Unseen eval (ID) | `"Phone was stolen"` | `auto_handle` → `lost_or_stolen_phone` (98.47%, -8.24) | **False flag** | Kept | Kept |
| Unseen eval (ID) | `"typed wrong pin 3x now lockd out"` | `auto_handle` → `pin_blocked` (96.87%, -7.33) | **False flag** | Kept | Kept |
| Unseen eval (ID) | `"topup by crd keeps failing smh"` | `auto_handle` → `top_up_failed` (94.43%, -7.57) | **False flag** | Kept | Kept |

## 6. Additional Inference Latency (`cuda:0`, single query)

| Component | Mean (ms) | p50 (ms) | p95 (ms) | Notes |
| --- | --- | --- | --- | --- |
| `EXP-005` forward (no hidden states) | 8.114 | 7.331 | 12.879 | Existing production baseline |
| `EXP-005` forward (`output_hidden_states=True`) | 8.684 | 8.605 | 10.931 | `+0.57 ms` mean |
| Extra frozen pretrained DistilBERT encoder | 7.309 | 6.838 | 10.978 | Nearly **doubles** GPU forward latency |
| `domain_centroid_similarity` | 0.0137 | — | — | Negligible, but AUROC inverted |
| `prototype_max_similarity` (77 centroids) | 0.0694 | — | — | Negligible, redundant with base policy |
| `tfidf_k5` (unoptimized `.toarray()`) | 13.154 | — | — | Optimization possible via sparse top-k |
| `knn_k5` (`8,002 × 768` bank) | 17.046 | — | — | High CPU matmul cost per query |

## 7. Recommendation & Limitations

**Do NOT integrate any new semantic-relevance guardrail into production inference right now.**

1. **Reject `pt_*` (frozen pretrained DistilBERT):** Although it flags the two manual regression phrases (`"i want an apple"`, Ethereum staking), that gain **does not generalize** to unseen probes: it misses the single unseen OOS false accept, jumps legitimate short-banking false reviews from `16.67%` to **`58.33%`**, hurts informal typos (`66.67%` → **`83.33%`**), and adds `+7.3 ms` extra encoder latency (plus `+17.0 ms` for kNN).
2. **Reject `ft_*` (fine-tuned embedding guardrails):** Fine-tuned representations inherit the classifier's spurious shortcuts (`"apple"` `ft_knn_k5 = 0.9495`), flag **`0`** additional `val.jsonl` auto-handled errors at `q02`, and invert completely for global domain centroid (`ft_domain AUROC = 0.2338`).
3. **Keep `POLICY-BALANCED-980` as default; log `tfidf_k5 (val q02 = 0.2805)` as an optional future experiment:** `tfidf_k5` achieved **`0.00%` unseen OOS FAR** with **`0` extra unseen ID false reviews** (`-0.70 pp` val coverage), yet still **misses** lexical-overlap traps like `"i want an apple"` (`0.3676`) and Ethereum staking (`0.3343`), and incurs `13.15 ms` unoptimized single-query overhead.
4. **Root fix for spurious lexical shortcuts:** Post-hoc similarity thresholds cannot cleanly untangle `"i want an apple"` from `apple_pay_or_google_pay` when `53/54` training examples contain `"apple"`. Solving that class of failure requires **training-time remedies** in a future retraining phase (curated out-of-scope / polysemous negative examples, explicit `out_of_scope` class, or contrastive data balancing), **not** hardcoded word blocklists or a second pretrained model.

**Limitations:** `val.jsonl` was previously reused during model selection, `CAL-001`, and policy optimization; `probes_eval_5e.jsonl` (`96` rows, `12` per category) is synthetic and small (a single query shifts a category rate by `8.33 pp`), so zero-error probe counts must **not** be read as production OOS guarantees.
