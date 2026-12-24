# Phase 2 — DistilBERT Baseline Training Report

Date: 2026-12-24  
Model: `distilbert/distilbert-base-uncased` (new 77-class classification head initialized from verified `data/splits/label_map.json`; no externally fine-tuned checkpoints).  
Splits: `data/splits/train.jsonl` (`8,002` rows) and `data/splits/val.jsonl` (`2,001` rows). **The official `test.jsonl` split was never accessed.**

## 1. Configuration (`configs/baseline_distilbert.json`)

| Parameter | Value |
| --- | --- |
| Epochs | `3` |
| Learning rate | `2e-5` (linear warmup `10%`, linear decay) |
| Weight decay | `0.01` (`0.0` on bias / LayerNorm) |
| Batch size (train / eval) | `16` / `16` |
| Max token length | `128` (dynamic batch padding via `DataCollatorWithPadding`) |
| Optimizer / Loss | `AdamW` / standard unweighted cross-entropy |
| Mixed precision | `FP16` (`torch.amp.autocast` + `GradScaler`) |
| Max grad norm | `1.0` |
| Seed | `42` |
| Selection metric / Retention | Validation `macro_f1` / `save_total_limit = 1` (`best/` only) |
| Augmentation / Class weighting | None |

**Offline compatibility fix:** `transformers 5.27.1` calls `kernels` inside `model.train()`, which attempts a remote Hub fetch for `kernels-community/activation`. Passing `use_kernels=False` in `from_pretrained(...)` keeps training and reload 100% offline.

## 2. Training Progression & Resource Monitoring

GPU smoke test (`64` train / `64` val, `2` steps) passed first in `3.02s` (`peak_VRAM = 1,302.3 MiB`, loss `4.4109 → 4.3660`, close to theoretical `ln(77) = 4.3438`).

Full 3-epoch run (`1,503` total optimizer steps, **RTX 4050 Laptop GPU**):

| Epoch | Time (s) | Train Loss | Val Loss | Val Acc | Val Macro-F1 | Val Weighted-F1 | Peak VRAM (MiB) | RAM Free (GiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 38.38 | 3.5736 | 2.3763 | 0.5862 | 0.5104 | 0.5331 | 1,317.6 | 0.97 |
| 2 | 30.16 | 1.8880 | 1.3477 | 0.8001 | 0.7583 | 0.7852 | 1,317.6 | 0.96 |
| **3 (best)** | **36.48** | **1.2480** | **1.0987** | **0.8236** | **0.7932** | **0.8127** | **1,317.6** | **1.06** |

- **Total training duration:** `107.32s` (~`1m 47s`)
- **Peak VRAM allocated:** `1,317.6 MiB` (`~21.5%` of `6,140 MiB` total; `1,490.0 MiB` reserved)
- **Disk free on `E:`:** `446.02 GiB` before → `445.77 GiB` after (single retained checkpoint = `256.34 MB`: `model.safetensors` `255.65 MB`, `tokenizer.json` `0.68 MB`, `config.json` `0.01 MB`, metadata/config files)

## 3. Best-Checkpoint Validation Metrics (Epoch 3, `n = 2,001`)

| Metric | Value |
| --- | ---: |
| Validation loss | `1.0987` |
| Accuracy | **`0.8236`** (`353` errors / `2,001`) |
| Macro-F1 | **`0.7932`** |
| Weighted-F1 | **`0.8127`** |
| Macro Precision / Recall | `0.8193` / `0.7977` |
| Weighted Precision / Recall | `0.8289` / `0.8236` |

- **Offline reload verification (`train_baseline.py --verify-checkpoint`):** **PASSED** — reloaded `checkpoints/baseline_distilbert/best` in a fresh subprocess and reproduced exact metrics (`val_loss = 1.098721`, `accuracy = 0.8236`, `macro_f1 = 0.7932`, `weighted_f1 = 0.8127`, `num_errors = 353`).

### Lowest-10 Intents by F1

| Intent | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| `virtual_card_not_working` | 0.0000 | 0.0000 | **0.0000** | 8 |
| `card_swallowed` | 0.0000 | 0.0000 | **0.0000** | 12 |
| `topping_up_by_card` | 0.6000 | 0.1429 | 0.2308 | 21 |
| `card_delivery_estimate` | 0.8333 | 0.2273 | 0.3571 | 22 |
| `why_verify_identity` | 0.6250 | 0.4167 | 0.5000 | 24 |
| `transfer_not_received_by_recipient` | 0.8125 | 0.3824 | 0.5200 | 34 |
| `contactless_not_working` | 1.0000 | 0.4286 | 0.6000 | 7 |
| `compromised_card` | 0.8889 | 0.4706 | 0.6154 | 17 |
| `get_disposable_virtual_card` | 0.7333 | 0.5789 | 0.6471 | 19 |
| `supported_cards_and_currencies` | 0.8750 | 0.5385 | 0.6667 | 26 |

### Highest-10 Intents by F1

`apple_pay_or_google_pay` (`1.0000`, n=25), `passcode_forgotten` (`1.0000`, n=21), `change_pin` (`0.9787`, n=24), `age_limit` (`0.9767`, n=22), `verify_top_up` (`0.9615`, n=25), `automatic_top_up` (`0.9583`, n=25), `lost_or_stolen_phone` (`0.9583`, n=24), `cancel_transfer` (`0.9538`, n=31), `extra_charge_on_statement` (`0.9412`, n=33), `getting_spare_card` (`0.9412`, n=26).

### Top-10 Confusion Pairs (True → Predicted)

| True Intent | Predicted Intent | Count |
| --- | --- | ---: |
| `card_delivery_estimate` | `card_arrival` | 16 |
| `card_swallowed` | `declined_cash_withdrawal` | 10 |
| `topping_up_by_card` | `top_up_failed` | 10 |
| `pin_blocked` | `get_physical_card` | 9 |
| `beneficiary_not_allowed` | `failed_transfer` | 8 |
| `transfer_not_received_by_recipient` | `balance_not_updated_after_bank_transfer` | 8 |
| `top_up_by_bank_transfer_charge` | `transfer_fee_charged` | 6 |
| `virtual_card_not_working` | `getting_virtual_card` | 6 |
| `get_disposable_virtual_card` | `disposable_card_limits` | 5 |
| `pending_transfer` | `balance_not_updated_after_bank_transfer` | 5 |

Full 77-intent breakdown and top-25 pairs are saved in `outputs/phase2/baseline_distilbert/per_intent_metrics.json` and `metrics_summary.json`.

## 4. Saved Artifacts (Gitignored, on `E:`)

- `checkpoints/baseline_distilbert/best/` — best Macro-F1 checkpoint (`256.34 MB`, `save_total_limit = 1`)
- `outputs/phase2/baseline_distilbert/metrics_summary.json`
- `outputs/phase2/baseline_distilbert/per_intent_metrics.json`
- `outputs/phase2/baseline_distilbert/confusion_matrix.npy`
- `outputs/phase2/baseline_distilbert/val_predictions.jsonl` (validation predictions, top-1 confidence, top-3 probabilities)
- `outputs/phase2/baseline_distilbert/training_curves.png`
- `outputs/phase2/baseline_distilbert/confusion_matrix_full.png`
- `outputs/phase2/baseline_distilbert/confusion_matrix_top20.png`

## 5. Key Diagnostic Findings & Phase 3 Recommendations

1. **Clearly underfitted baseline:** Both `train_loss` (`3.57 → 1.89 → 1.25`) and `val_loss` (`2.38 → 1.35 → 1.10`) are still dropping steeply at Epoch 3 when the linear LR schedule hits `0`. With `77` fine-grained classes and a freshly initialized head, `3` epochs at `lr=2e-5` stops far before convergence — testing more epochs (e.g., `6`–`10`) and higher LR (`3e-5`–`5e-5`) is the highest-leverage next experiment.
2. **Tail classes collapse under short training:** Both `0.0000`-F1 intents (`virtual_card_not_working`, `card_swallowed`) are in the smallest classes (`33` and `49` training samples) and were absorbed by larger semantically close neighbors (`getting_virtual_card`, `declined_cash_withdrawal`). Evaluate longer training first before adding class weighting or targeted oversampling as controlled ablations.
3. **Phase 1 similarity clusters directly predicted real errors:** `pin_blocked → get_physical_card` (`9`), `virtual_card_not_working → getting_virtual_card` (`6`), `get_disposable_virtual_card → disposable_card_limits` (`5`), and `why_verify_identity → unable_to_verify_identity / verify_my_identity` (`5` + `4`) closely match the lexical/semantic clusters flagged in Phase 1.
4. **Error analysis next:** Inspect `val_predictions.jsonl` (high-confidence errors vs low-confidence boundary errors) in Phase 3 before designing targeted improvements. Note that `RAM_free` dipped to `~0.93 GiB` during training; keep `num_workers=0` and close unused background apps.
