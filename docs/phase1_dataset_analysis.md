# Phase 1 — Dataset Exploration & Split Analysis (`PolyAI/banking77`)

Date: 2026-12-24  
Scope: Offline exploratory analysis strictly on the official `train` split (`10,003` rows). The official `test` split (`3,080` rows) was preserved untouched and never inspected. No text cleaning, deduplication, augmentation, or model training was performed.

## 1. Reproducible Split & Artifacts

Generated offline by `scripts/prepare_data.py` (`StratifiedShuffleSplit`, `val_size=0.2`, `seed=42`) into gitignored `data/splits/`:

| File | Rows | SHA-256 (prefix) | Status |
| --- | ---: | --- | --- |
| `data/splits/train.jsonl` | `8,002` | `6abb981974c2` | Training split (80% of official train) |
| `data/splits/val.jsonl` | `2,001` | `c62ce47ffd21` | Validation split (20% of official train) |
| `data/splits/test.jsonl` | `3,080` | `bb65634edd50` | Official test split, preserved untouched |
| `data/splits/label_map.json` | 77 classes | — | Exact `id2label` / `label2id` mapping |
| `data/splits/split_manifest.json` | — | — | Metadata, checksums, train/val counts only |

- Re-running `scripts/prepare_data.py` produced identical SHA-256 checksums (deterministic).
- Maximum absolute proportion difference between `train.jsonl` and `val.jsonl` across all 77 classes: **`0.00037`**.
- **Schema quirks preserved verbatim:** label `51` is capitalized (`Refund_not_showing_up`) and label `53` ends with a question mark (`reverted_card_payment?`).

Generated offline by `scripts/eda_banking77.py` (orchestrating the modular `scripts/eda/` package: `quality.py`, `linguistic.py`, `similarity.py`, and `plotting.py`) into gitignored `outputs/phase1/` on `E:`:
- `eda_stats.json` — full numerical summary
- `representative_examples.json` — 3 deterministic examples (`short`, `median`, `long`) per intent (231 total)
- `class_distribution.png` — horizontal bar chart of all 77 intents
- `length_distributions.png` — character, word, and DistilBERT token histograms
- `intent_similarity_heatmap.png` — top-20 most closely related intents (TF-IDF centroid cosine similarity)
- `noise_and_patterns.png` — informal language, formatting, and overlap prevalence

Interactive notebook: `notebooks/01_dataset_exploration.ipynb` (verified end-to-end via `jupyter nbconvert --execute`, exit code `0`).

## 2. Class Distribution & Imbalance (Official Train Split, `n = 10,003`)

| Statistic | Value |
| --- | ---: |
| Number of classes | `77` |
| Minimum count | `35` (`contactless_not_working`) |
| Maximum count | `187` (`card_payment_fee_charged`) |
| Mean count | `129.91` |
| Median count | `127.0` |
| Standard deviation | `32.73` |
| Coefficient of variation | `0.2519` |
| Imbalance ratio (`max / min`) | **`5.34x`** |

- **Smallest 5 classes:** `contactless_not_working` (`35`: 28 train / 7 val), `virtual_card_not_working` (`41`: 33 train / 8 val), `card_acceptance` (`59`), `card_swallowed` (`61`), `lost_or_stolen_card` (`82`).
- **Largest 5 classes:** `card_payment_fee_charged` (`187`), `direct_debit_payment_not_recognised` (`182`), `balance_not_updated_after_cheque_or_cash_deposit` (`181`), `wrong_amount_of_cash_received` (`180`), `cash_withdrawal_charge` (`177`).
- Because the smallest validation classes have only `7`–`8` examples each, **per-class validation F1 will be noisy** on tail classes; track **Macro-F1** alongside accuracy and inspect per-class errors carefully.

## 3. All 77 Intent Labels & Representative Messages (Median-Length Example)

| ID | Intent Label | Total | Train (80%) | Val (20%) | Representative Example (official train) |
| ---: | --- | ---: | ---: | ---: | --- |
| 0 | `activate_my_card` | 159 | 127 | 32 | Would it be possible to activate my card? |
| 1 | `age_limit` | 110 | 88 | 22 | Do you have a children account available? |
| 2 | `apple_pay_or_google_pay` | 126 | 101 | 25 | My google top-up pay is not going through |
| 3 | `atm_support` | 87 | 70 | 17 | Can I get money out of any machine? |
| 4 | `automatic_top_up` | 127 | 102 | 25 | where can I find the auto-top up option? |
| 5 | `balance_not_updated_after_bank_transfer` | 171 | 137 | 34 | I made a bank transfer and the balance hasn't updated yet. |
| 6 | `balance_not_updated_after_cheque_or_cash_deposit` | 181 | 145 | 36 | Why has my account balance not changed after depositing a cheque? |
| 7 | `beneficiary_not_allowed` | 156 | 125 | 31 | The app won't let me transfer money to a beneficiary |
| 8 | `cancel_transfer` | 157 | 126 | 31 | I would like to cancel a transfer...is this possible? |
| 9 | `card_about_to_expire` | 129 | 103 | 26 | What steps should I take before my card expires? |
| 10 | `card_acceptance` | 59 | 47 | 12 | Can I use my card wherever I want? |
| 11 | `card_arrival` | 153 | 122 | 31 | Was there a number to track that I could get? |
| 12 | `card_delivery_estimate` | 112 | 90 | 22 | can I choose delivery times to suite me? |
| 13 | `card_linking` | 139 | 111 | 28 | If my card was lost or stolen can I re-link it? |
| 14 | `card_not_working` | 112 | 90 | 22 | I can't seem to be able to use my card |
| 15 | `card_payment_fee_charged` | 187 | 149 | 38 | This fee shouldn't be there after I paid with a card. |
| 16 | `card_payment_not_recognised` | 168 | 134 | 34 | There's a payment in the app that I didn't authorize. |
| 17 | `card_payment_wrong_exchange_rate` | 167 | 134 | 33 | I bought an item that I was charged a different exchange rate for. |
| 18 | `card_swallowed` | 61 | 49 | 12 | Will you please help me get my card back? |
| 19 | `cash_withdrawal_charge` | 177 | 141 | 36 | There was an unexpected fee for my cash withdrawal! |
| 20 | `cash_withdrawal_not_recognised` | 160 | 128 | 32 | Some cash withdrawal that I didn't make showed up in the app. |
| 21 | `change_pin` | 122 | 98 | 24 | Can I change my PIN at any cash machines? |
| 22 | `compromised_card` | 86 | 69 | 17 | What do I do if I believe to be a victim of credit card fraud? |
| 23 | `contactless_not_working` | 35 | 28 | 7 | Why wasn't my contactless accepted at the metro? |
| 24 | `country_support` | 129 | 103 | 26 | What countries do your accounts support? |
| 25 | `declined_card_payment` | 153 | 122 | 31 | What is the reason my payment was not accepted? |
| 26 | `declined_cash_withdrawal` | 173 | 138 | 35 | When I tried to access my cash, I wasn't allowed! |
| 27 | `declined_transfer` | 133 | 106 | 27 | I wanted to know why my transaction didn't go through. |
| 28 | `direct_debit_payment_not_recognised` | 182 | 145 | 37 | There is a direct debit transaction that I did not authorize |
| 29 | `disposable_card_limits` | 121 | 97 | 24 | Is there a limit to using a disposable virtual card? |
| 30 | `edit_personal_details` | 121 | 97 | 24 | How can I change my name in my profile? |
| 31 | `exchange_charge` | 121 | 97 | 24 | Does it cost extra to exchange foreign currencies? |
| 32 | `exchange_rate` | 112 | 90 | 22 | What is the basis of your exchange rates? |
| 33 | `exchange_via_app` | 118 | 94 | 24 | How can I exchange currencies with this app? |
| 34 | `extra_charge_on_statement` | 166 | 133 | 33 | Can you tell me what this fee is on my statement? |
| 35 | `failed_transfer` | 137 | 110 | 27 | What do I need to do to correct this failed transfer? |
| 36 | `fiat_currency_support` | 126 | 101 | 25 | I need to hold money, what currencies can I use? |
| 37 | `get_disposable_virtual_card` | 97 | 78 | 19 | How do I receive a disposable virtual card? |
| 38 | `get_physical_card` | 106 | 85 | 21 | Why have I not received my PIN |
| 39 | `getting_spare_card` | 129 | 103 | 26 | Is there a charge for getting more cards? |
| 40 | `getting_virtual_card` | 98 | 78 | 20 | I did not get my virtual card yet, Why? |
| 41 | `lost_or_stolen_card` | 82 | 66 | 16 | I think my card is lost.  What do I do? |
| 42 | `lost_or_stolen_phone` | 121 | 97 | 24 | My phone was left behind.  Can I still use my card? |
| 43 | `order_physical_card` | 120 | 96 | 24 | Where are your cards delivered to? |
| 44 | `passcode_forgotten` | 105 | 84 | 21 | I seem to of forgotten my passcode. |
| 45 | `pending_card_payment` | 159 | 127 | 32 | Is there a problem that makes my payments show pending? |
| 46 | `pending_cash_withdrawal` | 143 | 114 | 29 | Why is the cash transaction still showing as not completed? |
| 47 | `pending_top_up` | 149 | 119 | 30 | I'm still waiting for my top-up to go through |
| 48 | `pending_transfer` | 148 | 118 | 30 | What is the average pending time for a transaction? |
| 49 | `pin_blocked` | 115 | 92 | 23 | I attempted to enter my pin to many times. |
| 50 | `receiving_money` | 95 | 76 | 19 | Can I directly deposit my salary to this account? |
| 51 | `Refund_not_showing_up` | 162 | 130 | 32 | Please help me.  I am still waiting on a refund. |
| 52 | `request_refund` | 169 | 135 | 34 | I would like my refund for this item I bought. |
| 53 | `reverted_card_payment?` | 161 | 129 | 32 | Is it possible that my card payment was reverted? |
| 54 | `supported_cards_and_currencies` | 129 | 103 | 26 | Will you accept my credit card, it my only one. |
| 55 | `terminate_account` | 108 | 86 | 22 | unhappy with service need to delete account |
| 56 | `top_up_by_bank_transfer_charge` | 111 | 89 | 22 | Are there any charges for receiving money? |
| 57 | `top_up_by_card_charge` | 114 | 91 | 23 | How much does it cost to top up a US-issued card? |
| 58 | `top_up_by_cash_or_cheque` | 114 | 91 | 23 | I'll send a check to top up my account |
| 59 | `top_up_failed` | 145 | 116 | 29 | I tried to top up but the app rejected it. |
| 60 | `top_up_limits` | 97 | 78 | 19 | Can I create my own top-up limit? |
| 61 | `top_up_reverted` | 146 | 117 | 29 | Is there a reason for my top up to be cancelled? |
| 62 | `topping_up_by_card` | 103 | 82 | 21 | I want to transfer money using my credit card. |
| 63 | `transaction_charged_twice` | 175 | 140 | 35 | I have been charged twice for the same transaction. |
| 64 | `transfer_fee_charged` | 172 | 138 | 34 | Why was there an extra charge when I transferred money? |
| 65 | `transfer_into_account` | 113 | 90 | 23 | I can't figure out how to transfer money into my account. |
| 66 | `transfer_not_received_by_recipient` | 171 | 137 | 34 | I need to check status as my friend hasn't got money I sent. |
| 67 | `transfer_timing` | 128 | 102 | 26 | When does my transfer from the US arrive in my account? |
| 68 | `unable_to_verify_identity` | 102 | 82 | 20 | The app is telling me that I am not me. |
| 69 | `verify_my_identity` | 104 | 83 | 21 | What do you demand for identity verification? |
| 70 | `verify_source_of_funds` | 113 | 90 | 23 | I need to know where my funds come from. |
| 71 | `verify_top_up` | 126 | 101 | 25 | I can't see a verification code anywhere |
| 72 | `virtual_card_not_working` | 41 | 33 | 8 | I can't seem to get my virtual card to work. |
| 73 | `visa_or_mastercard` | 135 | 108 | 27 | Will I get a Visa card or Mastercard? |
| 74 | `why_verify_identity` | 121 | 97 | 24 | Is it really necessary to verify my Identity? |
| 75 | `wrong_amount_of_cash_received` | 180 | 144 | 36 | Asked for $100 but only got $20. Why would this happen? |
| 76 | `wrong_exchange_rate_for_cash_withdrawal` | 163 | 130 | 33 | The wrong exchange rate was applied to me while pulling out cash. |

**Notable label-semantics observation:** `get_physical_card` (ID 38) contains physical-card PIN delivery queries (e.g., `"Why have I not received my PIN"`), explaining its lexical overlap with `pin_blocked` and `change_pin`.

## 4. Message & DistilBERT Token Lengths

Measured offline with `distilbert/distilbert-base-uncased` tokenizer (special tokens `[CLS]`/`[SEP]` included):

| Metric | Min | p5 | p25 | p50 | p75 | p90 | p95 | p99 | Max | Mean | Std |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Characters | 13 | 26 | 36 | 47 | 64 | 109.8 | 151.9 | 220.98 | 433 | 59.47 | 40.87 |
| Words | 2 | 5 | 7 | 10 | 13 | 22 | 29 | 43 | 79 | 11.95 | 7.89 |
| DistilBERT tokens | 4 | 8 | 11 | 13 | 17 | 28 | 37 | 53 | **98** | 16.21 | 9.22 |

Rows exceeding token length thresholds: `>32`: `701` (`7.01%`), `>48`: `147` (`1.47%`), `>64`: `30` (`0.30%`), `>96`: `1` (`0.01%`), **`>128`: `0` (`0.00%`)**.

## 5. Missing Values, Duplicates & Conflicting Labels

- Missing / null / empty / whitespace-only text or labels: **`0`**.
- **Exact raw duplicates:** `0` (`10,003` unique strings; `0` train→val overlap).
- **Lowercase + collapsed-whitespace duplicates:** `4` groups (`4` extra rows), all caused by leading/trailing `\n` whitespace; **`0` conflicting labels**; `1` overlaps between `train.jsonl` and `val.jsonl` (`0.05%` of val).
- **Punctuation-stripped normalized duplicates:** `31` groups (`31` extra rows, mainly `top up` vs `top-up` and `$1`/`£1`/`€1` variants); `11` overlap between `train.jsonl` and `val.jsonl` (`0.55%` of val); **`1` conflicting-label group** (both rows inside `train.jsonl`, `0` conflicts cross `train`↔`val`):
  - `source_index 2002` (`train.jsonl`): `"Has my top up gone through?"` → `pending_top_up`
  - `source_index 3160` (`train.jsonl`): `"Has my top-up gone through?"` → `top_up_reverted`

### Near-Duplicate `train` ↔ `val` Overlap Review & Implications

All `11` punctuation-stripped overlaps share **identical labels** (`0` conflicting):
- **1** leading-whitespace duplicate (`atm_support`: `VAL[4595]` `'\nWhere can I withdraw money from?'` vs `TR[4594]`).
- **9** punctuation/hyphen/casing/emoticon variants: `pending_top_up` (`VAL[2005]`, `VAL[2009]`), `top_up_reverted` (`VAL[3165]`, `VAL[3271]`), `passcode_forgotten` (`VAL[4903]`), `declined_cash_withdrawal` (`VAL[5025]`), `declined_transfer` (`VAL[5559]`), `verify_top_up` (`VAL[7716]`, `VAL[7747]`).
- **1** currency-symbol swap (`extra_charge_on_statement`: `£1` `VAL[574]` vs `€1` `TR[610]`), which produces distinct tokens under DistilBERT rather than a true duplicate.

**Implications:**
- At most `10 / 2,001` (`~0.50%`) validation rows are near-exact formatting/punctuation variants of training rows — a small optimistic upper-bound bias that does **not** invalidate `val.jsonl` for model selection.
- The two smallest tail classes (`contactless_not_working`, `virtual_card_not_working`) have **zero** overlap rows.
- Keeping the raw `seed=42` split preserves clean baseline comparability; if stricter leakage sensitivity checks are desired later, run a separate normalized-group-split ablation on the official `train` split without touching `test.jsonl`.

### Data-Hygiene Boundary for Phase 2+

Phase 1 ran corpus profiling on the full official `train` split (`10,003` rows = `train.jsonl` + `val.jsonl`) strictly before modeling. **All future training-specific analysis** — vocabulary/typo rules, centroids, class weights, augmentation, threshold tuning, and feature statistics — **must use `data/splits/train.jsonl` (`8,002` rows) exclusively**, keeping `val.jsonl` strictly held out for model selection and `test.jsonl` blind until final evaluation.

## 6. Closely Related Intents & Potentially Ambiguous Messages

Using unsupervised TF-IDF (`(1, 2)`-grams, sublinear TF, English stop words) centroid cosine similarity (no classifier trained):

- Off-diagonal summary: mean `0.0731`, max **`0.8315`** (`28` pairs ≥ `0.5`, `11` pairs ≥ `0.6`, `4` pairs ≥ `0.7`).
- **Top 10 most similar intent pairs:**
  1. `verify_my_identity` ↔ `why_verify_identity` (`0.8315`)
  2. `card_payment_wrong_exchange_rate` ↔ `wrong_exchange_rate_for_cash_withdrawal` (`0.8039`)
  3. `getting_virtual_card` ↔ `virtual_card_not_working` (`0.7958`)
  4. `disposable_card_limits` ↔ `get_disposable_virtual_card` (`0.7054`)
  5. `get_disposable_virtual_card` ↔ `virtual_card_not_working` (`0.6894`)
  6. `unable_to_verify_identity` ↔ `verify_my_identity` (`0.6629`)
  7. `get_physical_card` ↔ `pin_blocked` (`0.6411`)
  8. `Refund_not_showing_up` ↔ `request_refund` (`0.6323`)
  9. `unable_to_verify_identity` ↔ `why_verify_identity` (`0.6300`)
  10. `card_payment_wrong_exchange_rate` ↔ `exchange_rate` (`0.6208`)
- `2,078` rows (`20.77%`) are closer in bag-of-words TF-IDF space to a *different* intent centroid than their assigned label, highlighting why contextual transformer attention matters over lexical features. Representative ambiguous examples:
  - `"My transfer is pending too long."` (`balance_not_updated_after_bank_transfer` vs `pending_transfer`)
  - `"Why would you cancel my transfer?"` (`declined_transfer` vs `cancel_transfer`)
  - `"My top-up was declined"` (`top_up_failed` vs `declined_transfer`)
  - `"how to get new card?"` (`contactless_not_working` vs `card_arrival`)

## 7. Informal Language, Abbreviations & Spelling Errors

| Signal | Rows | % | Heuristic Caveat |
| --- | ---: | ---: | --- |
| Apostrophe contractions | 2,167 | 21.66% | Normal conversational English |
| Domain acronyms (`atm`, `app`, `pin`, `gbp`, `swift`, ...) | 1,549 | 15.49% | Carry core intent signal; preserve |
| No ending punctuation | 1,319 | 13.19% | Normal short query style |
| Question-word start without trailing `?` | 684 | 6.84% | Upper bound (also matches multi-sentence texts ending in `.`) |
| All lowercase | 440 | 4.40% | Handled natively by `distilbert-base-uncased` |
| Digits or currency symbols (`£`, `$`, `€`) | 212 | 2.12% | Semantic cue in charge/limit queries; preserve |
| Missing-apostrophe contractions (`didnt`, `dont`, `cant`, ...) | 107 | 1.07% | `"id"` excluded (counted under `DOMAIN_ACRONYMS` only to avoid double-counting) |
| Repeated punctuation (`??`, `!!`, `...`) | 55 | 0.55% | Minor |
| Chat abbreviations (`info`, `asap`, `thru`, `u`, `pls`) | 53 | 0.53% | Minor |
| Non-ASCII characters (`£` ×30, `€` ×21, nbsp ×2, `…` ×1) | 52 | 0.52% | Preserve currency symbols |
| All uppercase | 10 | 0.10% | e.g., `"WHAT IS THE SOLUTION OF THIS PROBLEM"` |
| Character elongation (3+ repeated chars) | 0 | 0.00% | None detected |

- **Heuristic typo scan** (`60` singleton alphabetic tokens len ≥ 5 within Damerau/Levenshtein distance 1 of corpus words with freq ≥ 25) found real misspellings such as `acount`, `moeney`, `transger`, `trasfer`, `paymet`, `exchage`, `exhange`, `chargged`, `tranasaction`, `transation`, `witdrawal`, `usign`, `indentity`, `recived`, `currences`, `currancy`, `currecy`, `tranfers`, `ordere`, `roder`, `verifacation`, `mastecard`, `diret` (with a small number of valid-word false positives such as `declines`, `chance`, `alter`, `brought`, `ought`, `bring`).
- Grammar/word-choice errors also appear in representative samples (e.g., `"to suite me"`, `"seem to of forgotten"`, `"pin to many times"`, `"it my only one"`).

## 8. Evidence-Based Recommendations for Phase 2 (Baseline Training)

1. **Sequence length & batching:** Use `max_length=128` (covers `100%` of train split with zero truncation) together with dynamic padding (`DataCollatorWithPadding`) rather than static padding to `512` or `128`. With median length `13` tokens and p95 `37`, dynamic padding dramatically reduces compute and VRAM usage on the 6 GB RTX 4050.
2. **Minimal/no destructive preprocessing:** Do **not** strip punctuation, currency symbols (`£`/`$`/`€`), digits, or domain acronyms (`ATM`, `PIN`, `SWIFT`, `SEPA`). Only whitespace stripping is strictly benign (`4` rows had stray `\n` padding), and even leaving raw text in the baseline keeps comparisons clean.
3. **Evaluation metrics:** Report **Macro-F1** alongside accuracy and weighted F1 because of the `5.34x` class imbalance (`contactless_not_working` has only `7` validation rows; `virtual_card_not_working` has `8`). Log confusion matrices focusing on the 4 tight clusters (identity verification, exchange rates, virtual/disposable cards, refunds).
4. **Baseline first, then targeted ablations:** Train a clean, unaugmented `distilbert-base-uncased` baseline on `data/splits/train.jsonl` and evaluate exclusively on `data/splits/val.jsonl`. Save class-weighted loss, focal loss, label smoothing, typo-robust augmentation, or deduplication as controlled post-baseline ablations measured against the baseline.
5. **Track duplicate overlap transparently:** Only `1` lowercased+whitespace-normalized duplicate (`0.05%`) and `11` punctuation-stripped duplicates (`0.55%`) cross `train`→`val`, so leakage is tiny — note it in baseline reporting and keep `test.jsonl` strictly untouched until final evaluation.
6. **Hardware/memory settings:** With ~`2.4 GiB` available RAM during Phase 0 and `6 GiB` VRAM, use modest batch sizes (e.g., `16` or `32` with `fp16`), `dataloader_num_workers=0` on Windows, and keep checkpoints/outputs on `E:`.
