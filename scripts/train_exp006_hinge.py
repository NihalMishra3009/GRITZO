"""Step 2 — Isolated single-input trigger-matched hinge training (EXP-006-HINGE).

Starts strictly from frozen EXP-005 (checkpoints/exp005_e8_lr5e5/best), keeps
DistilBERT utterance-only (no label text, hypothesis text, or extra heads),
optimizes:
    L = CE(x_id, y) + lambda * mean(max(0, m - [s(x_id) - s(x_neg)]))
where s(x) = max intent logit and x_neg shares the exact same trigger as x_id.

Tunes (lambda, margin) on val.jsonl + dev contrast split ONLY (never reads
test.jsonl), fits and freezes scalar temperature T on val.jsonl, and writes
artifacts strictly under checkpoints/exp006_hinge/ and outputs/ablation_hinge/.
"""

from __future__ import annotations

import gc
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from calibration import fit_temperature_nll, softmax_with_temperature  # noqa: E402
from env_config import get_storage_paths, load_workspace_env  # noqa: E402
from routing import RoutingPolicyConfig, load_support_team_map, route_batch  # noqa: E402
from training.data import load_label_map  # noqa: E402

TRIPLETS_PATH = REPO_ROOT / "configs" / "exp006_hinge_triplets.jsonl"
LEAKAGE_REPORT_PATH = REPO_ROOT / "outputs" / "ablation_hinge" / "contrast_leakage_report.json"
POLICY_PATH = REPO_ROOT / "configs" / "policy_balanced_980.json"
OUT_CKPT_DIR = REPO_ROOT / "checkpoints" / "exp006_hinge" / "best"
OUT_REPORT_DIR = REPO_ROOT / "outputs" / "ablation_hinge"

GRID = [
    {"lambda_hinge": 0.10, "margin": 1.5},
    {"lambda_hinge": 0.20, "margin": 2.0},
    {"lambda_hinge": 0.35, "margin": 2.5},
]
SEED = 42
MAX_LEN = 96
CE_BATCH_SIZE = 16
GRAD_ACCUM_STEPS = 2
LR = 1.5e-5
WEIGHT_DECAY = 0.01
EPOCHS = 2
REPLAY_ROWS_PER_EPOCH = 1600
MAX_VAL_ACC_DROP = 0.005


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def group_triplets(rows: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = defaultdict(dict)
    for r in rows:
        if r["split"] != split:
            continue
        tid = str(r["triplet_id"])
        by_id[tid]["triplet_id"] = tid
        by_id[tid]["trigger"] = r["trigger"]
        by_id[tid][str(r["label"])] = r
    return [t for t in by_id.values() if {"id", "oos", "ambiguous"} <= t.keys()]


def predict_logits(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(
                texts[i : i + batch_size],
                padding=True,
                truncation=True,
                max_length=MAX_LEN,
                return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits.detach().float().cpu().numpy()
            chunks.append(logits)
    return np.vstack(chunks)


def eval_dev(
    model: Any,
    tokenizer: Any,
    val_texts: list[str],
    val_y: np.ndarray,
    dev_rows: list[dict[str, Any]],
    id2label: dict[int, str],
    team_map: Any,
    policy: RoutingPolicyConfig,
    device: torch.device,
) -> dict[str, float]:
    val_logits = predict_logits(model, tokenizer, val_texts, device)
    t_fit = fit_temperature_nll(val_logits, val_y)
    probs = softmax_with_temperature(val_logits, t_fit)
    preds = probs.argmax(axis=1)
    val_acc = float(accuracy_score(val_y, preds))
    val_f1 = float(f1_score(val_y, preds, average="macro", zero_division=0))

    dev_texts = [str(r["text"]) for r in dev_rows]
    dev_logits = predict_logits(model, tokenizer, dev_texts, device)
    eval_policy = RoutingPolicyConfig(
        temperature=t_fit,
        oos_energy_threshold=policy.oos_energy_threshold,
        auto_min_msp=policy.auto_min_msp,
        auto_min_margin=policy.auto_min_margin,
        clarify_min_msp=policy.clarify_min_msp,
        clarify_min_margin=policy.clarify_min_margin,
        top_k=policy.top_k,
        high_risk_auto_min_msp=0.97,
        high_risk_auto_min_margin=0.94,
        selected_model="EXP-006-HINGE",
        calibration_ref="CAL-HINGE",
        policy_id=policy.policy_id,
    )
    decs = route_batch(logits=dev_logits, id2label=id2label, config=eval_policy, team_map=team_map)
    neg_idx = [i for i, r in enumerate(dev_rows) if r["label"] in {"oos", "ambiguous"}]
    id_idx = [i for i, r in enumerate(dev_rows) if r["label"] == "id"]
    false_auto = sum(1 for i in neg_idx if decs[i].action.value == "auto_handle")
    id_auto = sum(1 for i in id_idx if decs[i].action.value == "auto_handle")
    return {
        "temperature": round(t_fit, 6),
        "val_accuracy": round(val_acc, 6),
        "val_macro_f1": round(val_f1, 6),
        "dev_false_auto_rate": round(false_auto / max(1, len(neg_idx)), 4),
        "dev_id_auto_rate": round(id_auto / max(1, len(id_idx)), 4),
    }


def train_candidate(
    *,
    base_ckpt: Path,
    train_rows: list[dict[str, Any]],
    val_texts: list[str],
    val_y: np.ndarray,
    train_triplets: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    id2label: dict[int, str],
    label2id: dict[str, int],
    team_map: Any,
    policy: RoutingPolicyConfig,
    lambda_hinge: float,
    margin: float,
    device: torch.device,
) -> tuple[dict[str, Any], Any, Any]:
    set_seed(SEED)
    tok = AutoTokenizer.from_pretrained(base_ckpt, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_ckpt, local_files_only=True, use_kernels=False
    )
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    rng = random.Random(SEED)
    t0 = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        replay = rng.sample(train_rows, k=min(REPLAY_ROWS_PER_EPOCH, len(train_rows)))
        num_steps = (len(replay) + CE_BATCH_SIZE - 1) // CE_BATCH_SIZE
        trip_pool = list(train_triplets)
        rng.shuffle(trip_pool)

        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        for step in range(num_steps):
            batch_rows = replay[step * CE_BATCH_SIZE : (step + 1) * CE_BATCH_SIZE]
            b_texts = [str(r["text"]) for r in batch_rows]
            b_labels = torch.tensor(
                [int(r["label"]) for r in batch_rows], dtype=torch.long, device=device
            )

            # Cycle 2 trigger-matched triplets per step (6 short utterances)
            t_slice = [
                trip_pool[(step * 2 + k) % len(trip_pool)] for k in range(2)
            ]
            id_texts = [str(t["id"]["text"]) for t in t_slice]
            id_labels = torch.tensor(
                [label2id[str(t["id"]["expected_intent"])] for t in t_slice],
                dtype=torch.long,
                device=device,
            )
            oos_texts = [str(t["oos"]["text"]) for t in t_slice]
            amb_texts = [str(t["ambiguous"]["text"]) for t in t_slice]

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                enc_ce = tok(
                    b_texts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt"
                ).to(device)
                ce_replay = F.cross_entropy(model(**enc_ce).logits, b_labels)

                enc_trip = tok(
                    id_texts + oos_texts + amb_texts,
                    padding=True,
                    truncation=True,
                    max_length=MAX_LEN,
                    return_tensors="pt",
                ).to(device)
                t_logits = model(**enc_trip).logits
                k_n = len(t_slice)
                logits_id = t_logits[:k_n]
                logits_oos = t_logits[k_n : 2 * k_n]
                logits_amb = t_logits[2 * k_n :]

                ce_id = F.cross_entropy(logits_id, id_labels)
                s_id = logits_id.max(dim=1).values
                s_oos = logits_oos.max(dim=1).values
                s_amb = logits_amb.max(dim=1).values
                hinge_oos = F.relu(margin - (s_id - s_oos)).mean()
                hinge_amb = F.relu(margin - (s_id - s_amb)).mean()
                hinge = 0.5 * (hinge_oos + hinge_amb)

                loss = (0.5 * ce_replay + 0.5 * ce_id + lambda_hinge * hinge) / GRAD_ACCUM_STEPS

            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * GRAD_ACCUM_STEPS

            if (step + 1) % GRAD_ACCUM_STEPS == 0 or (step + 1) == num_steps:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"[lambda={lambda_hinge} m={margin}] epoch={epoch}/{EPOCHS} "
            f"mean_loss={running_loss / num_steps:.4f}"
        )

    elapsed_s = time.perf_counter() - t0
    metrics = eval_dev(
        model, tokenizer=tok, val_texts=val_texts, val_y=val_y,
        dev_rows=dev_rows, id2label=id2label, team_map=team_map, policy=policy, device=device,
    )
    metrics.update(
        {
            "lambda_hinge": lambda_hinge,
            "margin": margin,
            "train_seconds": round(elapsed_s, 2),
        }
    )
    return metrics, model, tok


def main() -> int:
    if not LEAKAGE_REPORT_PATH.exists():
        raise SystemExit("Run scripts/check_contrast_leakage.py before training.")
    leakage = json.loads(LEAKAGE_REPORT_PATH.read_text(encoding="utf-8"))
    if not leakage.get("passed"):
        raise SystemExit("Leakage/surface probe failed — halting training.")

    load_workspace_env()
    paths = get_storage_paths()
    splits_dir = paths["INTENTFIT_DATA_DIR"] / "splits"
    base_ckpt = paths["INTENTFIT_CHECKPOINTS_DIR"] / "exp005_e8_lr5e5" / "best"

    id2label, label2id = load_label_map(splits_dir / "label_map.json")
    team_map = load_support_team_map(
        REPO_ROOT / "configs" / "support_team_map.json",
        expected_intents=set(id2label.values()),
    )
    policy = RoutingPolicyConfig.load(POLICY_PATH)
    train_rows = load_jsonl(splits_dir / "train.jsonl")
    val_rows = load_jsonl(splits_dir / "val.jsonl")
    val_texts = [str(r["text"]) for r in val_rows]
    val_y = np.array([int(r["label"]) for r in val_rows], dtype=np.int64)

    triplet_rows = load_jsonl(TRIPLETS_PATH)
    train_triplets = group_triplets(triplet_rows, "train")
    dev_rows = [r for r in triplet_rows if r["split"] == "dev"]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device={device}, train_triplets={len(train_triplets)}, dev_rows={len(dev_rows)}")

    # Baseline val + dev snapshot (read-only)
    base_tok = AutoTokenizer.from_pretrained(base_ckpt, local_files_only=True)
    base_model = AutoModelForSequenceClassification.from_pretrained(
        base_ckpt, local_files_only=True, use_kernels=False
    ).to(device)
    base_metrics = eval_dev(
        base_model, base_tok, val_texts, val_y, dev_rows, id2label, team_map, policy, device
    )
    del base_model, base_tok
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print("BASELINE_VAL_DEV:", json.dumps(base_metrics))

    grid_results: list[dict[str, Any]] = []
    best_key: tuple[tuple[float, float], tuple[float, float]] | None = None
    best_metrics: dict[str, Any] | None = None

    for cfg in GRID:
        metrics, model, tok = train_candidate(
            base_ckpt=base_ckpt,
            train_rows=train_rows,
            val_texts=val_texts,
            val_y=val_y,
            train_triplets=train_triplets,
            dev_rows=dev_rows,
            id2label=id2label,
            label2id=label2id,
            team_map=team_map,
            policy=policy,
            lambda_hinge=cfg["lambda_hinge"],
            margin=cfg["margin"],
            device=device,
        )
        grid_results.append(metrics)
        print("GRID_RESULT:", json.dumps(metrics))

        # Select strictly on val.jsonl + dev contrast split
        acc_ok = metrics["val_accuracy"] >= base_metrics["val_accuracy"] - MAX_VAL_ACC_DROP
        # Higher is better: minimize dev_false_auto_rate, break ties by val_macro_f1
        score = (
            1.0 if acc_ok else 0.0,
            -metrics["dev_false_auto_rate"] + 0.5 * metrics["dev_id_auto_rate"],
        )
        tie = (metrics["val_macro_f1"], -metrics["dev_false_auto_rate"])
        key = (score, tie)
        if best_key is None or key > best_key:
            best_key = key
            best_metrics = metrics
            OUT_CKPT_DIR.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(OUT_CKPT_DIR, safe_serialization=True)
            tok.save_pretrained(OUT_CKPT_DIR)

        del model, tok
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    assert best_metrics is not None
    OUT_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "experiment_id": "EXP-006-HINGE",
        "base_checkpoint": "checkpoints/exp005_e8_lr5e5/best",
        "candidate_checkpoint": str(OUT_CKPT_DIR.relative_to(REPO_ROOT)),
        "device": str(device),
        "baseline_val_dev": base_metrics,
        "grid_results": grid_results,
        "selected_candidate": best_metrics,
    }
    (OUT_REPORT_DIR / "hinge_tuning_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("SELECTED:", json.dumps(best_metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
