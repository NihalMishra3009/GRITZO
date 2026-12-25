"""Step 1 — Leakage-free validation & surface-features-only probe for EXP-006-HINGE.

Validates trigger-matched 1:1:1 triplets (ID / OOS / Ambiguous), verifies exact
deduplication against train.jsonl, val.jsonl, and test.jsonl (via normalized
SHA-256 hashes only — never prints or inspects test.jsonl text), ensures
eval-only triggers never appear in train, and halts if a surface-features-only
classifier separates {id, oos, ambiguous} above the preregistered threshold.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from env_config import get_storage_paths, load_workspace_env  # noqa: E402

TRIPLETS_PATH = REPO_ROOT / "configs" / "exp006_hinge_triplets.jsonl"
OUT_PATH = REPO_ROOT / "outputs" / "ablation_hinge" / "contrast_leakage_report.json"

MAX_SURFACE_AUROC_OVR = 0.65
MAX_SURFACE_BALANCED_ACC = 0.45
EVAL_ONLY_TRIGGERS = {"apple", "google", "visa", "phone"}
LABEL_ORDER = ("id", "oos", "ambiguous")


def _norm_hash(text: str) -> str:
    norm = " ".join(text.strip().lower().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _load_split_hashes(path: Path) -> set[str]:
    """Hash normalized text lines without retaining or logging raw strings."""
    hashes: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            hashes.add(_norm_hash(str(row["text"])))
    return hashes


def _surface_features(row: dict[str, Any], source_vocab: dict[str, int]) -> list[float]:
    text = str(row["text"])
    stripped = text.strip()
    words = [w for w in stripped.split() if w]
    return [
        float(len(stripped)),
        float(len(words)),
        float(stripped.endswith(".")),
        float(stripped.endswith("?")),
        float(stripped.endswith("!")),
        float(stripped.islower()),
        float(stripped.istitle()),
        float(bool(stripped) and stripped[0].isupper()),
        float(sum(ch.isdigit() for ch in stripped)),
        float(source_vocab[str(row["source"])]),
    ]


def main() -> int:
    load_workspace_env()
    paths = get_storage_paths()
    splits_dir = paths["INTENTFIT_DATA_DIR"] / "splits"

    rows = [
        json.loads(line)
        for line in TRIPLETS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # 1. Check 1:1:1 triplet balance and trigger/family grouping
    by_triplet: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_triplet[str(r["triplet_id"])].append(r)

    triplet_errors: list[str] = []
    for tid, items in by_triplet.items():
        labels = [str(i["label"]) for i in items]
        if Counter(labels) != Counter(LABEL_ORDER):
            triplet_errors.append(f"Triplet {tid} is not 1:1:1: {labels}")
        if len({str(i["trigger"]) for i in items}) != 1:
            triplet_errors.append(f"Triplet {tid} mixes triggers.")
        if len({str(i["split"]) for i in items}) != 1:
            triplet_errors.append(f"Triplet {tid} mixes splits.")

    # 2. Eval-only trigger isolation
    train_triggers = {str(r["trigger"]).lower() for r in rows if r["split"] == "train"}
    dev_triggers = {str(r["trigger"]).lower() for r in rows if r["split"] == "dev"}
    eval_triggers = {str(r["trigger"]).lower() for r in rows if r["split"] == "eval_only"}
    leak_eval_in_train = sorted((EVAL_ONLY_TRIGGERS | eval_triggers) & train_triggers)
    leak_dev_in_train = sorted(dev_triggers & train_triggers)

    # 3. Exact normalized deduplication within triplets & against train/val/test
    seen_hashes: dict[str, str] = {}
    internal_dupes: list[str] = []
    for r in rows:
        h = _norm_hash(str(r["text"]))
        if h in seen_hashes:
            internal_dupes.append(f"{r['triplet_id']}:{r['label']} duplicates {seen_hashes[h]}")
        seen_hashes[h] = f"{r['triplet_id']}:{r['label']}"

    split_overlaps: dict[str, int] = {}
    for split_name in ("train", "val", "test"):
        split_hashes = _load_split_hashes(splits_dir / f"{split_name}.jsonl")
        overlap_count = sum(1 for h in seen_hashes if h in split_hashes)
        split_overlaps[split_name] = overlap_count

    # 4. Surface-features-only 5-fold stratified probe
    sources = sorted({str(r["source"]) for r in rows})
    source_vocab = {s: i for i, s in enumerate(sources)}
    X = np.array([_surface_features(r, source_vocab) for r in rows], dtype=np.float64)
    label_to_idx = {lbl: idx for idx, lbl in enumerate(LABEL_ORDER)}
    y = np.array([label_to_idx[str(r["label"])] for r in rows], dtype=np.int64)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros((len(rows), 3), dtype=np.float64)
    oof_preds = np.zeros(len(rows), dtype=np.int64)
    for fit_idx, eval_idx in skf.split(X, y):
        scaler = StandardScaler()
        x_fit = scaler.fit_transform(X[fit_idx])
        x_eval = scaler.transform(X[eval_idx])
        clf = LogisticRegression(max_iter=500, random_state=42)
        clf.fit(x_fit, y[fit_idx])
        oof_probs[eval_idx] = clf.predict_proba(x_eval)
        oof_preds[eval_idx] = clf.predict(x_eval)

    surface_auroc_ovr = float(roc_auc_score(y, oof_probs, multi_class="ovr", average="macro"))
    surface_bal_acc = float(balanced_accuracy_score(y, oof_preds))

    per_class_stats: dict[str, dict[str, float]] = {}
    for idx, lbl in enumerate(LABEL_ORDER):
        mask = y == idx
        per_class_stats[lbl] = {
            "count": int(mask.sum()),
            "mean_chars": round(float(X[mask, 0].mean()), 2),
            "mean_words": round(float(X[mask, 1].mean()), 2),
            "period_rate": round(float(X[mask, 2].mean()), 3),
            "question_rate": round(float(X[mask, 3].mean()), 3),
            "starts_upper_rate": round(float(X[mask, 7].mean()), 3),
        }

    split_counts = dict(Counter(str(r["split"]) for r in rows))
    passed = (
        not triplet_errors
        and not leak_eval_in_train
        and not leak_dev_in_train
        and not internal_dupes
        and all(v == 0 for v in split_overlaps.values())
        and surface_auroc_ovr <= MAX_SURFACE_AUROC_OVR
        and surface_bal_acc <= MAX_SURFACE_BALANCED_ACC
    )

    report = {
        "triplets_path": str(TRIPLETS_PATH.relative_to(REPO_ROOT)),
        "total_rows": len(rows),
        "total_triplets": len(by_triplet),
        "split_row_counts": split_counts,
        "triplet_errors": triplet_errors,
        "train_triggers": sorted(train_triggers),
        "dev_triggers": sorted(dev_triggers),
        "eval_only_triggers": sorted(eval_triggers),
        "leak_eval_in_train": leak_eval_in_train,
        "leak_dev_in_train": leak_dev_in_train,
        "internal_duplicates": internal_dupes,
        "split_overlap_counts": split_overlaps,
        "surface_probe": {
            "oof_auroc_ovr_macro": round(surface_auroc_ovr, 4),
            "max_allowed_auroc_ovr": MAX_SURFACE_AUROC_OVR,
            "oof_balanced_accuracy": round(surface_bal_acc, 4),
            "max_allowed_balanced_accuracy": MAX_SURFACE_BALANCED_ACC,
            "per_class_stats": per_class_stats,
        },
        "passed": passed,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
