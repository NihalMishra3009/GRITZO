"""Single approved blind evaluation of IntentFit on data/splits/test.jsonl (3,080 rows)."""

from __future__ import annotations

import concurrent.futures
import gc
import json
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.env_config import get_storage_paths, load_workspace_env  # noqa: E402
from scripts.routing import RoutingPolicyConfig, load_support_team_map, route_batch  # noqa: E402
from scripts.training.data import load_label_map  # noqa: E402

load_workspace_env()
paths = get_storage_paths()
TEST_PATH = paths["INTENTFIT_DATA_DIR"] / "splits" / "test.jsonl"
LABEL_MAP_PATH = paths["INTENTFIT_DATA_DIR"] / "splits" / "label_map.json"
TEAM_MAP_PATH = REPO_ROOT / "configs" / "support_team_map.json"
POLICY_PATH = REPO_ROOT / "configs" / "policy_balanced_980.json"
OUT_DIR = REPO_ROOT / "outputs" / "final_blind_eval"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accs = (preds == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confs > lo) & (confs <= hi) if i > 0 else (confs >= lo) & (confs <= hi)
        if np.any(mask):
            gap = abs(float(accs[mask].mean()) - float(confs[mask].mean()))
            ece += (np.sum(mask) / len(labels)) * gap
    return float(ece)


def compute_nll_brier(probs: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    clipped = np.clip(probs, 1e-12, 1.0)
    nll = float(-np.log(clipped[np.arange(len(labels)), labels]).mean())
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(labels)), labels] = 1.0
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    return nll, brier


def run_logits(
    checkpoint_dir: Path, texts: list[str], batch_size: int = 32
) -> tuple[np.ndarray, float]:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(checkpoint_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint_dir, local_files_only=True, use_kernels=False
    )
    model.to(device)
    model.eval()

    chunks = []
    t0 = time.perf_counter()
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            enc = tok(
                texts[i : i + batch_size],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits.detach().cpu().numpy()
            chunks.append(logits)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0

    del model
    del tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return np.vstack(chunks), elapsed_s


def softmax(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=1, keepdims=True)


def eval_policy_slice(
    logits: np.ndarray,
    true_labels: list[str],
    id2label: dict[int, str],
    team_map: Any,
    policy: RoutingPolicyConfig,
) -> dict:
    decisions = route_batch(
        logits=logits,
        id2label=id2label,
        config=policy,
        team_map=team_map,
    )
    n = len(decisions)
    actions = Counter(d.action.value for d in decisions)
    auto_idx = [i for i, d in enumerate(decisions) if d.action.value == "auto_handle"]
    auto_intent_ok = sum(1 for i in auto_idx if decisions[i].predicted_intent == true_labels[i])
    auto_team_ok = sum(
        1
        for i in auto_idx
        if decisions[i].support_team == team_map.team_for(true_labels[i])
    )
    hr_residual = sum(
        1
        for i in auto_idx
        if decisions[i].risk_tier == "high" and decisions[i].predicted_intent != true_labels[i]
    )
    total_errors = sum(1 for i, d in enumerate(decisions) if d.predicted_intent != true_labels[i])
    caught_errors = sum(
        1
        for i, d in enumerate(decisions)
        if d.predicted_intent != true_labels[i] and d.action.value != "auto_handle"
    )
    return {
        "total_rows": n,
        "routing_counts": dict(actions),
        "auto_coverage": round(len(auto_idx) / n, 6),
        "auto_intent_accuracy": round(auto_intent_ok / len(auto_idx), 6) if auto_idx else None,
        "auto_team_accuracy": round(auto_team_ok / len(auto_idx), 6) if auto_idx else None,
        "high_risk_residual_errors": hr_residual,
        "total_model_errors": total_errors,
        "errors_caught_by_routing": caught_errors,
        "error_catch_rate": round(caught_errors / total_errors, 6) if total_errors else None,
    }


def main() -> None:
    rows = load_jsonl(TEST_PATH)
    id2label, label2id = load_label_map(LABEL_MAP_PATH)
    team_map = load_support_team_map(TEAM_MAP_PATH, expected_intents=set(id2label.values()))

    texts = [r["text"] for r in rows]
    true_labels = [
        id2label[int(r["label"])] if "label" in r else str(r["label_text"])
        for r in rows
    ]
    y_true = np.array([label2id[lbl] for lbl in true_labels], dtype=np.int64)

    # 1. Baseline EXP-001 on blind test.jsonl
    ckpt_001 = paths["INTENTFIT_CHECKPOINTS_DIR"] / "baseline_distilbert" / "best"
    logits_001, t_001 = run_logits(ckpt_001, texts)
    probs_001 = softmax(logits_001)
    pred_001 = probs_001.argmax(axis=1)
    f1_per_001 = f1_score(y_true, pred_001, average=None, zero_division=0)
    nll_001, _ = compute_nll_brier(probs_001, y_true)

    # 2. Selected EXP-005 + CAL-001 on blind test.jsonl
    ckpt_005 = paths["INTENTFIT_CHECKPOINTS_DIR"] / "exp005_e8_lr5e5" / "best"
    logits_005, t_005 = run_logits(ckpt_005, texts)
    probs_005_raw = softmax(logits_005)
    T = 1.254235
    probs_005_cal = softmax(logits_005 / T)
    pred_005 = probs_005_cal.argmax(axis=1)

    f1_per_005 = f1_score(y_true, pred_005, average=None, zero_division=0)
    nll_raw, brier_raw = compute_nll_brier(probs_005_raw, y_true)
    nll_cal, brier_cal = compute_nll_brier(probs_005_cal, y_true)

    top3_idx = np.argsort(-probs_005_cal, axis=1)[:, :3]
    top3_hits = sum(1 for i in range(len(y_true)) if y_true[i] in top3_idx[i])

    # 3. Routing policy evaluation (base + high-risk override)
    base_policy = RoutingPolicyConfig.load(POLICY_PATH)
    hr_policy = RoutingPolicyConfig(
        temperature=base_policy.temperature,
        oos_energy_threshold=base_policy.oos_energy_threshold,
        auto_min_msp=base_policy.auto_min_msp,
        auto_min_margin=base_policy.auto_min_margin,
        clarify_min_msp=base_policy.clarify_min_msp,
        clarify_min_margin=base_policy.clarify_min_margin,
        top_k=base_policy.top_k,
        high_risk_auto_min_msp=0.97,
        high_risk_auto_min_margin=0.94,
        selected_model=base_policy.selected_model,
        calibration_ref=base_policy.calibration_ref,
        policy_id=base_policy.policy_id,
    )

    routing_base = eval_policy_slice(logits_005, true_labels, id2label, team_map, base_policy)
    routing_hr = eval_policy_slice(logits_005, true_labels, id2label, team_map, hr_policy)

    # 4. Energy & struggle slices
    scaled = logits_005 / T
    m = scaled.max(axis=1, keepdims=True)
    energies = -T * (m.squeeze(1) + np.log(np.exp(scaled - m).sum(axis=1)))
    short_mask = np.array([len(txt.split()) <= 5 for txt in texts])
    confusions = Counter(
        (true_labels[i], id2label[int(pred_005[i])])
        for i in range(len(y_true))
        if pred_005[i] != y_true[i]
    )
    weakest_5 = sorted(
        [(id2label[idx], round(float(f1_per_005[idx]), 4)) for idx in range(len(id2label))],
        key=lambda x: x[1],
    )[:5]

    # 5. Live API concurrent throughput check (20 requests, 4 workers, persist_ticket=False)
    sample_queries = texts[:20]

    def call_api(q: str) -> float:
        req = urllib.request.Request(
            "http://127.0.0.1:8000/api/v1/triage",
            data=json.dumps({"text": q, "persist_ticket": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t_start = time.perf_counter()
        with urllib.request.urlopen(req, timeout=15) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Unexpected HTTP {resp.status}")
            resp.read()
        return (time.perf_counter() - t_start) * 1000.0

    t_conc0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        latencies = list(ex.map(call_api, sample_queries))
    conc_total_s = time.perf_counter() - t_conc0

    report = {
        "split": "data/splits/test.jsonl",
        "rows": len(rows),
        "baseline_exp001": {
            "accuracy": round(float(accuracy_score(y_true, pred_001)), 6),
            "macro_f1": round(
                float(f1_score(y_true, pred_001, average="macro", zero_division=0)), 6
            ),
            "weighted_f1": round(
                float(f1_score(y_true, pred_001, average="weighted", zero_division=0)), 6
            ),
            "ece_15_bins": round(compute_ece(probs_001, y_true), 6),
            "nll": round(nll_001, 6),
            "num_errors": int(np.sum(pred_001 != y_true)),
            "zero_f1_classes": int(np.sum(f1_per_001 == 0)),
        },
        "selected_exp005_cal001": {
            "accuracy": round(float(accuracy_score(y_true, pred_005)), 6),
            "macro_f1": round(
                float(f1_score(y_true, pred_005, average="macro", zero_division=0)), 6
            ),
            "weighted_f1": round(
                float(f1_score(y_true, pred_005, average="weighted", zero_division=0)), 6
            ),
            "top3_recall": round(top3_hits / len(y_true), 6),
            "ece_15_bins_raw": round(compute_ece(probs_005_raw, y_true), 6),
            "ece_15_bins_calibrated": round(compute_ece(probs_005_cal, y_true), 6),
            "nll_raw": round(nll_raw, 6),
            "nll_calibrated": round(nll_cal, 6),
            "brier_raw": round(brier_raw, 6),
            "brier_calibrated": round(brier_cal, 6),
            "num_errors": int(np.sum(pred_005 != y_true)),
            "zero_f1_classes": int(np.sum(f1_per_005 == 0)),
        },
        "routing_policy_balanced_base": routing_base,
        "routing_policy_balanced_high_risk_override": routing_hr,
        "struggle_and_energy_slices": {
            "energy_mean": round(float(energies.mean()), 4),
            "energy_p50": round(float(np.percentile(energies, 50)), 4),
            "energy_p95": round(float(np.percentile(energies, 95)), 4),
            "energy_p98": round(float(np.percentile(energies, 98)), 4),
            "flagged_oos_count": int(np.sum(energies >= base_policy.oos_energy_threshold)),
            "short_query_count": int(np.sum(short_mask)),
            "short_query_accuracy": round(
                float(np.mean(pred_005[short_mask] == y_true[short_mask])), 6
            ),
            "standard_query_accuracy": round(
                float(np.mean(pred_005[~short_mask] == y_true[~short_mask])), 6
            ),
            "weakest_5_intents_f1": weakest_5,
            "top_5_confusions": [
                {"true": t, "pred": p, "count": c} for (t, p), c in confusions.most_common(5)
            ],
        },
        "throughput_and_latency": {
            "batch32_gpu_seconds": round(t_005, 4),
            "batch32_queries_per_sec": round(len(rows) / t_005, 2),
            "batch32_ms_per_query": round((t_005 * 1000.0) / len(rows), 4),
            "api_concurrent_requests": len(latencies),
            "api_concurrent_workers": 4,
            "api_concurrent_total_s": round(conc_total_s, 4),
            "api_concurrent_p50_ms": round(float(np.percentile(latencies, 50)), 2),
            "api_concurrent_p95_ms": round(float(np.percentile(latencies, 95)), 2),
            "api_concurrent_mean_ms": round(float(np.mean(latencies)), 2),
        },
    }

    out_file = OUT_DIR / "blind_test_report.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
