"""Milestone 5B.2: robustness and out-of-scope evaluation on synthetic probes.

Evaluates the preserved ``EXP-005`` checkpoint + ``CAL-001`` temperature scalar
on independently authored, source-tagged synthetic probes (strictly separated
into ``dev`` and ``eval`` JSONL files). Never accesses ``test.jsonl``, retrains,
or modifies model weights.
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from calibration import softmax_with_temperature  # noqa: E402
from env_config import get_storage_paths, load_workspace_env  # noqa: E402
from training.data import load_label_map  # noqa: E402
from uncertainty import compute_all_uncertainty_signals  # noqa: E402

DEV_PROBES_PATH = SCRIPT_DIR.parent / "configs" / "probes_dev_5b2.jsonl"
EVAL_PROBES_PATH = SCRIPT_DIR.parent / "configs" / "probes_eval_5b2.jsonl"
CAL_PARAMS_PATH = SCRIPT_DIR.parent / "configs" / "calibration_exp005.json"
SELECTED_EXP = "exp005_e8_lr5e5"

VALID_CATEGORIES = (
    "unrelated_request",
    "unsupported_banking",
    "ambiguous_message",
    "multi_intent",
    "informal_typo_abbrev",
    "in_scope_control",
)


def load_probes(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if not rows:
        raise ValueError(f"Probe file is empty: {path}")
    return rows


def compute_binary_oos_metrics(
    scores: np.ndarray,
    is_oos: np.ndarray,
) -> dict[str, float]:
    """Compute AUROC and AUPRC where positive class (1) = OOS / should-reject."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.asarray(is_oos, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    return {
        "auroc": round(float(roc_auc_score(y, s)), 4),
        "auprc": round(float(average_precision_score(y, s)), 4),
        "pos_count": int(y.sum()),
        "neg_count": int((1 - y).sum()),
    }


def _run_offline_inference(texts: list[str], ckpt_dir: Path, max_length: int = 128) -> np.ndarray:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        ckpt_dir, local_files_only=True, use_kernels=False
    )
    model.to(device)
    model.eval()

    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    inputs = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        logits = model(**inputs).logits
    return logits.float().cpu().numpy()


def _save_plots(
    *,
    out_dir: Path,
    category_stats: dict[str, dict[str, Any]],
    oos_table: dict[str, dict[str, dict[str, float]]],
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    cats = list(VALID_CATEGORIES)
    short_cats = [
        "Unrelated\n(OOS)",
        "Unsupported\nBanking (OOS)",
        "Ambiguous\n(Review)",
        "Multi-Intent\n(Review)",
        "Informal /\nTypos (ID)",
        "Clean\nControl (ID)",
    ]
    sig_keys = ("msp_uncertainty", "margin_uncertainty", "normalized_entropy", "energy")
    sig_labels = ("1 - Cal. Max Prob", "1 - Margin", "Norm. Entropy", "Energy (T_final)")
    colors = ("#2b6cb0", "#2f855a", "#dd6b20", "#805ad5")

    # 1. Mean uncertainty signal profile across the 6 probe categories.
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.8))
    x = np.arange(len(cats))
    for ax, key, label, color in zip(axes.ravel(), sig_keys, sig_labels, colors, strict=True):
        means = [category_stats[c]["signals"][key]["mean"] for c in cats]
        stds = [category_stats[c]["signals"][key]["std"] for c in cats]
        ax.bar(x, means, yerr=stds, capsize=3, color=color, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(short_cats, fontsize=8)
        ax.set_ylabel("Mean Score (higher = more uncertain)")
        ax.set_title(label, fontsize=10)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle(
        "Phase 5B.2 — Uncertainty Signal Profiles by Synthetic Probe Category", fontsize=12
    )
    fig.tight_layout()
    p1 = out_dir / "category_signal_robustness.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    # 2. OOS detection AUROC across the 4 binary tasks.
    tasks = [
        ("unrelated_vs_control", "Unrelated\nvs Control"),
        ("unsupported_vs_control", "Unsupported Banking\nvs Control"),
        ("all_oos_vs_all_inscope", "All OOS\nvs All In-Scope"),
        ("all_flagged_vs_control", "All Flagged\nvs Control"),
    ]
    all_sig_keys = (*sig_keys, "combo_avg_msp_margin")
    all_sig_labels = (*sig_labels, "Avg(MSP, Margin)")
    all_colors = (*colors, "#1a202c")

    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    tx = np.arange(len(tasks))
    width = 0.16
    for idx, (skey, slbl, col) in enumerate(
        zip(all_sig_keys, all_sig_labels, all_colors, strict=True)
    ):
        vals = [oos_table[tkey][skey]["auroc"] for tkey, _ in tasks]
        offset = (idx - 2) * width
        bars = ax.bar(tx + offset, vals, width=width * 0.92, label=slbl, color=col)
        for bar, v in zip(bars, vals, strict=True):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", size=7)
    ax.axhline(0.5, linestyle=":", color="#718096", linewidth=1.0, label="Random (0.50)")
    ax.set_xticks(tx)
    ax.set_xticklabels([lbl for _, lbl in tasks], fontsize=9)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("AUROC (positive = OOS / review)")
    ax.set_title("Phase 5B.2 — Out-of-Scope & Review Detection AUROC (Eval Probes, n = 90)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.26), ncol=3, fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p2 = out_dir / "oos_detection_comparison.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    return [p1.name, p2.name]


def main() -> int:
    load_workspace_env()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    paths = get_storage_paths()
    cal_params = json.loads(CAL_PARAMS_PATH.read_text(encoding="utf-8"))
    temperature = float(cal_params["temperature_final"])
    ckpt_dir = paths["INTENTFIT_CHECKPOINTS_DIR"] / SELECTED_EXP / "best"
    out_dir = paths["INTENTFIT_OUTPUTS_DIR"] / "phase5b" / "m2_probes"
    out_dir.mkdir(parents=True, exist_ok=True)

    id2label, _ = load_label_map(paths["INTENTFIT_DATA_DIR"] / "splits" / "label_map.json")
    eval_probes = load_probes(EVAL_PROBES_PATH)
    dev_probes = load_probes(DEV_PROBES_PATH)

    texts = [p["text"] for p in eval_probes]
    logits = _run_offline_inference(texts, ckpt_dir)
    probs = softmax_with_temperature(logits, temperature)
    signals = compute_all_uncertainty_signals(logits, probs, temperature=temperature)
    signals["combo_avg_msp_margin"] = 0.5 * (
        signals["msp_uncertainty"] + signals["margin_uncertainty"]
    )

    records: list[dict[str, Any]] = []
    by_cat: dict[str, list[int]] = defaultdict(list)
    for i, probe in enumerate(eval_probes):
        order = np.argsort(-probs[i])
        pred_name = id2label[int(order[0])]
        top2_names = [id2label[int(order[0])], id2label[int(order[1])]]
        top3_names = [id2label[int(c)] for c in order[:3]]
        rec = {
            **probe,
            "predicted_intent": pred_name,
            "calibrated_conf": round(float(probs[i, order[0]]), 4),
            "top2_intents": top2_names,
            "top3_intents": top3_names,
            "signals": {k: round(float(v[i]), 4) for k, v in signals.items()},
        }
        if probe.get("expected_intent") is not None:
            rec["top1_correct"] = pred_name == probe["expected_intent"]
            rec["top3_hit"] = probe["expected_intent"] in top3_names
        if probe.get("expected_intents") is not None:
            exp_set = set(probe["expected_intents"])
            rec["multi_both_in_top2"] = exp_set.issubset(set(top2_names))
            rec["multi_both_in_top3"] = exp_set.issubset(set(top3_names))
        records.append(rec)
        by_cat[probe["category"]].append(i)

    category_stats: dict[str, dict[str, Any]] = {}
    for cat in VALID_CATEGORIES:
        idxs = by_cat[cat]
        cat_info: dict[str, Any] = {"count": len(idxs), "signals": {}}
        for skey, svec in signals.items():
            sub = svec[idxs]
            cat_info["signals"][skey] = {
                "mean": round(float(sub.mean()), 4),
                "std": round(float(sub.std(ddof=0)), 4),
                "median": round(float(np.median(sub)), 4),
            }
        if cat in ("in_scope_control", "informal_typo_abbrev"):
            cat_info["top1_accuracy"] = round(
                float(np.mean([records[i]["top1_correct"] for i in idxs])), 4
            )
            cat_info["top3_accuracy"] = round(
                float(np.mean([records[i]["top3_hit"] for i in idxs])), 4
            )
        if cat == "multi_intent":
            cat_info["both_in_top2_rate"] = round(
                float(np.mean([records[i]["multi_both_in_top2"] for i in idxs])), 4
            )
            cat_info["both_in_top3_rate"] = round(
                float(np.mean([records[i]["multi_both_in_top3"] for i in idxs])), 4
            )
        if cat in ("unrelated_request", "unsupported_banking"):
            cat_info["overconfident_ge_070"] = sum(
                1 for i in idxs if records[i]["calibrated_conf"] >= 0.70
            )
            cat_info["overconfident_ge_080"] = sum(
                1 for i in idxs if records[i]["calibrated_conf"] >= 0.80
            )
        category_stats[cat] = cat_info

    def _subset_task(pos_cats: tuple[str, ...], neg_cats: tuple[str, ...]) -> dict[str, Any]:
        idxs = [i for i, p in enumerate(eval_probes) if p["category"] in pos_cats + neg_cats]
        y = np.array([1 if eval_probes[i]["category"] in pos_cats else 0 for i in idxs])
        return {skey: compute_binary_oos_metrics(svec[idxs], y) for skey, svec in signals.items()}

    oos_table = {
        "unrelated_vs_control": _subset_task(("unrelated_request",), ("in_scope_control",)),
        "unsupported_vs_control": _subset_task(("unsupported_banking",), ("in_scope_control",)),
        "all_oos_vs_all_inscope": _subset_task(
            ("unrelated_request", "unsupported_banking"),
            ("in_scope_control", "informal_typo_abbrev"),
        ),
        "all_flagged_vs_control": _subset_task(
            ("unrelated_request", "unsupported_banking", "ambiguous_message", "multi_intent"),
            ("in_scope_control",),
        ),
    }

    # Representative failure cases: high-confidence OOS & misclassified typo/control probes.
    oos_failures = sorted(
        [r for r in records if r["category"] in ("unrelated_request", "unsupported_banking")],
        key=lambda r: -r["calibrated_conf"],
    )[:10]
    inscope_failures = [
        r
        for r in records
        if r["category"] in ("in_scope_control", "informal_typo_abbrev") and not r["top1_correct"]
    ]

    plots = _save_plots(out_dir=out_dir, category_stats=category_stats, oos_table=oos_table)
    (out_dir / "eval_probe_predictions.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
    summary = {
        "model": cal_params["selected_experiment_id"],
        "temperature_used": temperature,
        "source_note": (
            "All probes are independently authored synthetic examples, NOT real customer "
            "traffic. dev (24) and eval (90) files are strictly disjoint."
        ),
        "dev_probe_count": len(dev_probes),
        "eval_probe_count": len(eval_probes),
        "test_set_accessed": False,
        "category_stats": category_stats,
        "oos_detection_tasks": oos_table,
        "top_10_overconfident_oos_failures": oos_failures,
        "inscope_misclassifications": inscope_failures,
        "plots": plots,
    }
    (out_dir / "probe_eval_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"Phase 5B.2 complete | eval_probes={len(eval_probes)} | T={temperature:.4f}")
    for task, res in oos_table.items():
        line = " | ".join(f"{k}={v['auroc']:.3f}" for k, v in res.items())
        print(f"  {task:<26} AUROC: {line}")
    print(
        f"  Control acc={category_stats['in_scope_control']['top1_accuracy']:.3f} | "
        f"Typo acc={category_stats['informal_typo_abbrev']['top1_accuracy']:.3f} | "
        f"Multi both-in-top2={category_stats['multi_intent']['both_in_top2_rate']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
