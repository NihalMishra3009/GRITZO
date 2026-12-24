"""Post-hoc temperature scaling calibration for IntentFit (Phase 5A).

Extracts raw validation logits read-only from the selected ``EXP-005`` checkpoint,
evaluates temperature scaling via stratified 5-fold cross-fitting (optimizing NLL
with bounded 1D optimization), verifies exact ranking and accuracy preservation,
and saves the final calibration parameter separately from model weights.

Never accesses ``test.jsonl``, retrains weights, or modifies ``EXP-005`` artifacts.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Load workspace-specific E: storage paths BEFORE importing Hugging Face / torch.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from env_config import get_storage_paths, load_workspace_env  # noqa: E402
from error_analysis.calibration import (  # noqa: E402
    compute_brier_score,
    compute_ece_bins,
    compute_nll,
)
from training.data import (  # noqa: E402
    build_dataloaders,
    load_train_val_records,
    tokenize_records,
)
from training.metrics import compute_classification_metrics  # noqa: E402

DEFAULT_CONFIG = SCRIPT_DIR.parent / "configs" / "baseline_distilbert.json"
SELECTED_EXP = "exp005_e8_lr5e5"
SELECTED_EXP_ID = "EXP-005"
CALIBRATION_PARAM_PATH = SCRIPT_DIR.parent / "configs" / "calibration_exp005.json"


def softmax_with_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Compute numerically stable ``softmax(logits / T)`` in float64."""
    if temperature <= 0.0:
        raise ValueError(f"Temperature must be strictly positive, got {temperature}")
    scaled = logits.astype(np.float64) / float(temperature)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def fit_temperature_nll(
    logits: np.ndarray,
    y_true: np.ndarray,
    *,
    bounds: tuple[float, float] = (0.1, 10.0),
) -> float:
    """Find scalar temperature T > 0 minimizing validation negative log-likelihood."""
    from scipy.optimize import minimize_scalar

    if logits.ndim != 2 or len(logits) != len(y_true):
        raise ValueError("logits must be 2D and aligned with y_true.")

    def _objective(temp: float) -> float:
        probs = softmax_with_temperature(logits, temp)
        return compute_nll(probs, y_true)

    res = minimize_scalar(_objective, bounds=bounds, method="bounded")
    if not res.success:
        raise RuntimeError(f"Temperature optimization did not converge: {res.message}")
    return float(res.x)


def cross_fit_temperature(
    logits: np.ndarray,
    y_true: np.ndarray,
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Perform stratified K-fold cross-fitting to avoid in-sample calibration bias."""
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_probs = np.zeros_like(logits, dtype=np.float64)
    fold_temps: list[float] = []
    fold_details: list[dict[str, Any]] = []

    for fold_idx, (fit_idx, eval_idx) in enumerate(skf.split(logits, y_true), start=1):
        t_fold = fit_temperature_nll(logits[fit_idx], y_true[fit_idx])
        eval_probs = softmax_with_temperature(logits[eval_idx], t_fold)
        oof_probs[eval_idx] = eval_probs
        fold_temps.append(t_fold)

        raw_eval = softmax_with_temperature(logits[eval_idx], 1.0)
        fold_details.append(
            {
                "fold": fold_idx,
                "fit_rows": int(len(fit_idx)),
                "eval_rows": int(len(eval_idx)),
                "temperature": round(t_fold, 6),
                "raw_nll": round(compute_nll(raw_eval, y_true[eval_idx]), 6),
                "cal_nll": round(compute_nll(eval_probs, y_true[eval_idx]), 6),
            }
        )

    return {
        "oof_probs": oof_probs,
        "fold_temperatures": [round(t, 6) for t in fold_temps],
        "mean_temperature": round(float(np.mean(fold_temps)), 6),
        "std_temperature": round(float(np.std(fold_temps, ddof=0)), 6),
        "fold_details": fold_details,
    }


def verify_ranking_preserved(raw_probs: np.ndarray, cal_probs: np.ndarray) -> dict[str, Any]:
    """Verify temperature scaling preserves Top-1 predictions and full class rankings."""
    raw_top1 = np.argmax(raw_probs, axis=1)
    cal_top1 = np.argmax(cal_probs, axis=1)
    top1_matches = int((raw_top1 == cal_top1).sum())

    # Compare full ordering row-by-row; ties in identical logits are checked cleanly.
    raw_order = np.argsort(-raw_probs, axis=1, kind="mergesort")
    cal_order = np.argsort(-cal_probs, axis=1, kind="mergesort")
    full_rank_matches = int(np.all(raw_order == cal_order, axis=1).sum())

    if top1_matches != len(raw_probs):
        raise AssertionError(f"Top-1 prediction changed on {len(raw_probs) - top1_matches} row(s)!")
    return {
        "total_rows": int(len(raw_probs)),
        "top1_identical": top1_matches,
        "full_ranking_identical": full_rank_matches,
        "top1_preserved": True,
        "full_ranking_preserved": full_rank_matches == len(raw_probs),
    }


def summarize_prob_metrics(
    probs: np.ndarray, y_true: np.ndarray, label_names: list[str], *, n_bins: int = 15
) -> dict[str, Any]:
    y_pred = np.argmax(probs, axis=1)
    correct = y_pred == y_true
    confidences = probs[np.arange(len(y_true)), y_pred]
    agg, _, _ = compute_classification_metrics(y_true.tolist(), y_pred.tolist(), label_names)
    ece = compute_ece_bins(confidences, correct, n_bins=n_bins)

    return {
        "accuracy": agg["accuracy"],
        "macro_f1": agg["macro_f1"],
        "weighted_f1": agg["weighted_f1"],
        "num_errors": agg["num_errors"],
        "nll": round(compute_nll(probs, y_true), 6),
        "brier_score": round(compute_brier_score(probs, y_true), 6),
        "ece_15_bins": ece["ece"],
        "mce_15_bins": ece["mce"],
        "mean_signed_gap": ece["mean_signed_gap"],
        "mean_confidence": ece["mean_confidence"],
        "high_confidence_errors": {
            f"ge_{thr:.2f}": int(((~correct) & (confidences >= thr)).sum())
            for thr in (0.70, 0.80, 0.90)
        },
        "bins": ece["bins"],
    }


def _extract_val_logits(
    ckpt_dir: Path, val_rows: list[dict[str, Any]], config: dict[str, Any], cache_path: Path
) -> np.ndarray:
    """Extract raw FP32 logits read-only from the preserved EXP-005 checkpoint."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if cache_path.exists():
        cached = np.load(cache_path)
        if cached.shape == (len(val_rows), int(config["num_labels"])):
            return cached

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        ckpt_dir, local_files_only=True, use_kernels=False
    )
    model.to(device)
    model.eval()

    val_ds = tokenize_records(val_rows, tokenizer, max_length=int(config["max_length"]))
    _, val_loader = build_dataloaders(
        val_ds,
        val_ds,
        tokenizer,
        train_batch_size=int(config["eval_batch_size"]),
        eval_batch_size=int(config["eval_batch_size"]),
        num_workers=0,
        seed=int(config["seed"]),
    )
    amp_enabled = bool(config["fp16"]) and device.type == "cuda"
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for batch in val_loader:
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                logits = model(**inputs).logits
            chunks.append(logits.float().cpu().numpy())

    full_logits = np.vstack(chunks).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, full_logits)
    return full_logits


def save_calibration_plots(
    *,
    out_dir: Path,
    raw_summary: dict[str, Any],
    cal_summary: dict[str, Any],
    raw_probs: np.ndarray,
    cal_probs: np.ndarray,
    y_true: np.ndarray,
    t_mean: float,
) -> list[str]:
    """Generate reliability diagram and confidence histogram comparisons."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1. Reliability diagram: Raw vs Cross-Fitted Temperature Scaling.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    specs = [
        (
            axes[0],
            raw_summary,
            f"Raw {SELECTED_EXP_ID} (T=1.00)\n"
            f"ECE={raw_summary['ece_15_bins']:.4f} | NLL={raw_summary['nll']:.4f} | "
            f"Brier={raw_summary['brier_score']:.4f}",
            "#c53030",
        ),
        (
            axes[1],
            cal_summary,
            f"Calibrated OOF (mean T={t_mean:.3f})\n"
            f"ECE={cal_summary['ece_15_bins']:.4f} | NLL={cal_summary['nll']:.4f} | "
            f"Brier={cal_summary['brier_score']:.4f}",
            "#2f855a",
        ),
    ]
    for ax, summ, title, color in specs:
        bins = summ["bins"]
        centers = [(b["lower"] + b["upper"]) / 2.0 for b in bins]
        width = 1.0 / len(bins)
        accs = [b["accuracy"] if b["accuracy"] is not None else 0.0 for b in bins]
        confs = [b["mean_confidence"] if b["mean_confidence"] is not None else 0.0 for b in bins]
        cnts = [b["count"] for b in bins]
        ax.plot([0, 1], [0, 1], "--", color="#1a202c", label="Perfect calibration")
        ax.bar(
            centers,
            accs,
            width=width * 0.88,
            color="#2b6cb0",
            alpha=0.82,
            edgecolor="white",
            label="Observed accuracy",
        )
        for c, acc, conf, cnt in zip(centers, accs, confs, cnts, strict=True):
            if cnt > 0 and abs(conf - acc) > 0.01:
                ax.plot([c, c], [acc, conf], color=color, linewidth=2.0, alpha=0.85)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Confidence Bin")
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, 1.02)
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Observed Accuracy")
    fig.suptitle(f"Reliability Diagram Before vs After Temperature Scaling ({SELECTED_EXP_ID})")
    fig.tight_layout()
    p1 = out_dir / "reliability_raw_vs_calibrated.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1.name)

    # 2. Confidence distributions (correct vs incorrect) before and after scaling.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    bins = np.linspace(0.0, 1.0, 21)
    for ax, probs, title in [
        (axes[0], raw_probs, f"Raw {SELECTED_EXP_ID} (T=1.00)"),
        (axes[1], cal_probs, f"Calibrated OOF (mean T={t_mean:.3f})"),
    ]:
        pred = np.argmax(probs, axis=1)
        conf = probs[np.arange(len(y_true)), pred]
        corr = pred == y_true
        ax.hist(conf[corr], bins=bins, alpha=0.65, color="#2f855a", label="Correct", density=True)
        ax.hist(
            conf[~corr], bins=bins, alpha=0.65, color="#c53030", label="Incorrect", density=True
        )
        ax.axvline(0.80, color="#1a202c", linestyle=":", linewidth=1.2, label="0.80 ref")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Top-1 Softmax Probability")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Density")
    fig.suptitle("Top-1 Confidence Distributions — Correct vs Incorrect (Validation, n = 2,001)")
    fig.tight_layout()
    p2 = out_dir / "confidence_raw_vs_calibrated.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2.name)
    return saved


def main() -> int:
    load_workspace_env()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    base_cfg = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    paths = get_storage_paths()
    splits_dir = paths["INTENTFIT_DATA_DIR"] / base_cfg["splits_subdir"]
    ckpt_dir = paths["INTENTFIT_CHECKPOINTS_DIR"] / SELECTED_EXP / "best"
    out_dir = paths["INTENTFIT_OUTPUTS_DIR"] / "phase5a" / "calibration"
    out_dir.mkdir(parents=True, exist_ok=True)

    _, val_rows, id2label, _ = load_train_val_records(
        splits_dir,
        train_file=base_cfg["train_file"],
        val_file=base_cfg["val_file"],
        label_map_file=base_cfg["label_map_file"],
    )
    label_names = [id2label[i] for i in range(len(id2label))]
    y_true = np.array([int(r["label"]) for r in val_rows], dtype=int)

    logits = _extract_val_logits(ckpt_dir, val_rows, base_cfg, out_dir / "val_logits.npy")
    raw_probs = softmax_with_temperature(logits, 1.0)
    cv_out = cross_fit_temperature(logits, y_true, n_splits=5, seed=42)
    cal_oof_probs = cv_out["oof_probs"]

    t_final = fit_temperature_nll(logits, y_true)
    cal_full_probs = softmax_with_temperature(logits, t_final)

    rank_oof = verify_ranking_preserved(raw_probs, cal_oof_probs)
    rank_full = verify_ranking_preserved(raw_probs, cal_full_probs)

    raw_summary = summarize_prob_metrics(raw_probs, y_true, label_names)
    cal_oof_summary = summarize_prob_metrics(cal_oof_probs, y_true, label_names)
    cal_full_summary = summarize_prob_metrics(cal_full_probs, y_true, label_names)

    np.save(out_dir / "val_probs_calibrated_oof.npy", cal_oof_probs.astype(np.float32))
    plot_files = save_calibration_plots(
        out_dir=out_dir,
        raw_summary=raw_summary,
        cal_summary=cal_oof_summary,
        raw_probs=raw_probs,
        cal_probs=cal_oof_probs,
        y_true=y_true,
        t_mean=cv_out["mean_temperature"],
    )

    param_payload = {
        "selected_experiment_id": SELECTED_EXP_ID,
        "selected_experiment_name": SELECTED_EXP,
        "method": "post_hoc_temperature_scaling_nll",
        "fitting_protocol": "stratified_5_fold_cross_fitting_plus_full_val_fit",
        "seed": 42,
        "n_splits": 5,
        "temperature_final": round(t_final, 6),
        "cv_temperature_mean": cv_out["mean_temperature"],
        "cv_temperature_std": cv_out["std_temperature"],
        "cv_fold_temperatures": cv_out["fold_temperatures"],
        "test_set_accessed": False,
        "model_weights_modified": False,
    }
    CALIBRATION_PARAM_PATH.write_text(
        json.dumps(param_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    full_report = {
        "params": param_payload,
        "cv_fold_details": cv_out["fold_details"],
        "ranking_check_oof": rank_oof,
        "ranking_check_full": rank_full,
        "raw_metrics": {k: v for k, v in raw_summary.items() if k != "bins"},
        "calibrated_oof_metrics": {k: v for k, v in cal_oof_summary.items() if k != "bins"},
        "calibrated_full_fit_metrics": {k: v for k, v in cal_full_summary.items() if k != "bins"},
        "plots": plot_files,
    }
    (out_dir / "calibration_summary.json").write_text(
        json.dumps(full_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(
        f"Phase 5A calibration complete | T_cv={cv_out['mean_temperature']:.4f} "
        f"(+/- {cv_out['std_temperature']:.4f}) | T_final={t_final:.4f}"
    )
    print(
        f"  RAW : Acc={raw_summary['accuracy']:.4f} | MF1={raw_summary['macro_f1']:.4f} | "
        f"ECE={raw_summary['ece_15_bins']:.4f} | NLL={raw_summary['nll']:.4f} | "
        f"Brier={raw_summary['brier_score']:.4f} | "
        f"Err>=0.80={raw_summary['high_confidence_errors']['ge_0.80']}"
    )
    print(
        f"  OOF : Acc={cal_oof_summary['accuracy']:.4f} | MF1={cal_oof_summary['macro_f1']:.4f} | "
        f"ECE={cal_oof_summary['ece_15_bins']:.4f} | NLL={cal_oof_summary['nll']:.4f} | "
        f"Brier={cal_oof_summary['brier_score']:.4f} | "
        f"Err>=0.80={cal_oof_summary['high_confidence_errors']['ge_0.80']}"
    )
    print(f"  Ranking preserved (OOF):  {rank_oof}")
    print(f"  Saved params: {CALIBRATION_PARAM_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
