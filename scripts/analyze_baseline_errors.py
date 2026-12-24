"""Phase 3 baseline error, calibration, and routing analysis entrypoint.

Reads ONLY the preserved Phase 2 checkpoint (read-only), ``data/splits/train.jsonl``,
``data/splits/val.jsonl``, and Phase 2 validation outputs. Never accesses ``test.jsonl``,
modifies model weights, or runs fine-tuning.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

# Load workspace-specific E: storage paths BEFORE importing Hugging Face / torch.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from env_config import get_storage_paths, load_workspace_env  # noqa: E402
from error_analysis import (  # noqa: E402
    analyze_zero_f1_classes,
    build_train_reference_stats,
    categorize_errors,
    compute_brier_score,
    compute_ece_bins,
    compute_margins,
    compute_nll,
    compute_risk_coverage,
    evaluate_thresholds,
    save_error_analysis_plots,
    summarize_confidence_distributions,
)
from training import (  # noqa: E402
    build_dataloaders,
    compute_classification_metrics,
    load_train_val_records,
    tokenize_records,
)

DEFAULT_CONFIG = SCRIPT_DIR.parent / "configs" / "baseline_distilbert.json"
DEFAULT_THRESHOLDS = [0.0, 0.25, 0.35, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]


def _extract_val_probabilities(
    checkpoint_dir: Path,
    val_rows: list[dict[str, Any]],
    config: dict[str, Any],
    cache_path: Path,
) -> Any:
    """Run one read-only offline forward pass to obtain exact 77-class probabilities."""
    import numpy as np
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if cache_path.exists():
        cached = np.load(cache_path)
        if cached.shape == (len(val_rows), int(config["num_labels"])):
            return cached

    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Baseline checkpoint not found: {checkpoint_dir}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint_dir, local_files_only=True, use_kernels=False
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
        num_workers=int(config["dataloader_num_workers"]),
        seed=int(config["seed"]),
    )

    amp_enabled = bool(config["fp16"]) and device.type == "cuda"
    chunks: list[Any] = []
    with torch.no_grad():
        for batch in val_loader:
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                logits = model(**inputs).logits
                probs = torch.softmax(logits.float(), dim=-1)
            chunks.append(probs.cpu().numpy())

    full_probs = np.vstack(chunks).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, full_probs)
    return full_probs


def run_error_analysis() -> dict[str, Any]:
    """Execute Phase 3 error, calibration, and threshold-routing analysis."""
    load_workspace_env()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    import numpy as np

    config = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    paths = get_storage_paths()
    splits_dir = paths["INTENTFIT_DATA_DIR"] / config["splits_subdir"]
    ckpt_dir = paths["INTENTFIT_CHECKPOINTS_DIR"] / config["experiment_name"] / "best"
    p2_dir = paths["INTENTFIT_OUTPUTS_DIR"] / "phase2" / config["experiment_name"]
    out_dir = paths["INTENTFIT_OUTPUTS_DIR"] / "phase3" / "error_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows, val_rows, id2label, _ = load_train_val_records(
        splits_dir,
        train_file=config["train_file"],
        val_file=config["val_file"],
        label_map_file=config["label_map_file"],
    )
    label_names = [id2label[i] for i in range(len(id2label))]

    # Exact full 77-class probability matrix from preserved checkpoint (read-only).
    probs = _extract_val_probabilities(ckpt_dir, val_rows, config, out_dir / "val_probs.npy")
    y_true = np.array([int(r["label"]) for r in val_rows], dtype=int)
    y_pred = np.argmax(probs, axis=1)
    correct = y_pred == y_true

    # Cross-check exact reproducibility against Phase 2 saved summary.
    agg, per_intent, _ = compute_classification_metrics(
        y_true.tolist(), y_pred.tolist(), label_names
    )
    p2_summary = json.loads((p2_dir / "metrics_summary.json").read_text(encoding="utf-8"))
    if agg["num_errors"] != p2_summary["best_val_metrics"]["num_errors"]:
        raise RuntimeError(
            f"Probability extraction mismatch: {agg['num_errors']} errors vs "
            f"{p2_summary['best_val_metrics']['num_errors']} in Phase 2 summary."
        )

    # Exact calibration, margin, risk-coverage, and routing thresholds.
    margins_out = compute_margins(probs)
    confidences = margins_out["top1"]
    margins = margins_out["margin"]
    nll = compute_nll(probs, y_true)
    brier = compute_brier_score(probs, y_true)
    ece_result = compute_ece_bins(confidences, correct, n_bins=15)
    risk_cov = compute_risk_coverage(confidences, correct)
    threshold_rows = evaluate_thresholds(confidences, correct, DEFAULT_THRESHOLDS)
    conf_dist = summarize_confidence_distributions(confidences, margins, correct)

    # Training-only reference stats (strictly train.jsonl, zero val leakage).
    ref_stats = build_train_reference_stats(train_rows, label_names)
    error_records, error_summary = categorize_errors(val_rows, probs, id2label, ref_stats)
    zero_f1_details = analyze_zero_f1_classes(val_rows, probs, id2label, per_intent, ref_stats)

    # Save annotated error records & zero-F1 deep dive.
    err_path = out_dir / "error_records.jsonl"
    with err_path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in error_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    zf1_path = out_dir / "zero_f1_deep_dive.json"
    zf1_path.write_text(
        json.dumps(zero_f1_details, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    plot_files = save_error_analysis_plots(
        out_dir=out_dir,
        confidences=confidences,
        margins=margins,
        correct=correct,
        ece_result=ece_result,
        nll=nll,
        brier=brier,
        risk_cov=risk_cov,
        threshold_rows=threshold_rows,
        error_summary=error_summary,
        per_intent_metrics=per_intent,
        train_class_counts=ref_stats["train_class_counts"],
    )

    # Save summary JSON without huge raw numpy arrays.
    summary = {
        "baseline_experiment": config["experiment_name"],
        "val_rows": len(val_rows),
        "test_set_accessed": False,
        "train_reference_rows": ref_stats["train_row_count"],
        "train_tail_threshold_p20": ref_stats["tail_threshold_p20"],
        "verified_val_metrics": agg,
        "calibration": {
            "nll": round(nll, 6),
            "brier_score_multiclass": round(brier, 6),
            "ece_15_bins": ece_result["ece"],
            "mce_15_bins": ece_result["mce"],
            "mean_signed_gap": ece_result["mean_signed_gap"],
            "mean_confidence": ece_result["mean_confidence"],
            "overall_accuracy": ece_result["overall_accuracy"],
            "bins": ece_result["bins"],
        },
        "confidence_and_margin_distributions": conf_dist,
        "risk_coverage": {
            "aurc": risk_cov["aurc"],
            "overall_risk": risk_cov["overall_risk"],
            "sampled_points": risk_cov["sampled_points"],
        },
        "threshold_table": threshold_rows,
        "error_categorization": error_summary,
        "zero_f1_classes": list(zero_f1_details.keys()),
        "artifacts": {
            "val_probs_npy": "val_probs.npy",
            "error_records": err_path.name,
            "zero_f1_deep_dive": zf1_path.name,
            "plots": plot_files,
        },
    }
    summary_path = out_dir / "error_analysis_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(
        f"Phase 3 error analysis complete | errors={agg['num_errors']}/{len(val_rows)} | "
        f"ECE={ece_result['ece']:.4f} | Brier={brier:.4f} | NLL={nll:.4f} | "
        f"AURC={risk_cov['aurc']:.4f}"
    )
    print(f"Summary saved: {summary_path}")
    print(f"Zero-F1 dump:  {zf1_path}")
    print(f"Plots saved:   {', '.join(plot_files)}")
    return summary


if __name__ == "__main__":
    run_error_analysis()
