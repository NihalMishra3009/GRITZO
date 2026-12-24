"""Sequential configuration-driven Phase 4 experiment runner for IntentFit.

Preserves EXP-001 (Phase 2 baseline) read-only and initializes every new
experiment independently from the cached pretrained ``distilbert-base-uncased``
checkpoint. Supports early stopping, failure recovery, ``--resume``, and
persistent experiment history under ``outputs/phase4/`` (on E:, gitignored).

Never accesses the official ``test.jsonl`` split.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import traceback
from collections import Counter
from pathlib import Path
from typing import Any

# Load workspace-specific E: storage paths BEFORE importing Hugging Face / torch.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from env_config import get_storage_paths, load_workspace_env  # noqa: E402
from training import (  # noqa: E402
    build_dataloaders,
    evaluate_model,
    load_train_val_records,
    save_predictions,
    seed_everything,
    tokenize_records,
    top_confusion_pairs,
    train_baseline,
)
from training.comparison_plots import save_experiment_comparison_plots  # noqa: E402
from training.experiments import (  # noqa: E402
    compute_dampened_class_weights,
    compute_full_evaluation_summary,
    should_run_class_weighting,
    sort_leaderboard,
)

DEFAULT_MATRIX = SCRIPT_DIR.parent / "configs" / "phase4_experiments.json"


def _load_offline_base(
    model_id: str, id2label: dict[int, str], label2id: dict[str, int]
) -> tuple[Any, Any]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        num_labels=len(id2label),
        id2label=id2label,
        label2id=label2id,
        local_files_only=True,
        use_kernels=False,
    )
    return tokenizer, model


def _load_history(history_path: Path) -> list[dict[str, Any]]:
    if not history_path.exists():
        return []
    return json.loads(history_path.read_text(encoding="utf-8"))


def _save_history(history_path: Path, entries: list[dict[str, Any]]) -> None:
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n", "utf-8")


def _upsert_entry(entries: list[dict[str, Any]], new_entry: dict[str, Any]) -> list[dict[str, Any]]:
    filtered = [e for e in entries if e["exp_id"] != new_entry["exp_id"]]
    filtered.append(new_entry)
    return sorted(filtered, key=lambda e: e["exp_id"])


def _load_preserved_baseline(
    paths: dict[str, Path],
    y_true: Any,
) -> tuple[dict[str, Any], Any, Any]:
    """Ingest preserved EXP-001 metrics/probs/cm read-only without modifying them."""
    import numpy as np

    p2_dir = paths["INTENTFIT_OUTPUTS_DIR"] / "phase2" / "baseline_distilbert"
    p3_dir = paths["INTENTFIT_OUTPUTS_DIR"] / "phase3" / "error_analysis"

    p2_summary = json.loads((p2_dir / "metrics_summary.json").read_text(encoding="utf-8"))
    per_intent = json.loads((p2_dir / "per_intent_metrics.json").read_text(encoding="utf-8"))
    cm = np.load(p2_dir / "confusion_matrix.npy")
    probs = np.load(p3_dir / "val_probs.npy")

    full_metrics = compute_full_evaluation_summary(
        probs, y_true, per_intent, p2_summary["best_val_metrics"]
    )
    entry = {
        "exp_id": "EXP-001",
        "experiment_name": p2_summary["config"]["experiment_name"],
        "status": "completed",
        "preserved_baseline": True,
        "hypothesis": "Initial standard supervised DistilBERT baseline (Phase 2).",
        "config": p2_summary["config"],
        "class_weights_used": False,
        "epochs_completed": len(p2_summary["history"]),
        "stopped_early": False,
        "best_epoch": p2_summary["best_epoch"],
        "best_val_loss": p2_summary["best_val_loss"],
        "total_duration_sec": p2_summary["total_duration_sec"],
        "peak_vram_mib": p2_summary["peak_vram_mib"],
        "checkpoint_dir": p2_summary["best_checkpoint_dir"],
        "metrics": full_metrics,
        "history": p2_summary["history"],
        "per_intent": per_intent,
        "top_10_confusion_pairs": p2_summary["top_25_confusion_pairs"][:10],
    }
    return entry, probs, cm


def _run_single_experiment(
    *,
    exp_spec: dict[str, Any],
    base_cfg: dict[str, Any],
    early_stopping_patience: int,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    id2label: dict[int, str],
    label2id: dict[str, int],
    label_names: list[str],
    paths: dict[str, Path],
    device: Any,
    class_weight_alpha: float = 0.25,
) -> dict[str, Any]:
    """Run one independent experiment from pretrained base weights and persist artifacts."""
    import numpy as np
    import torch

    cfg = dict(base_cfg)
    cfg["experiment_name"] = exp_spec["experiment_name"]
    cfg["epochs"] = int(exp_spec["epochs"])
    cfg["learning_rate"] = float(exp_spec["learning_rate"])
    cfg["early_stopping_patience"] = early_stopping_patience
    cfg["use_class_weights"] = bool(exp_spec.get("use_class_weights", False))

    exp_out_dir = paths["INTENTFIT_OUTPUTS_DIR"] / "phase4" / exp_spec["experiment_name"]
    exp_out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = paths["INTENTFIT_CHECKPOINTS_DIR"] / exp_spec["experiment_name"]

    class_weights = None
    cw_summary = None
    if cfg["use_class_weights"]:
        class_weights = compute_dampened_class_weights(
            train_rows, len(id2label), alpha=class_weight_alpha
        )
        cw_summary = {
            "alpha": class_weight_alpha,
            "min_weight": min(class_weights),
            "max_weight": max(class_weights),
            "ratio_max_min": round(max(class_weights) / min(class_weights), 3),
        }
        cfg["class_weight_summary"] = cw_summary

    seed_everything(int(cfg["seed"]))
    tokenizer, model = _load_offline_base(cfg["model_id"], id2label, label2id)
    train_ds = tokenize_records(train_rows, tokenizer, max_length=int(cfg["max_length"]))
    val_ds = tokenize_records(val_rows, tokenizer, max_length=int(cfg["max_length"]))
    train_loader, val_loader = build_dataloaders(
        train_ds,
        val_ds,
        tokenizer,
        train_batch_size=int(cfg["train_batch_size"]),
        eval_batch_size=int(cfg["eval_batch_size"]),
        num_workers=int(cfg["dataloader_num_workers"]),
        seed=int(cfg["seed"]),
    )

    print(
        f"\n================ {exp_spec['exp_id']} ({cfg['experiment_name']}) ================\n"
        f"epochs={cfg['epochs']} | lr={cfg['learning_rate']} | "
        f"class_weights={cfg['use_class_weights']} | patience={early_stopping_patience}"
    )
    result = train_baseline(
        model=model,
        tokenizer=tokenizer,
        train_loader=train_loader,
        val_loader=val_loader,
        label_names=label_names,
        config=cfg,
        checkpoint_root=ckpt_root,
        disk_path=paths["INTENTFIT_OUTPUTS_DIR"],
        device=device,
        save_checkpoints=True,
        class_weights=class_weights,
        early_stopping_patience=early_stopping_patience,
        return_probs=True,
    )

    best_eval = result["best_eval"]
    probs = best_eval["probs"]
    cm = best_eval["confusion_matrix"]
    y_true = np.array([int(r["label"]) for r in val_rows], dtype=int)

    np.save(exp_out_dir / "val_probs.npy", probs)
    np.save(exp_out_dir / "confusion_matrix.npy", cm)
    save_predictions(
        exp_out_dir / "val_predictions.jsonl",
        val_rows,
        best_eval["y_pred"],
        best_eval["confidences"],
        best_eval["top3_indices"],
        best_eval["top3_probs"],
        id2label,
    )

    full_metrics = compute_full_evaluation_summary(
        probs, y_true, best_eval["per_intent"], best_eval["metrics"]
    )
    entry = {
        "exp_id": exp_spec["exp_id"],
        "experiment_name": cfg["experiment_name"],
        "status": "completed",
        "preserved_baseline": False,
        "hypothesis": exp_spec.get("hypothesis", ""),
        "config": cfg,
        "class_weights_used": cfg["use_class_weights"],
        "class_weight_summary": cw_summary,
        "epochs_completed": result["epochs_completed"],
        "stopped_early": result["stopped_early"],
        "best_epoch": result["best_epoch"],
        "best_val_loss": best_eval["val_loss"],
        "total_duration_sec": result["total_duration_sec"],
        "peak_vram_mib": result["peak_vram_mib"],
        "checkpoint_dir": result["best_checkpoint_dir"],
        "metrics": full_metrics,
        "history": result["history"],
        "per_intent": best_eval["per_intent"],
        "top_10_confusion_pairs": top_confusion_pairs(cm, label_names, top_k=10),
    }
    (exp_out_dir / "metrics_summary.json").write_text(
        json.dumps(entry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Free GPU and CPU references cleanly before next sequential experiment.
    del model, tokenizer, train_loader, val_loader, train_ds, val_ds, result, best_eval
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return entry


def _write_leaderboard(out_root: Path, ranked: list[dict[str, Any]]) -> None:
    rows = []
    for rank, e in enumerate(ranked, start=1):
        m = e["metrics"]
        rows.append(
            {
                "rank": rank,
                "exp_id": e["exp_id"],
                "experiment_name": e["experiment_name"],
                "epochs": e["config"]["epochs"],
                "epochs_completed": e["epochs_completed"],
                "stopped_early": e["stopped_early"],
                "lr": e["config"]["learning_rate"],
                "class_weights": e["class_weights_used"],
                "best_epoch": e["best_epoch"],
                "val_loss": e["best_val_loss"],
                "accuracy": m["accuracy"],
                "macro_f1": m["macro_f1"],
                "weighted_f1": m["weighted_f1"],
                "macro_precision": m["macro_precision"],
                "macro_recall": m["macro_recall"],
                "top3_accuracy": m["top3_accuracy"],
                "num_errors": m["num_errors"],
                "zero_f1_count": m["zero_f1_count"],
                "ece_15_bins": m["ece_15_bins"],
                "nll": m["nll"],
                "brier_score": m["brier_score"],
                "aurc": m["aurc"],
                "high_conf_err_ge_070": m["high_confidence_errors"]["ge_0.70"],
                "high_conf_err_ge_080": m["high_confidence_errors"]["ge_0.80"],
                "duration_sec": e["total_duration_sec"],
                "peak_vram_mib": e["peak_vram_mib"],
            }
        )
    (out_root / "leaderboard.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if rows:
        with (out_root / "leaderboard.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


def _verify_selected_checkpoint(
    entry: dict[str, Any],
    val_rows: list[dict[str, Any]],
    label_names: list[str],
    device: Any,
) -> dict[str, Any]:
    """Reload the winning checkpoint offline and confirm validation metrics match."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    ckpt_dir = Path(entry["checkpoint_dir"])
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        ckpt_dir, local_files_only=True, use_kernels=False
    )
    model.to(device)
    val_ds = tokenize_records(val_rows, tokenizer, max_length=int(entry["config"]["max_length"]))
    _, val_loader = build_dataloaders(
        val_ds,
        val_ds,
        tokenizer,
        train_batch_size=int(entry["config"]["eval_batch_size"]),
        eval_batch_size=int(entry["config"]["eval_batch_size"]),
        num_workers=0,
        seed=int(entry["config"]["seed"]),
    )
    eval_out = evaluate_model(
        model, val_loader, device, label_names, use_fp16=bool(entry["config"]["fp16"])
    )
    return {
        "exp_id": entry["exp_id"],
        "val_loss": eval_out["val_loss"],
        "metrics": eval_out["metrics"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--resume", action="store_true", help="Skip completed experiments.")
    parser.add_argument("--skip-exp006", action="store_true", help="Do not run EXP-006.")
    parser.add_argument("--only", nargs="*", default=None, help="Run specific exp_ids only.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_workspace_env()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    import numpy as np
    import torch

    matrix = json.loads(args.matrix.read_text(encoding="utf-8"))
    base_cfg_path = SCRIPT_DIR.parent / matrix["baseline_config"]
    base_cfg = json.loads(base_cfg_path.read_text(encoding="utf-8"))
    patience = int(matrix["early_stopping_patience"])

    paths = get_storage_paths()
    splits_dir = paths["INTENTFIT_DATA_DIR"] / base_cfg["splits_subdir"]
    out_root = paths["INTENTFIT_OUTPUTS_DIR"] / "phase4"
    out_root.mkdir(parents=True, exist_ok=True)
    history_path = out_root / "experiment_history.json"

    train_rows, val_rows, id2label, label2id = load_train_val_records(
        splits_dir,
        train_file=base_cfg["train_file"],
        val_file=base_cfg["val_file"],
        label_map_file=base_cfg["label_map_file"],
    )
    label_names = [id2label[i] for i in range(len(id2label))]
    y_true = np.array([int(r["label"]) for r in val_rows], dtype=int)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    entries = _load_history(history_path) if args.resume else []
    baseline_entry, base_probs, base_cm = _load_preserved_baseline(paths, y_true)
    entries = _upsert_entry(entries, baseline_entry)
    _save_history(history_path, entries)

    completed_ids = {e["exp_id"] for e in entries if e.get("status") == "completed"}
    exp_specs = matrix["experiments"]
    if args.only:
        exp_specs = [s for s in exp_specs if s["exp_id"] in set(args.only)]

    for spec in exp_specs:
        eid = spec["exp_id"]
        if args.resume and eid in completed_ids:
            print(f"[SKIP] {eid} already completed in experiment_history.json")
            continue
        try:
            entry = _run_single_experiment(
                exp_spec=spec,
                base_cfg=base_cfg,
                early_stopping_patience=patience,
                train_rows=train_rows,
                val_rows=val_rows,
                id2label=id2label,
                label2id=label2id,
                label_names=label_names,
                paths=paths,
                device=device,
            )
            entries = _upsert_entry(entries, entry)
            _save_history(history_path, entries)
        except Exception as exc:
            fail_entry = {
                "exp_id": eid,
                "experiment_name": spec["experiment_name"],
                "status": "failed",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
            entries = _upsert_entry(entries, fail_entry)
            _save_history(history_path, entries)
            print(f"[FAILED] {eid}: {exc}")

    # Evaluate EXP-006 conditional trigger using EXP-002..EXP-005 best completed run.
    exp006_meta: dict[str, Any] = {"ran": False, "reason": "skipped by flag"}
    if not args.skip_exp006 and (args.only is None or "EXP-006" in set(args.only)):
        candidates = [
            e for e in sort_leaderboard(entries) if e["exp_id"] not in {"EXP-001", "EXP-006"}
        ]
        if candidates:
            top = candidates[0]
            trig = matrix["minority_trigger"]
            should_run, reason = should_run_class_weighting(
                top,
                train_rows,
                tail_percentile=int(trig["tail_percentile"]),
                min_tail_f1_target=float(trig["min_tail_f1_target"]),
                max_macro_acc_gap=float(trig["max_macro_acc_gap"]),
            )
            exp006_meta = {"triggered": should_run, "reason": reason, "base_exp": top["exp_id"]}
            print(f"\n[EXP-006 CHECK] triggered={should_run} | {reason}")

            if should_run and not (
                args.resume
                and any(e["exp_id"] == "EXP-006" and e["status"] == "completed" for e in entries)
            ):
                spec6 = {
                    "exp_id": "EXP-006",
                    "experiment_name": "exp006_best_dampened_cw",
                    "epochs": top["config"]["epochs"],
                    "learning_rate": top["config"]["learning_rate"],
                    "use_class_weights": True,
                    "hypothesis": (
                        f"Add mild dampened class weighting (alpha="
                        f"{matrix['exp006_class_weight_alpha']}) to {top['exp_id']} "
                        f"because: {reason}"
                    ),
                }
                entry6 = _run_single_experiment(
                    exp_spec=spec6,
                    base_cfg=base_cfg,
                    early_stopping_patience=patience,
                    train_rows=train_rows,
                    val_rows=val_rows,
                    id2label=id2label,
                    label2id=label2id,
                    label_names=label_names,
                    paths=paths,
                    device=device,
                    class_weight_alpha=float(matrix["exp006_class_weight_alpha"]),
                )
                entries = _upsert_entry(entries, entry6)
                _save_history(history_path, entries)
                exp006_meta["ran"] = True

    (out_root / "exp006_decision.json").write_text(
        json.dumps(exp006_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    ranked = sort_leaderboard(entries)
    _write_leaderboard(out_root, ranked)
    best_entry = ranked[0]

    # Collect probabilities and confusion matrices for comparative visualizations.
    probs_by_exp: dict[str, Any] = {"EXP-001": base_probs}
    for e in entries:
        if e.get("status") != "completed" or e["exp_id"] == "EXP-001":
            continue
        p_path = out_root / e["experiment_name"] / "val_probs.npy"
        if p_path.exists():
            probs_by_exp[e["exp_id"]] = np.load(p_path)

    best_cm = (
        base_cm
        if best_entry["exp_id"] == "EXP-001"
        else np.load(out_root / best_entry["experiment_name"] / "confusion_matrix.npy")
    )
    train_counts = dict(Counter(r["label_name"] for r in train_rows))
    plot_files = save_experiment_comparison_plots(
        out_dir=out_root / "plots",
        entries=[e for e in entries if e.get("status") == "completed"],
        baseline_entry=baseline_entry,
        best_entry=best_entry,
        probs_by_exp=probs_by_exp,
        cm_baseline=base_cm,
        cm_best=best_cm,
        y_true=y_true,
        label_names=label_names,
        train_class_counts=train_counts,
    )

    verified = _verify_selected_checkpoint(best_entry, val_rows, label_names, device)
    (out_root / "selected_model_verification.json").write_text(
        json.dumps(verified, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print("\n================ PHASE 4 LEADERBOARD ================")
    for rank, e in enumerate(ranked, start=1):
        m = e["metrics"]
        print(
            f"  #{rank} {e['exp_id']:<7} | Macro-F1={m['macro_f1']:.4f} | "
            f"Acc={m['accuracy']:.4f} | W-F1={m['weighted_f1']:.4f} | "
            f"loss={e['best_val_loss']:.4f} | ECE={m['ece_15_bins']:.4f} | "
            f"zeroF1={m['zero_f1_count']} | ep={e['best_epoch']}/{e['epochs_completed']} "
            f"| {e['total_duration_sec']:.0f}s"
        )
    print(f"Selected: {best_entry['exp_id']} ({best_entry['experiment_name']})")
    print(f"Offline reload check: val_loss={verified['val_loss']}, metrics={verified['metrics']}")
    print(f"Plots saved: {', '.join(plot_files)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
