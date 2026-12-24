"""Phase 2 baseline training entrypoint for IntentFit (DistilBERT on BANKING77).

Reuses the verified offline cache on E: and existing train/val splits under
``data/splits/``. The official ``test.jsonl`` split is NEVER accessed.

Usage:
    python scripts/train_baseline.py --smoke-test
    python scripts/train_baseline.py
    python scripts/train_baseline.py --verify-checkpoint
"""

from __future__ import annotations

import argparse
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
from training import (  # noqa: E402
    build_dataloaders,
    evaluate_model,
    load_train_val_records,
    save_predictions,
    save_training_plots,
    seed_everything,
    snapshot_resources,
    tokenize_records,
    top_confusion_pairs,
    train_baseline,
)

DEFAULT_CONFIG = SCRIPT_DIR.parent / "configs" / "baseline_distilbert.json"


def _load_offline_base(
    model_id: str, id2label: dict[int, str], label2id: dict[str, int]
) -> tuple[Any, Any]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_id,
            num_labels=len(id2label),
            id2label=id2label,
            label2id=label2id,
            local_files_only=True,
            # Disable remote Hub kernel downloads (e.g. kernels-community/activation) offline.
            use_kernels=False,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load cached base model/tokenizer '{model_id}' offline. "
            "Run 'python scripts/fetch_base_resources.py' first."
        ) from exc
    return tokenizer, model


def _verify_saved_checkpoint(
    checkpoint_dir: Path,
    val_rows: list[dict[str, Any]],
    label_names: list[str],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Reload the saved best checkpoint offline and re-evaluate on val.jsonl."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint_dir, local_files_only=True, use_kernels=False
    )
    model.to(device)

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
    res = evaluate_model(model, val_loader, device, label_names, use_fp16=bool(config["fp16"]))
    return {"val_loss": res["val_loss"], "val_metrics": res["metrics"]}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a brief 2-step GPU FP16 smoke test without saving checkpoints/outputs.",
    )
    parser.add_argument(
        "--verify-checkpoint",
        action="store_true",
        help="Reload the saved best checkpoint offline and confirm validation metrics.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_workspace_env()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    import numpy as np
    import torch

    config = json.loads(args.config.read_text(encoding="utf-8"))
    paths = get_storage_paths()
    splits_dir = paths["INTENTFIT_DATA_DIR"] / config["splits_subdir"]
    ckpt_root = paths["INTENTFIT_CHECKPOINTS_DIR"] / config["experiment_name"]
    out_dir = paths["INTENTFIT_OUTPUTS_DIR"] / "phase2" / config["experiment_name"]

    train_rows, val_rows, id2label, label2id = load_train_val_records(
        splits_dir,
        train_file=config["train_file"],
        val_file=config["val_file"],
        label_map_file=config["label_map_file"],
    )
    label_names = [id2label[i] for i in range(len(id2label))]

    if args.verify_checkpoint:
        best_dir = ckpt_root / "best"
        verified = _verify_saved_checkpoint(best_dir, val_rows, label_names, config)
        print("Checkpoint offline reload verification PASSED.")
        print(json.dumps(verified, indent=2))
        return 0

    seed_everything(int(config["seed"]))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    init_snap = snapshot_resources(paths["INTENTFIT_OUTPUTS_DIR"], device)
    print(f"Device: {device} | FP16: {bool(config['fp16']) and device.type == 'cuda'}")
    print(
        f"Initial resources | RAM_free={init_snap.ram_available_gib:.2f}GiB | "
        f"Disk_free={init_snap.disk_free_gib:.2f}GiB | "
        f"VRAM_alloc={init_snap.vram_allocated_mib:.0f}MiB"
    )

    tokenizer, model = _load_offline_base(config["model_id"], id2label, label2id)
    if args.smoke_test:
        # Small subset to validate GPU FP16 forward/backward/eval end-to-end quickly.
        smoke_cfg = dict(config)
        smoke_cfg["epochs"] = 1
        smoke_cfg["log_every_steps"] = 1
        train_ds = tokenize_records(
            train_rows[:64], tokenizer, max_length=int(config["max_length"])
        )
        val_ds = tokenize_records(val_rows[:64], tokenizer, max_length=int(config["max_length"]))
        train_loader, val_loader = build_dataloaders(
            train_ds,
            val_ds,
            tokenizer,
            train_batch_size=int(config["train_batch_size"]),
            eval_batch_size=int(config["eval_batch_size"]),
            num_workers=int(config["dataloader_num_workers"]),
            seed=int(config["seed"]),
        )
        print("=== Running GPU Smoke Test (64 train / 64 val, 2 steps, no checkpoint saved) ===")
        result = train_baseline(
            model=model,
            tokenizer=tokenizer,
            train_loader=train_loader,
            val_loader=val_loader,
            label_names=label_names,
            config=smoke_cfg,
            checkpoint_root=ckpt_root,
            disk_path=paths["INTENTFIT_OUTPUTS_DIR"],
            device=device,
            save_checkpoints=False,
            max_steps=2,
        )
        print(
            f"SMOKE TEST PASSED | duration={result['total_duration_sec']:.2f}s | "
            f"peak_VRAM={result['peak_vram_mib']:.1f}MiB"
        )
        return 0

    train_ds = tokenize_records(train_rows, tokenizer, max_length=int(config["max_length"]))
    val_ds = tokenize_records(val_rows, tokenizer, max_length=int(config["max_length"]))
    train_loader, val_loader = build_dataloaders(
        train_ds,
        val_ds,
        tokenizer,
        train_batch_size=int(config["train_batch_size"]),
        eval_batch_size=int(config["eval_batch_size"]),
        num_workers=int(config["dataloader_num_workers"]),
        seed=int(config["seed"]),
    )

    print(
        f"=== Starting Baseline Training: {len(train_rows)} train / {len(val_rows)} val | "
        f"{config['epochs']} epochs | bs={config['train_batch_size']} | "
        f"lr={config['learning_rate']} | max_len={config['max_length']} ==="
    )
    result = train_baseline(
        model=model,
        tokenizer=tokenizer,
        train_loader=train_loader,
        val_loader=val_loader,
        label_names=label_names,
        config=config,
        checkpoint_root=ckpt_root,
        disk_path=paths["INTENTFIT_OUTPUTS_DIR"],
        device=device,
        save_checkpoints=True,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    best_eval = result["best_eval"]
    cm = best_eval["confusion_matrix"]
    np.save(out_dir / "confusion_matrix.npy", cm)

    preds_path = out_dir / "val_predictions.jsonl"
    save_predictions(
        preds_path,
        val_rows,
        best_eval["y_pred"],
        best_eval["confidences"],
        best_eval["top3_indices"],
        best_eval["top3_probs"],
        id2label,
    )

    plot_files = save_training_plots(
        out_dir=out_dir,
        history=result["history"],
        confusion_matrix=cm,
        label_names=label_names,
    )

    confused_pairs = top_confusion_pairs(cm, label_names, top_k=25)
    sorted_intents = sorted(best_eval["per_intent"], key=lambda item: (item["f1"], item["support"]))
    summary = {
        "config": config,
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "fp16_enabled": result["fp16_enabled"],
        "total_duration_sec": result["total_duration_sec"],
        "global_steps": result["global_steps"],
        "peak_vram_mib": result["peak_vram_mib"],
        "best_epoch": result["best_epoch"],
        "best_val_loss": best_eval["val_loss"],
        "best_val_metrics": best_eval["metrics"],
        "best_checkpoint_dir": result["best_checkpoint_dir"],
        "test_set_accessed": False,
        "history": result["history"],
        "lowest_10_intents_by_f1": sorted_intents[:10],
        "highest_10_intents_by_f1": list(reversed(sorted_intents[-10:])),
        "top_25_confusion_pairs": confused_pairs,
        "artifacts": {
            "val_predictions": preds_path.name,
            "confusion_matrix_npy": "confusion_matrix.npy",
            "per_intent_metrics": "per_intent_metrics.json",
            "plots": plot_files,
        },
    }
    (out_dir / "per_intent_metrics.json").write_text(
        json.dumps(best_eval["per_intent"], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(
        f"Baseline complete | best_epoch={result['best_epoch']} | "
        f"val_acc={best_eval['metrics']['accuracy']:.4f} | "
        f"val_macro_f1={best_eval['metrics']['macro_f1']:.4f} | "
        f"val_weighted_f1={best_eval['metrics']['weighted_f1']:.4f} | "
        f"time={result['total_duration_sec']:.1f}s | peak_VRAM={result['peak_vram_mib']:.1f}MiB"
    )
    print(f"Best checkpoint: {result['best_checkpoint_dir']}")
    print(f"Outputs saved:   {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
