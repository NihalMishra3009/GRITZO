"""Core FP16 PyTorch training loop, resource monitoring, and best-checkpoint retention."""

from __future__ import annotations

import json
import math
import random
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .metrics import compute_classification_metrics


@dataclass
class ResourceSnapshot:
    """Lightweight point-in-time RAM, disk, and GPU memory snapshot."""

    ram_used_gib: float
    ram_available_gib: float
    disk_free_gib: float
    vram_allocated_mib: float
    vram_reserved_mib: float
    vram_peak_mib: float


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible baseline training."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def snapshot_resources(disk_path: Path, device: Any) -> ResourceSnapshot:
    """Capture current system RAM, project-drive disk space, and CUDA VRAM usage."""
    import psutil
    import torch

    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(disk_path)
    if device.type == "cuda" and torch.cuda.is_available():
        vram_alloc = torch.cuda.memory_allocated(device) / (1024**2)
        vram_res = torch.cuda.memory_reserved(device) / (1024**2)
        vram_peak = torch.cuda.max_memory_allocated(device) / (1024**2)
    else:
        vram_alloc = vram_res = vram_peak = 0.0

    return ResourceSnapshot(
        ram_used_gib=round(vm.used / (1024**3), 2),
        ram_available_gib=round(vm.available / (1024**3), 2),
        disk_free_gib=round(disk.free / (1024**3), 2),
        vram_allocated_mib=round(vram_alloc, 1),
        vram_reserved_mib=round(vram_res, 1),
        vram_peak_mib=round(vram_peak, 1),
    )


def save_best_checkpoint(
    *,
    model: Any,
    tokenizer: Any,
    checkpoint_root: Path,
    metadata: dict[str, Any],
) -> Path:
    """Atomically replace the single ``best/`` checkpoint folder (save_total_limit=1)."""
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = checkpoint_root / "best_tmp"
    best_dir = checkpoint_root / "best"

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(tmp_dir, safe_serialization=True)
    tokenizer.save_pretrained(tmp_dir)
    (tmp_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if best_dir.exists():
        shutil.rmtree(best_dir)
    tmp_dir.rename(best_dir)
    return best_dir


def evaluate_model(
    model: Any,
    val_loader: Any,
    device: Any,
    label_names: list[str],
    *,
    use_fp16: bool = True,
    return_probs: bool = False,
) -> dict[str, Any]:
    """Run validation inference using standard unweighted cross-entropy loss."""
    import numpy as np
    import torch

    model.eval()
    total_loss = 0.0
    total_samples = 0
    y_true: list[int] = []
    y_pred: list[int] = []
    confidences: list[float] = []
    top3_indices: list[list[int]] = []
    top3_probs: list[list[float]] = []
    prob_chunks: list[Any] = []

    amp_enabled = use_fp16 and device.type == "cuda"
    with torch.no_grad():
        for batch in val_loader:
            labels = batch["labels"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                outputs = model(**inputs, labels=labels)
                loss = outputs.loss
                probs = torch.softmax(outputs.logits.float(), dim=-1)

            bs = int(labels.size(0))
            total_loss += float(loss.item()) * bs
            total_samples += bs

            top_k = min(3, probs.size(-1))
            top_p, top_i = torch.topk(probs, k=top_k, dim=-1)
            preds = top_i[:, 0]

            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())
            confidences.extend(top_p[:, 0].cpu().tolist())
            top3_indices.extend(top_i.cpu().tolist())
            top3_probs.extend(top_p.cpu().tolist())
            if return_probs:
                prob_chunks.append(probs.cpu().numpy())

    avg_loss = total_loss / total_samples if total_samples else 0.0
    aggregate, per_intent, cm = compute_classification_metrics(y_true, y_pred, label_names)
    out: dict[str, Any] = {
        "val_loss": round(avg_loss, 6),
        "metrics": aggregate,
        "per_intent": per_intent,
        "confusion_matrix": cm,
        "y_true": y_true,
        "y_pred": y_pred,
        "confidences": confidences,
        "top3_indices": top3_indices,
        "top3_probs": top3_probs,
    }
    if return_probs:
        out["probs"] = (
            np.vstack(prob_chunks).astype(np.float32) if prob_chunks else np.empty((0, 0))
        )
    return out


def _build_optimizer(model: Any, *, lr: float, weight_decay: float) -> Any:
    import torch

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    decay_params = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and not any(nd in n for nd in no_decay)
    ]
    nodecay_params = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and any(nd in n for nd in no_decay)
    ]
    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr)


def train_baseline(
    *,
    model: Any,
    tokenizer: Any,
    train_loader: Any,
    val_loader: Any,
    label_names: list[str],
    config: dict[str, Any],
    checkpoint_root: Path,
    disk_path: Path,
    device: Any,
    save_checkpoints: bool = True,
    max_steps: int | None = None,
    class_weights: Any | None = None,
    early_stopping_patience: int | None = None,
    return_probs: bool = False,
) -> dict[str, Any]:
    """Train DistilBERT with AdamW, CE loss (optionally weighted), FP16, and early stopping."""
    import torch
    from transformers import get_linear_schedule_with_warmup

    epochs = int(config["epochs"])
    lr = float(config["learning_rate"])
    weight_decay = float(config.get("weight_decay", 0.01))
    warmup_ratio = float(config.get("warmup_ratio", 0.1))
    max_grad_norm = float(config.get("max_grad_norm", 1.0))
    use_fp16 = bool(config.get("fp16", True)) and device.type == "cuda"
    log_every = int(config.get("log_every_steps", 50))

    steps_per_epoch = len(train_loader) if max_steps is None else min(len(train_loader), max_steps)
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(total_steps * warmup_ratio)

    optimizer = _build_optimizer(model, lr=lr, weight_decay=weight_decay)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    loss_fn = None
    if class_weights is not None:
        weight_tensor = torch.as_tensor(class_weights, dtype=torch.float32, device=device)
        loss_fn = torch.nn.CrossEntropyLoss(weight=weight_tensor)

    model.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history: list[dict[str, Any]] = []
    best_macro_f1 = -1.0
    best_epoch = -1
    best_eval: dict[str, Any] | None = None
    best_ckpt_dir: Path | None = None
    global_step = 0
    epochs_without_improve = 0
    stopped_early = False
    overall_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_start = time.perf_counter()
        running_loss = 0.0
        seen_samples = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            if max_steps is not None and step_idx > max_steps:
                break

            labels = batch["labels"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                if loss_fn is not None:
                    outputs = model(**inputs)
                    # Compute weighted CE in float32 for numerical stability under FP16.
                    loss = loss_fn(outputs.logits.float(), labels)
                else:
                    outputs = model(**inputs, labels=labels)
                    loss = outputs.loss

            if not math.isfinite(float(loss.item())):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}, step {step_idx}.")

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            bs = int(labels.size(0))
            running_loss += float(loss.item()) * bs
            seen_samples += bs
            global_step += 1

            if step_idx % log_every == 0 or step_idx == steps_per_epoch:
                avg_step_loss = running_loss / seen_samples
                snap = snapshot_resources(disk_path, device)
                print(
                    f"  Epoch {epoch}/{epochs} | step {step_idx:>3}/{steps_per_epoch} | "
                    f"loss={avg_step_loss:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | "
                    f"VRAM={snap.vram_allocated_mib:.0f}/{snap.vram_peak_mib:.0f}MiB | "
                    f"RAM_free={snap.ram_available_gib:.2f}GiB"
                )

        train_loss = running_loss / seen_samples if seen_samples else 0.0
        eval_out = evaluate_model(
            model,
            val_loader,
            device,
            label_names,
            use_fp16=use_fp16,
            return_probs=return_probs,
        )
        epoch_sec = time.perf_counter() - epoch_start
        snap = snapshot_resources(disk_path, device)

        val_f1 = eval_out["metrics"]["macro_f1"]
        val_acc = eval_out["metrics"]["accuracy"]
        is_best = val_f1 > best_macro_f1

        print(
            f"[Epoch {epoch}/{epochs}] time={epoch_sec:.1f}s | train_loss={train_loss:.4f} | "
            f"val_loss={eval_out['val_loss']:.4f} | val_acc={val_acc:.4f} | "
            f"val_macro_f1={val_f1:.4f} | val_weighted_f1={eval_out['metrics']['weighted_f1']:.4f} "
            f"{'*BEST*' if is_best else ''}"
        )

        history.append(
            {
                "epoch": epoch,
                "duration_sec": round(epoch_sec, 2),
                "train_loss": round(train_loss, 6),
                "val_loss": eval_out["val_loss"],
                "val_metrics": eval_out["metrics"],
                "is_best": is_best,
                "resources": asdict(snap),
            }
        )

        if is_best:
            best_macro_f1 = val_f1
            best_epoch = epoch
            best_eval = eval_out
            epochs_without_improve = 0
            if save_checkpoints:
                meta = {
                    "experiment_name": config["experiment_name"],
                    "base_model_id": config["model_id"],
                    "best_epoch": best_epoch,
                    "selection_metric": "macro_f1",
                    "val_loss": eval_out["val_loss"],
                    "val_metrics": eval_out["metrics"],
                    "seed": config["seed"],
                    "config": config,
                }
                best_ckpt_dir = save_best_checkpoint(
                    model=model,
                    tokenizer=tokenizer,
                    checkpoint_root=checkpoint_root,
                    metadata=meta,
                )
        else:
            epochs_without_improve += 1
            if (
                early_stopping_patience is not None
                and epochs_without_improve >= early_stopping_patience
            ):
                stopped_early = True
                print(
                    f"  Early stopping triggered at epoch {epoch} "
                    f"(no Macro-F1 improvement for {early_stopping_patience} epoch(s); "
                    f"best={best_macro_f1:.4f} at epoch {best_epoch})."
                )
                break

    total_sec = time.perf_counter() - overall_start
    final_snap = snapshot_resources(disk_path, device)

    return {
        "total_duration_sec": round(total_sec, 2),
        "global_steps": global_step,
        "epochs_completed": len(history),
        "stopped_early": stopped_early,
        "best_epoch": best_epoch,
        "best_macro_f1": best_macro_f1,
        "best_checkpoint_dir": str(best_ckpt_dir) if best_ckpt_dir else None,
        "peak_vram_mib": final_snap.vram_peak_mib,
        "final_resources": asdict(final_snap),
        "history": history,
        "best_eval": best_eval,
        "fp16_enabled": use_fp16,
    }
