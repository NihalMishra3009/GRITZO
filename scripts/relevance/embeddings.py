"""Sequential offline DistilBERT embedding extraction for Phase 5E.

Loads one encoder into memory/VRAM at a time (fine-tuned ``EXP-005`` or frozen
pretrained ``distilbert/distilbert-base-uncased``), benchmarks single-query
forward latency, and caches attention-masked mean-pooled embeddings to disk.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import numpy as np

BASE_MODEL_ID = "distilbert/distilbert-base-uncased"


def _extract_embeddings_batched(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    *,
    device: Any,
    torch_mod: Any,
    batch_size: int = 64,
    max_length: int = 128,
    return_logits: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    embs_parts: list[np.ndarray] = []
    logits_parts: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        enc = tokenizer(
            texts[start : start + batch_size],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in enc.items()}
        with torch_mod.no_grad():
            if return_logits:
                out = model(**inputs, output_hidden_states=True)
                hidden = out.hidden_states[-1]
                logits_parts.append(out.logits.float().cpu().numpy())
            else:
                hidden = model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1).expand(hidden.size()).float()
            pooled = torch_mod.sum(hidden * mask, dim=1) / torch_mod.clamp(
                mask.sum(dim=1), min=1e-9
            )
            embs_parts.append(pooled.float().cpu().numpy())
    embs = np.vstack(embs_parts).astype(np.float32)
    return embs, (np.vstack(logits_parts).astype(np.float32) if return_logits else None)


def _benchmark_forward(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    *,
    device: Any,
    torch_mod: Any,
    max_length: int = 128,
    warmup: int = 5,
    runs: int = 30,
    with_hidden: bool = False,
) -> dict[str, float]:
    def _step(text: str) -> None:
        enc = tokenizer([text], return_tensors="pt", truncation=True, max_length=max_length)
        inp = {k: v.to(device) for k, v in enc.items()}
        with torch_mod.no_grad():
            model(**inp, output_hidden_states=True) if with_hidden else model(**inp)

    for i in range(warmup):
        _step(texts[i % len(texts)])
    if device.type == "cuda":
        torch_mod.cuda.synchronize()
    times_ms: list[float] = []
    for i in range(runs):
        t0 = time.perf_counter()
        _step(texts[i % len(texts)])
        if device.type == "cuda":
            torch_mod.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "mean_ms": round(float(np.mean(times_ms)), 3),
        "p50_ms": round(float(np.median(times_ms)), 3),
        "p95_ms": round(float(np.percentile(times_ms, 95)), 3),
    }


def extract_or_load_embeddings(
    *,
    cache_dir: Path,
    split_texts: dict[str, list[str]],
    ckpt_dir: Path,
    base_model_id: str = BASE_MODEL_ID,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Load cached embeddings or extract sequentially from local offline models."""
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    cache_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    latency: dict[str, Any] = {"device": str(device)}

    specs = (
        ("ft", ckpt_dir, AutoModelForSequenceClassification, True),
        ("pt", base_model_id, AutoModel, False),
    )
    banks: dict[str, dict[str, np.ndarray]] = {}
    for prefix, source, cls, with_logits in specs:
        keys = ("train", "val", "dev", "eval")
        files = {
            k: cache_dir / f"{prefix}_{k}{'5e' if k in {'dev', 'eval'} else ''}.npy" for k in keys
        }
        if with_logits:
            files["dev_logits"] = cache_dir / f"{prefix}_dev5e_logits.npy"
            files["eval_logits"] = cache_dir / f"{prefix}_eval5e_logits.npy"
        if all(p.exists() for p in files.values()):
            banks[prefix] = {k: np.load(p) for k, p in files.items()}
            continue

        print(f"[5E] Loading {prefix} encoder offline ({source})...", flush=True)
        tok = AutoTokenizer.from_pretrained(source, local_files_only=True)
        model = cls.from_pretrained(source, local_files_only=True, use_kernels=False)
        model.to(device).eval()
        sample = split_texts["eval"][:16]
        if with_logits:
            latency["ft_forward_no_hidden"] = _benchmark_forward(
                model, tok, sample, device=device, torch_mod=torch, with_hidden=False
            )
            latency["ft_forward_with_hidden"] = _benchmark_forward(
                model, tok, sample, device=device, torch_mod=torch, with_hidden=True
            )
        else:
            latency["pt_forward_extra_encoder"] = _benchmark_forward(
                model, tok, sample, device=device, torch_mod=torch, with_hidden=False
            )

        data: dict[str, np.ndarray] = {}
        for k in keys:
            emb, lg = _extract_embeddings_batched(
                model,
                tok,
                split_texts[k],
                device=device,
                torch_mod=torch,
                return_logits=with_logits,
            )
            data[k] = emb
            if with_logits and k in {"dev", "eval"} and lg is not None:
                data[f"{k}_logits"] = lg
        for k, p in files.items():
            np.save(p, data[k])
        banks[prefix] = data
        del model, tok
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return banks["ft"], banks["pt"], latency
