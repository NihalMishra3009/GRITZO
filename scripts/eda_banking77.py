"""Train-only exploratory data analysis entrypoint for IntentFit (BANKING77).

Orchestrates the modular utilities under ``scripts/eda/`` strictly on the
official ``train`` split (``data/splits/train.jsonl`` + ``val.jsonl``).
The official ``test.jsonl`` split is NEVER read or inspected here.

Writes structured JSON statistics and matplotlib visualizations to
``INTENTFIT_OUTPUTS_DIR/phase1`` (on E:, gitignored).
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Load workspace-specific E: paths BEFORE importing Hugging Face libs.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eda import (  # noqa: E402
    analyze_informal_and_typos,
    analyze_intent_similarity,
    analyze_quality_and_duplicates,
    load_jsonl,
    percentile_summary,
    save_eda_plots,
    select_representative_examples,
)
from env_config import get_storage_paths, load_workspace_env  # noqa: E402

MODEL_ID = "distilbert/distilbert-base-uncased"


def _load_offline_tokenizer(model_id: str) -> Any:
    """Load the cached tokenizer offline with a clear recovery hint on failure."""
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load cached tokenizer '{model_id}' offline. "
            "Run 'python scripts/fetch_base_resources.py' first."
        ) from exc


def _compute_class_distribution(
    label_names: list[str],
    train_counts: dict[str, int],
    val_counts: dict[str, int],
    train_rows_len: int,
    val_rows_len: int,
) -> dict[str, Any]:
    import numpy as np

    class_counts = {name: train_counts[name] + val_counts[name] for name in sorted(label_names)}
    counts_arr = np.array(list(class_counts.values()), dtype=float)
    max_prop_diff = max(
        abs(train_counts[c] / train_rows_len - val_counts[c] / val_rows_len) for c in label_names
    )
    sorted_cls = sorted(class_counts.items(), key=lambda kv: kv[1])

    return {
        "num_classes": len(label_names),
        "total_train_split_rows": train_rows_len + val_rows_len,
        "min_count": int(counts_arr.min()),
        "max_count": int(counts_arr.max()),
        "mean_count": round(float(counts_arr.mean()), 2),
        "median_count": round(float(np.median(counts_arr)), 2),
        "std_count": round(float(counts_arr.std(ddof=0)), 2),
        "cv": round(float(counts_arr.std(ddof=0) / counts_arr.mean()), 4),
        "imbalance_ratio_max_min": round(float(counts_arr.max() / counts_arr.min()), 2),
        "bottom_10_classes": sorted_cls[:10],
        "top_10_classes": list(reversed(sorted_cls[-10:])),
        "train_split_rows": train_rows_len,
        "val_split_rows": val_rows_len,
        "max_stratification_prop_diff": round(float(max_prop_diff), 6),
        "all_class_counts": class_counts,
    }


def _compute_length_stats(
    all_rows: list[dict[str, Any]],
    texts: list[str],
    labels: list[str],
    tokenizer: Any,
) -> tuple[dict[str, Any], list[int], list[int], list[int]]:
    import numpy as np

    char_lens = [len(t) for t in texts]
    word_lens = [len(t.split()) for t in texts]
    encoded = tokenizer(texts, add_special_tokens=True, truncation=False)
    token_lens = [len(ids) for ids in encoded["input_ids"]]

    tok_arr = np.array(token_lens)
    exceed_thresholds = {
        str(thr): {
            "count": int((tok_arr > thr).sum()),
            "pct": round(100.0 * float((tok_arr > thr).sum()) / len(texts), 2),
        }
        for thr in (32, 48, 64, 96, 128, 256, 512)
    }

    tok_by_cls: dict[str, list[int]] = defaultdict(list)
    for lbl, tlen in zip(labels, token_lens, strict=True):
        tok_by_cls[lbl].append(tlen)
    cls_med_tok = sorted(
        ((lbl, round(float(np.median(vs)), 1), max(vs)) for lbl, vs in tok_by_cls.items()),
        key=lambda item: item[1],
    )

    order = sorted(range(len(texts)), key=lambda idx: token_lens[idx])
    stats = {
        "char_length": percentile_summary(char_lens),
        "word_count": percentile_summary(word_lens),
        "distilbert_token_length": percentile_summary(token_lens),
        "exceed_thresholds": exceed_thresholds,
        "shortest_5": [
            {
                "source_index": all_rows[i]["source_index"],
                "tokens": token_lens[i],
                "label_name": labels[i],
                "text": texts[i],
            }
            for i in order[:5]
        ],
        "longest_5": [
            {
                "source_index": all_rows[i]["source_index"],
                "tokens": token_lens[i],
                "label_name": labels[i],
                "text": texts[i],
            }
            for i in reversed(order[-5:])
        ],
        "shortest_median_token_classes": cls_med_tok[:5],
        "longest_median_token_classes": list(reversed(cls_med_tok[-5:])),
    }
    return stats, char_lens, word_lens, token_lens


def run_eda() -> dict[str, Any]:
    """Execute Phase 1 EDA strictly on the official train split and persist outputs."""
    load_workspace_env()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    paths = get_storage_paths()
    splits_dir = paths["INTENTFIT_DATA_DIR"] / "splits"
    out_dir = paths["INTENTFIT_OUTPUTS_DIR"] / "phase1"
    out_dir.mkdir(parents=True, exist_ok=True)

    required = ("train.jsonl", "val.jsonl", "label_map.json", "split_manifest.json")
    missing = [name for name in required if not (splits_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing split files in {splits_dir}: {missing}. "
            "Run 'python scripts/prepare_data.py' first."
        )

    # Deliberately load ONLY official train-derived files; test.jsonl is NEVER opened.
    train_rows = load_jsonl(splits_dir / "train.jsonl")
    val_rows = load_jsonl(splits_dir / "val.jsonl")
    label_map = json.loads((splits_dir / "label_map.json").read_text(encoding="utf-8"))
    manifest = json.loads((splits_dir / "split_manifest.json").read_text(encoding="utf-8"))

    all_rows = sorted(train_rows + val_rows, key=lambda r: r["source_index"])
    label_names = [label_map["id2label"][str(i)] for i in range(label_map["num_classes"])]
    texts = [r["text"] for r in all_rows]
    labels = [r["label_name"] for r in all_rows]

    # Reuse manifest class counts instead of recounting from scratch.
    train_counts = Counter(manifest["train_class_counts"])
    val_counts = Counter(manifest["val_class_counts"])
    imbalance_stats = _compute_class_distribution(
        label_names, train_counts, val_counts, len(train_rows), len(val_rows)
    )

    tokenizer = _load_offline_tokenizer(MODEL_ID)
    length_stats, char_lens, word_lens, token_lens = _compute_length_stats(
        all_rows, texts, labels, tokenizer
    )
    quality_stats = analyze_quality_and_duplicates(all_rows, train_rows, val_rows)
    sim_stats, sim_sub_mat, sim_sub_labels = analyze_intent_similarity(texts, labels, label_names)
    informal_stats = analyze_informal_and_typos(texts)

    reps = select_representative_examples(all_rows, label_names)
    reps_path = out_dir / "representative_examples.json"
    reps_path.write_text(json.dumps(reps, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    plot_files = save_eda_plots(
        out_dir=out_dir,
        class_counts=imbalance_stats["all_class_counts"],
        char_lens=char_lens,
        word_lens=word_lens,
        token_lens=token_lens,
        sim_sub_mat=sim_sub_mat,
        sim_sub_labels=sim_sub_labels,
        informal_stats=informal_stats,
        dup_stats=quality_stats,
    )

    stats = {
        "dataset_id": manifest["dataset_id"],
        "tokenizer_id": MODEL_ID,
        "test_split_rows_preserved_blind": manifest["test_rows"],
        "test_inspected": False,
        "split_seed": manifest["seed"],
        "val_size": manifest["val_size"],
        "label_names": label_names,
        "class_distribution": imbalance_stats,
        "lengths": length_stats,
        "quality_and_duplicates": quality_stats,
        "intent_similarity": sim_stats,
        "informal_and_spelling": informal_stats,
        "artifacts": {
            "plots": plot_files,
            "representative_examples": reps_path.name,
        },
    }
    stats_path = out_dir / "eda_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"EDA complete (official train split only, n={len(all_rows)}; test split untouched).")
    print(f"Stats saved to:   {stats_path}")
    print(f"Examples saved:   {reps_path}")
    print(f"Plots saved to:   {out_dir} ({', '.join(plot_files)})")
    return stats


if __name__ == "__main__":
    run_eda()
