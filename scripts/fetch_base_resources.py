"""Download and cache mandatory IntentFit base resources on E:, then verify offline.

Mandatory resources (NavUtkarsh 2026 — PS-02):
- Dataset:             PolyAI/banking77
- Model and tokenizer: distilbert/distilbert-base-uncased

No externally fine-tuned BANKING77 models are downloaded.
No dataset splitting, weight modification, or fine-tuning is performed.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from env_config import load_workspace_env  # noqa: E402

DATASET_ID = "PolyAI/banking77"
MODEL_ID = "distilbert/distilbert-base-uncased"


def download_resources() -> None:
    env = load_workspace_env()
    print("=== Active Cache Directories ===")
    for k in ("HF_HOME", "HF_HUB_CACHE", "HF_DATASETS_CACHE", "TMPDIR"):
        print(f"  {k} = {env[k]}")

    from datasets import load_dataset
    from transformers import AutoModel, AutoTokenizer

    print(f"\n=== Downloading dataset: {DATASET_ID} ===")
    ds = load_dataset(DATASET_ID)
    print(f"Dataset splits: {list(ds.keys())}")
    for split, d in ds.items():
        print(f"  {split}: {len(d)} rows, columns={d.column_names}")

    print(f"\n=== Downloading tokenizer: {MODEL_ID} ===")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    print(f"Tokenizer class: {type(tok).__name__}, vocab_size={tok.vocab_size}")

    print(f"\n=== Downloading base model: {MODEL_ID} ===")
    model = AutoModel.from_pretrained(MODEL_ID)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model class: {type(model).__name__}, parameters={n_params:,}")


def verify_offline() -> int:
    env_vars = load_workspace_env()
    child_env = os.environ.copy()
    child_env.update(env_vars)
    child_env["HF_HUB_OFFLINE"] = "1"
    child_env["HF_DATASETS_OFFLINE"] = "1"

    code = f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(SCRIPT_DIR)!r})
from env_config import load_workspace_env
load_workspace_env()

import datasets.config
import huggingface_hub.constants as hf_c
from datasets import load_dataset, DownloadMode
from transformers import AutoConfig, AutoModel, AutoTokenizer

print("=== Offline Verification (fresh subprocess) ===")
print("HF_HUB_CACHE:     ", hf_c.HF_HUB_CACHE)
print("HF_DATASETS_CACHE:", datasets.config.HF_DATASETS_CACHE)

ds = load_dataset({DATASET_ID!r}, download_mode=DownloadMode.REUSE_DATASET_IF_EXISTS)
label_feature = ds["train"].features["label"]
num_labels = getattr(label_feature, "num_classes", None)
print(
    f"Dataset offline OK: splits={{list(ds.keys())}}, "
    f"train={{len(ds['train'])}}, test={{len(ds['test'])}}, num_classes={{num_labels}}"
)

cfg = AutoConfig.from_pretrained({MODEL_ID!r}, local_files_only=True)
tok = AutoTokenizer.from_pretrained({MODEL_ID!r}, local_files_only=True)
model = AutoModel.from_pretrained({MODEL_ID!r}, local_files_only=True)
sample_enc = tok("Where is my replacement card?", return_tensors="pt")
print(
    f"Config offline OK:  model_type={{cfg.model_type}}, "
    f"hidden_size={{cfg.dim}}, num_layers={{cfg.n_layers}}"
)
print(
    f"Tokenizer offline OK: vocab_size={{tok.vocab_size}}, "
    f"sample_tokens={{sample_enc['input_ids'].shape}}"
)
n_params = sum(p.numel() for p in model.parameters())
print(f"Model offline OK:   class={{type(model).__name__}}, params={{n_params:,}}")
print("OFFLINE VERIFICATION PASSED.")
"""
    proc = subprocess.run([sys.executable, "-c", code], env=child_env, check=False)
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline-only",
        action="store_true",
        help="Skip downloading and only run the fresh-subprocess offline verification.",
    )
    args = parser.parse_args()
    if not args.offline_only:
        download_resources()
    return verify_offline()


if __name__ == "__main__":
    raise SystemExit(main())
