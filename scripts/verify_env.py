"""Phase 0 environment and storage verification script for IntentFit.

Loads workspace-specific storage paths on E: before importing ML libraries,
checks Python runtime, installed packages, GPU/CUDA availability, a small
tensor compute smoke test, disk space, and resolved cache paths.
Does not download models, modify weights, or run training.
"""

from __future__ import annotations

import importlib
import os
import platform
import random
import shutil
import sys
import tempfile
from pathlib import Path

# Load workspace-specific cache/temp/output env vars BEFORE importing ML libs.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from env_config import load_workspace_env  # noqa: E402

WORKSPACE_ENV = load_workspace_env()

REQUIRED_PACKAGES = [
    ("torch", "torch"),
    ("transformers", "transformers"),
    ("datasets", "datasets"),
    ("scikit-learn", "sklearn"),
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("matplotlib", "matplotlib"),
    ("jupyterlab", "jupyterlab"),
    ("ipykernel", "ipykernel"),
    ("huggingface_hub", "huggingface_hub"),
    ("tokenizers", "tokenizers"),
    ("safetensors", "safetensors"),
    ("pyarrow", "pyarrow"),
    ("psutil", "psutil"),
]

STORAGE_KEYS = [
    "HF_HOME",
    "HF_HUB_CACHE",
    "HF_DATASETS_CACHE",
    "TORCH_HOME",
    "PIP_CACHE_DIR",
    "UV_CACHE_DIR",
    "TMPDIR",
    "TEMP",
    "TMP",
    "INTENTFIT_CHECKPOINTS_DIR",
    "INTENTFIT_OUTPUTS_DIR",
    "INTENTFIT_DATA_DIR",
]


def print_header(title: str) -> None:
    print(f"\n=== {title} ===")


def check_system() -> None:
    print_header("System & Runtime")
    print(f"Python:     {sys.version.splitlines()[0]}")
    print(f"Executable: {sys.executable}")
    print(f"In venv:    {sys.prefix != sys.base_prefix}")
    print(f"OS:         {platform.platform()}")
    print(f"CPU count:  {os.cpu_count()}")

    try:
        import psutil

        vm = psutil.virtual_memory()
        print(
            f"RAM:        {vm.total / (1024**3):.2f} GiB total, "
            f"{vm.available / (1024**3):.2f} GiB available"
        )
    except Exception as exc:
        print(f"RAM:        unavailable ({exc})")

    project_root = SCRIPT_DIR.parent
    for label, path in [("Project drive", project_root), ("Home drive", Path.home())]:
        usage = shutil.disk_usage(path)
        print(
            f"Disk ({label}, {path.drive or path}): "
            f"{usage.free / (1024**3):.2f} GiB free / {usage.total / (1024**3):.2f} GiB total"
        )


def check_storage_config() -> bool:
    print_header("Workspace Storage Configuration")
    project_drive = SCRIPT_DIR.parent.drive.upper()
    all_ok = True

    for key in STORAGE_KEYS:
        val = os.environ.get(key, "(unset)")
        resolved_drive = Path(val).drive.upper() if val != "(unset)" else ""
        ok = resolved_drive == project_drive and Path(val).exists()
        status = "OK" if ok else "CHECK"
        if not ok:
            all_ok = False
        print(f"  [{status}] {key:<26} {val}")

    td = tempfile.gettempdir()
    td_ok = Path(td).drive.upper() == project_drive
    print(f"  [{'OK' if td_ok else 'CHECK'}] {'tempfile.gettempdir()':<26} {td}")
    if not td_ok:
        all_ok = False

    try:
        import datasets.config
        import huggingface_hub.constants as hf_c

        hub_cache = str(hf_c.HF_HUB_CACHE)
        ds_cache = str(datasets.config.HF_DATASETS_CACHE)
        hub_ok = Path(hub_cache).drive.upper() == project_drive
        ds_ok = Path(ds_cache).drive.upper() == project_drive
        print(f"  [{'OK' if hub_ok else 'CHECK'}] {'hf_hub resolved cache':<26} {hub_cache}")
        print(f"  [{'OK' if ds_ok else 'CHECK'}] {'datasets resolved cache':<26} {ds_cache}")
        all_ok = all_ok and hub_ok and ds_ok
    except Exception as exc:
        print(f"  [ERROR] Failed to inspect library cache constants: {exc}")
        all_ok = False

    return all_ok


def check_packages() -> bool:
    print_header("Installed Packages")
    all_ok = True
    for dist_name, import_name in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(import_name)
            version = getattr(mod, "__version__", "installed (no __version__)")
            print(f"  [OK] {dist_name:<18} {version}")
        except Exception as exc:
            print(f"  [MISSING/ERROR] {dist_name:<18} {exc}")
            all_ok = False
    return all_ok


def check_torch_and_gpu() -> bool:
    print_header("PyTorch & GPU")
    import numpy as np
    import torch

    print(f"PyTorch:         {torch.__version__}")
    print(f"CUDA compiled:   {torch.version.cuda}")
    print(f"CUDA available:  {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        print(f"cuDNN version:   {torch.backends.cudnn.version()}")
        print(f"CUDA devices:    {device_count}")
        for idx in range(device_count):
            props = torch.cuda.get_device_properties(idx)
            free_b, total_b = torch.cuda.mem_get_info(idx)
            print(
                f"  [{idx}] {props.name} | CC {props.major}.{props.minor} | "
                f"VRAM {free_b / (1024**2):.0f} MiB free / {total_b / (1024**2):.0f} MiB total"
            )
        device = torch.device("cuda:0")
    else:
        print("  No CUDA GPU detected; falling back to CPU smoke test.")
        device = torch.device("cpu")

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    a = torch.randn(64, 64, device=device)
    b = torch.randn(64, 64, device=device)
    c = a @ b
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print(f"Smoke test:      matmul on {device} -> shape={tuple(c.shape)}, dtype={c.dtype}")

    c_np = c.detach().cpu().numpy()
    print(f"NumPy interop:   OK (shape={c_np.shape}, dtype={c_np.dtype})")
    return True


def check_cached_resources() -> None:
    print_header("Cached Mandatory Resources Check")
    hub_cache = Path(os.environ["HF_HUB_CACHE"])
    ds_cache = Path(os.environ["HF_DATASETS_CACHE"])

    model_dir = hub_cache / "models--distilbert--distilbert-base-uncased"
    ds_dir = ds_cache / "PolyAI___banking77"
    ds_hub_dir = hub_cache / "datasets--PolyAI--banking77"

    print(
        f"distilbert/distilbert-base-uncased cache: "
        f"{'PRESENT' if model_dir.exists() else 'NOT FOUND'} ({model_dir})"
    )
    print(
        f"PolyAI/banking77 cache (datasets dir):    "
        f"{'PRESENT' if ds_dir.exists() else 'NOT FOUND'} ({ds_dir})"
    )
    print(
        f"PolyAI/banking77 cache (hub dir):         "
        f"{'PRESENT' if ds_hub_dir.exists() else 'NOT FOUND'} ({ds_hub_dir})"
    )


def main() -> int:
    check_system()
    storage_ok = check_storage_config()
    pkg_ok = check_packages()
    gpu_ok = False
    if pkg_ok:
        gpu_ok = check_torch_and_gpu()
    check_cached_resources()
    print_header("Result")
    if storage_ok and pkg_ok and gpu_ok:
        print("Environment verification PASSED.")
        return 0
    print("Environment verification FAILED. Review missing/error entries above.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
