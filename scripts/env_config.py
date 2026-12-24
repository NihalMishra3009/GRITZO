"""Workspace-specific storage and cache configuration loader for IntentFit.

Loads `.env` from the repository root (if present) using only the Python
standard library and falls back to workspace-local paths inside `.cache/`,
`checkpoints/`, `outputs/`, and `data/`. Always call `load_workspace_env()`
before importing `transformers`, `datasets`, `huggingface_hub`, or `torch`.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _default_env(root: Path = PROJECT_ROOT) -> dict[str, str]:
    cache_root = root / ".cache"
    hf_home = cache_root / "huggingface"
    tmp_dir = cache_root / "tmp"
    return {
        "HF_HOME": str(hf_home),
        "HF_HUB_CACHE": str(hf_home / "hub"),
        "HF_DATASETS_CACHE": str(hf_home / "datasets"),
        "TORCH_HOME": str(cache_root / "torch"),
        "PIP_CACHE_DIR": str(cache_root / "pip"),
        "UV_CACHE_DIR": str(cache_root / "uv"),
        "TMPDIR": str(tmp_dir),
        "TEMP": str(tmp_dir),
        "TMP": str(tmp_dir),
        "INTENTFIT_CHECKPOINTS_DIR": str(root / "checkpoints"),
        "INTENTFIT_OUTPUTS_DIR": str(root / "outputs"),
        "INTENTFIT_DATA_DIR": str(root / "data"),
    }


def _parse_dotenv(dotenv_path: Path, root: Path = PROJECT_ROOT) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            path_val = Path(val)
            if not path_val.is_absolute() and (
                key.endswith(("_HOME", "_CACHE", "_DIR")) or key in {"TMPDIR", "TEMP", "TMP"}
            ):
                val = str((root / path_val).resolve())
            values[key] = val
    return values


def load_workspace_env(
    root: Path = PROJECT_ROOT,
    *,
    override: bool = False,
    create_dirs: bool = True,
) -> dict[str, str]:
    """Load workspace variables into ``os.environ`` without overriding explicit env.

    Explicitly supplied process environment variables (for example
    ``DATABASE_URL`` overrides during isolated testing) take priority over
    ``.env`` unless ``override=True`` is explicitly requested.
    """
    configured = _default_env(root)
    dotenv_path = root / ".env"
    if dotenv_path.exists():
        configured.update(_parse_dotenv(dotenv_path, root=root))

    for key, val in configured.items():
        if override or key not in os.environ:
            os.environ[key] = val

    # Reset cached tempdir so Python immediately honors updated TEMP/TMP/TMPDIR.
    tempfile.tempdir = None

    if create_dirs:
        for key, val in configured.items():
            if key.endswith(("_HOME", "_CACHE", "_DIR")) or key in {"TMPDIR", "TEMP", "TMP"}:
                Path(val).mkdir(parents=True, exist_ok=True)

    return configured


def get_storage_paths(root: Path = PROJECT_ROOT) -> dict[str, Path]:
    """Return resolved workspace storage paths without overwriting existing env."""
    cfg = _default_env(root)
    return {key: Path(os.environ.get(key, val)) for key, val in cfg.items()}
