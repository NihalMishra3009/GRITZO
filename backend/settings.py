"""Runtime settings for the IntentFit backend service.

Reuses workspace-isolated paths from ``scripts/env_config.py`` so caches,
checkpoints, and SQLite data stay on the project drive.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from env_config import get_storage_paths, load_workspace_env  # noqa: E402

PROPOSED_HIGH_RISK_MIN_MSP = 0.970
PROPOSED_HIGH_RISK_MIN_MARGIN = 0.940

POLICY_PRESET_FILES: dict[str, str] = {
    "efficiency": "policy_efficiency_975.json",
    "balanced": "policy_balanced_980.json",
    "strict": "policy_strict_990.json",
}

SUPPORTED_MODEL_PROFILES: tuple[str, ...] = ("exp005", "oe_cf_001")

DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://127.0.0.1:5173",
    "http://localhost:5173",
)


def _env_first(*keys: str, default: str = "") -> str:
    for key in keys:
        val = os.environ.get(key)
        if val is not None and val.strip() != "":
            return val.strip()
    return default


def _parse_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_origins(raw: str | None) -> tuple[str, ...]:
    if raw is None or raw.strip() == "":
        return DEFAULT_CORS_ORIGINS
    origins = tuple(item.strip() for item in raw.split(",") if item.strip())
    return origins or DEFAULT_CORS_ORIGINS


def compute_effective_high_risk_thresholds(
    *,
    preset_auto_min_msp: float,
    preset_auto_min_margin: float,
    enabled: bool,
    override_msp: float = PROPOSED_HIGH_RISK_MIN_MSP,
    override_margin: float = PROPOSED_HIGH_RISK_MIN_MARGIN,
) -> tuple[float | None, float | None]:
    """Return per-field ``max(preset, override)`` when enhanced protection is enabled.

    Ensures enabling enhanced high-risk protection NEVER relaxes a stricter
    preset (such as ``strict`` mode where margin 0.975 > 0.940).
    """
    if not enabled:
        return None, None
    return (
        max(float(preset_auto_min_msp), float(override_msp)),
        max(float(preset_auto_min_margin), float(override_margin)),
    )


@dataclass(frozen=True)
class BackendSettings:
    """Immutable configuration resolved from workspace environment variables."""

    repo_root: Path
    configs_dir: Path
    checkpoints_dir: Path
    data_dir: Path
    database_url: str | None = None
    test_database_url: str | None = None
    db_pool_size: int = 5
    db_max_overflow: int = 5
    db_pool_timeout: int = 10
    default_policy_mode: str = "balanced"
    model_profile: str = "exp005"
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: tuple[str, ...] = DEFAULT_CORS_ORIGINS
    store_raw_text: bool = False
    offline_mode: bool = True
    max_batch_bytes: int = 5 * 1024 * 1024  # 5 MiB
    max_batch_rows: int = 1000
    max_query_chars: int = 2000
    inference_device: str | None = None
    autoload_model: bool = True
    multilingual_bridge_enabled: bool = False

    def policy_path_for_mode(self, mode: str) -> Path:
        if mode not in POLICY_PRESET_FILES:
            raise ValueError(f"Unsupported policy mode '{mode}'.")
        return self.configs_dir / POLICY_PRESET_FILES[mode]


def load_settings() -> BackendSettings:
    """Load backend settings while keeping workspace cache isolation active."""
    load_workspace_env()
    paths = get_storage_paths()
    data_dir = paths["INTENTFIT_DATA_DIR"]
    raw_db_url = os.environ.get("DATABASE_URL")
    database_url = raw_db_url.strip() if raw_db_url and raw_db_url.strip() else None
    raw_test_url = os.environ.get("TEST_DATABASE_URL")
    test_database_url = raw_test_url.strip() if raw_test_url and raw_test_url.strip() else None
    raw_device = os.environ.get("INTENTFIT_DEVICE")
    device = raw_device.strip() if raw_device and raw_device.strip() else None

    mode = os.environ.get("INTENTFIT_DEFAULT_POLICY_MODE", "balanced").strip().lower()
    if mode not in POLICY_PRESET_FILES:
        mode = "balanced"

    raw_profile = os.environ.get("INTENTFIT_MODEL_PROFILE", "").strip().lower()
    oe_ckpt = (
        paths["INTENTFIT_CHECKPOINTS_DIR"]
        / "sujal_candidate"
        / "oe_cf_001"
        / "best"
        / "model.safetensors"
    )
    oe_cal = REPO_ROOT / "configs" / "calibration_oe_cf_001.json"
    if not raw_profile:
        model_profile = "oe_cf_001" if (oe_ckpt.exists() and oe_cal.exists()) else "exp005"
    elif raw_profile in SUPPORTED_MODEL_PROFILES:
        model_profile = raw_profile
    else:
        model_profile = "exp005"

    return BackendSettings(
        repo_root=REPO_ROOT,
        configs_dir=REPO_ROOT / "configs",
        checkpoints_dir=paths["INTENTFIT_CHECKPOINTS_DIR"],
        data_dir=data_dir,
        database_url=database_url,
        test_database_url=test_database_url,
        db_pool_size=int(os.environ.get("INTENTFIT_DB_POOL_SIZE", "5")),
        db_max_overflow=int(os.environ.get("INTENTFIT_DB_MAX_OVERFLOW", "5")),
        db_pool_timeout=int(os.environ.get("INTENTFIT_DB_POOL_TIMEOUT", "10")),
        default_policy_mode=mode,
        model_profile=model_profile,
        host=os.environ.get("INTENTFIT_API_HOST", "127.0.0.1").strip() or "127.0.0.1",
        port=int(os.environ.get("INTENTFIT_API_PORT", "8000")),
        cors_origins=_parse_origins(os.environ.get("INTENTFIT_CORS_ORIGINS")),
        store_raw_text=_parse_bool(
            _env_first("GRITZO_STORE_RAW_TEXT", "INTENTFIT_STORE_RAW_TEXT"),
            default=False,
        ),
        offline_mode=_parse_bool(os.environ.get("HF_HUB_OFFLINE"), default=True),
        inference_device=device,
        autoload_model=_parse_bool(
            _env_first("GRITZO_AUTOLOAD_MODEL", "INTENTFIT_AUTOLOAD_MODEL"),
            default=True,
        ),
        multilingual_bridge_enabled=_parse_bool(
            _env_first(
                "GRITZO_MULTILINGUAL_BRIDGE_ENABLED",
                "INTENTFIT_MULTILINGUAL_BRIDGE_ENABLED",
            ),
            default=False,
        ),
    )
