"""Unit tests for workspace storage configuration loader (scripts/env_config.py)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import env_config


def test_parse_dotenv_resolves_relative_paths_and_ignores_comments(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "# comment line\n\nHF_HOME=.cache/hf\nINTENTFIT_DATA_DIR=\"data\"\nPLAIN_FLAG='enabled'\n",
        encoding="utf-8",
    )

    parsed = env_config._parse_dotenv(dotenv, root=tmp_path)

    assert parsed["HF_HOME"] == str((tmp_path / ".cache" / "hf").resolve())
    assert parsed["INTENTFIT_DATA_DIR"] == str((tmp_path / "data").resolve())
    assert parsed["PLAIN_FLAG"] == "enabled"


def test_load_workspace_env_creates_dirs_and_resets_tempdir(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TEMP", str(tmp_path / "old_temp"))
    (tmp_path / ".env").write_text(
        "HF_HOME=.cache/huggingface\nTEMP=.cache/tmp\nTMP=.cache/tmp\nTMPDIR=.cache/tmp\n",
        encoding="utf-8",
    )

    cfg = env_config.load_workspace_env(root=tmp_path, override=True, create_dirs=True)

    expected_tmp = str((tmp_path / ".cache" / "tmp").resolve())
    assert cfg["TEMP"] == expected_tmp
    assert os.environ["TEMP"] == expected_tmp
    assert Path(expected_tmp).is_dir()
    assert Path(cfg["HF_HOME"]).is_dir()
    assert tempfile.gettempdir() == expected_tmp


def test_load_workspace_env_respects_override_false(tmp_path: Path, monkeypatch) -> None:
    existing = str((tmp_path / "custom_hf").resolve())
    monkeypatch.setenv("HF_HOME", existing)

    env_config.load_workspace_env(root=tmp_path, override=False, create_dirs=False)

    assert os.environ["HF_HOME"] == existing


def test_get_storage_paths_returns_path_objects(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("INTENTFIT_OUTPUTS_DIR", raising=False)
    paths = env_config.get_storage_paths(root=tmp_path)

    assert paths["INTENTFIT_OUTPUTS_DIR"] == tmp_path / "outputs"
    assert isinstance(paths["HF_HOME"], Path)
