# Phase 0 — Environment Setup & Finalization Report

Date: 2026-12-24  
Scope: Environment setup, storage audit, persistent `E:` cache configuration, and offline caching of the mandatory pretrained model, tokenizer, and dataset. No dataset splitting, fine-tuning, weight modification, application code, or Git commits were performed.

## 1. Initial Workspace Audit

Before Phase 0, the repository was clean on branch `main` at commit `496c01b` (`Initial commit: add project README and gitignore`), containing only `.gitignore` and `README.md`.

## 2. Hardware, OS, and Python Audit

| Component | Detected Value |
| --- | --- |
| OS | Windows 11 Home Single Language 64-bit (`10.0.26300`) |
| CPU | AMD Ryzen 7 7840HS w/ Radeon 780M Graphics (8 cores / 16 logical processors) |
| RAM | `15.29 GiB` total (`3.66 GiB` free at initial audit; `2.43 GiB` available at final check) |
| GPU (discrete) | NVIDIA GeForce RTX 4050 Laptop GPU (Ada Lovelace, CC `8.9`, `6140 MiB` total VRAM; `5080 MiB` free) |
| GPU (integrated) | AMD Radeon(TM) Graphics |
| NVIDIA Driver / CUDA | Driver `610.91`, CUDA UMD `13.3` (`nvcc` CUDA Toolkit not installed system-wide) |
| Python | `3.11.6` (64-bit), isolated venv at `<repo-root>\.venv` |
| Disk (`C:`) | `8.61 GiB` free at initial audit; `3.53 GiB` post-install; `3.47 GiB` at final check (`269.29 GiB` total) |
| Disk (`E:`) | `451.23 GiB` free at initial audit; `446.06 GiB` at final check (`533.59 GiB` total) |

System-wide `nvcc` is not required because PyTorch CUDA wheels bundle the required CUDA runtime libraries.

## 3. `C:` Drive Storage Audit (No Files Deleted)

Investigation of the `8.61 GiB → 3.53 GiB` drop on `C:` showed that **pip, uv, Hugging Face, Jupyter, and `.venv` did not write significant data to `C:`**:

- `%LOCALAPPDATA%\pip`: `588.16 MB` (last modified `2026-02-08`, untouched)
- `%LOCALAPPDATA%\uv`: `206.03 MB` (last modified `2026-08-28`, untouched)
- `%USERPROFILE%\.cache\huggingface`: absent (`0 MB`)
- `%USERPROFILE%\.cache`: `1,323.90 MB` (`codex-runtimes` `1,315.27 MB`, last modified `2026-12-12`, untouched)
- `%APPDATA%\jupyter`: `0.01 MB` (only the `intentfit-venv` kernelspec JSON)
- **Primary confirmed cause:** `C:\pagefile.sys` is **`13,414 MB` (`13.10 GiB`) allocated** and was updated on **`2026-12-24 14:08:24`** during low available RAM (`3.66 GiB → 2.43 GiB`). Windows dynamically expanded the pagefile on `C:` under memory pressure.

### Safe Cleanup Opportunities on `C:` (Not Deleted)

| Location | Size | Notes |
| --- | --- | --- |
| `C:\$Recycle.Bin` | `4,358.44 MB` (`160` items) | Empty Recycle Bin manually if unneeded |
| `%LOCALAPPDATA%\Temp` | `4,566.87 MB` | Mostly pre-existing Visual Studio installer temp folders (`ewy5cfxj` `3,414.93 MB`, five `174.38 MB` folders `871.90 MB`, `VS` `71.39 MB`) from Dec 20–23 |
| `%LOCALAPPDATA%\pip` | `588.16 MB` | Safe to purge (`pip cache purge`); future caches live on `E:` |
| `%LOCALAPPDATA%\uv` | `206.03 MB` | Safe to clean (`uv cache clean`); future caches live on `E:` |
| `%LOCALAPPDATA%\CrashDumps` | `144.51 MB` | Old crash dump files from Oct 2026 |

Do **not** manually delete `C:\pagefile.sys` or `%USERPROFILE%\.cache\codex-runtimes` (`1,315.27 MB`). Closing heavy apps/rebooting or moving/adding a pagefile on `E:` via Windows System settings reduces `C:` pagefile pressure safely.

## 4. Persistent Workspace-Specific Storage Configuration (`E:`)

All ML caches, temporary files, datasets, checkpoints, and experiment outputs are routed to `<repo-root>\...` on `E:` via four synchronized, workspace-specific layers (without modifying Microsoft-signed `.venv\Scripts\Activate.ps1` or global user settings):

1. `.env` (gitignored; template in `.env.example`) defines:
   - `HF_HOME` → `.cache\huggingface`
   - `HF_HUB_CACHE` → `.cache\huggingface\hub`
   - `HF_DATASETS_CACHE` → `.cache\huggingface\datasets`
   - `TORCH_HOME` → `.cache\torch`
   - `PIP_CACHE_DIR` → `.cache\pip`
   - `UV_CACHE_DIR` → `.cache\uv`
   - `TMPDIR`, `TEMP`, `TMP` → `.cache\tmp`
   - `INTENTFIT_CHECKPOINTS_DIR` → `checkpoints`
   - `INTENTFIT_OUTPUTS_DIR` → `outputs`
   - `INTENTFIT_DATA_DIR` → `data`
2. `scripts/env_config.py` (stdlib-only) loads `.env`, creates missing directories, overrides inherited `TEMP`/`TMP`, resets `tempfile.tempdir`, and is imported before ML libraries by scripts and notebooks.
3. Registered Jupyter kernelspec (`intentfit-venv`) embeds the same `env` mapping in its `kernel.json` so notebooks start with `E:` paths already active.
4. `scripts/activate.ps1` wraps `.venv\Scripts\Activate.ps1` and exports `.env` into interactive PowerShell sessions.

`TRANSFORMERS_CACHE` was intentionally omitted because `transformers` v5 uses `HF_HOME` / `HF_HUB_CACHE`.

## 5. Virtual Environment & Technical Decisions

- **Isolated environment (`python -m venv .venv`):** Placed on `E:` inside the repository (gitignored) for portability without requiring Conda.
- **PyTorch wheel (`torch==2.11.0+cu128`):** Installed explicitly from `https://download.pytorch.org/whl/cu128` first so PyPI did not override it with a newer CPU-only wheel (`2.16.0`). `cu128` supports the RTX 4050 (CC `8.9`) and driver `610.91` (`CUDA UMD 13.3`) with broader driver compatibility across team machines than `cu130`.
- **Lean NLP dependencies:** Excluded `torchvision`, `torchaudio`, `ipywidgets`, and unused training/tracking tooling. Used `jupyterlab` + `ipykernel` rather than the larger `jupyter` metapackage.
- **Existing verified dependencies preserved unchanged** during finalization.

| Package | Version |
| --- | --- |
| `torch` | `2.11.0+cu128` |
| `transformers` | `5.27.1` |
| `datasets` | `5.2.0` |
| `scikit-learn` | `1.9.1` |
| `pandas` | `3.1.2` |
| `numpy` | `2.4.6` |
| `matplotlib` | `3.11.2` |
| `jupyterlab` | `4.7.0` |
| `ipykernel` | `7.4.0` |
| `huggingface_hub` | `2.8.0` |
| `tokenizers` | `0.23.3` |
| `safetensors` | `0.8.0` |
| `pyarrow` | `27.0.0` |
| `scipy` | `1.17.1` |
| `psutil` | `7.2.2` |

Full transitive freeze: `requirements-lock.txt`. Direct dependencies: `requirements.txt`.

## 6. Official Organizer Clarification & Mandatory Resources

No organizer-prepared checkpoints, custom dataset splits, or baseline scores will be distributed. Externally fine-tuned BANKING77 models are **not** used and were **not** downloaded.

Mandatory resources (cached on `E:`, `257.67 MB` total in `.cache\huggingface`):

- **Dataset:** `PolyAI/banking77` (`https://huggingface.co/datasets/PolyAI/banking77`)
  - Splits: `train` (`10,003` rows), `test` (`3,080` rows), columns `['text', 'label']`, `77` intent classes
- **Base model & tokenizer:** `distilbert/distilbert-base-uncased` (`https://huggingface.co/distilbert/distilbert-base-uncased`)
  - Architecture: `DistilBertModel` (`hidden_size=768`, `num_layers=6`, `66,362,880` encoder parameters)
  - Tokenizer: `BertTokenizer` (`vocab_size=30,522`)

The 5 `UNEXPECTED` keys (`vocab_transform.*`, `vocab_layer_norm.*`, `vocab_projector.bias`) printed by `AutoModel.from_pretrained` are the pretrained masked-LM head weights, which `DistilBertModel` normally ignores.

**Data discipline for later phases:** Create validation data exclusively from the public `train` split (`10,003` rows) and reserve the public `test` split (`3,080` rows) strictly for final evaluation.

## 7. Verification Results

- `scripts/fetch_base_resources.py` (fresh subprocess with `HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, `local_files_only=True`): **PASSED**
  - `PolyAI/banking77` loaded offline from `<repo-root>\.cache\huggingface\datasets`
  - `distilbert/distilbert-base-uncased` config, tokenizer, and model loaded offline from `<repo-root>\.cache\huggingface\hub`
- `scripts/verify_env.py`: **PASSED**
  - All 12 workspace storage env vars, `tempfile.gettempdir()`, `huggingface_hub.constants.HF_HUB_CACHE`, and `datasets.config.HF_DATASETS_CACHE` resolved to `E:`
  - `torch.cuda.is_available() == True`, CUDA `12.8`, cuDNN `91900`, `64x64` `float32` matmul smoke test on `cuda:0` + NumPy interop OK
  - Both mandatory resources reported `PRESENT` in `.cache\huggingface`
- `scripts/activate.ps1` (fresh PowerShell session): **PASSED** (exported all workspace `E:` env vars)
- `%USERPROFILE%\.cache\huggingface`: confirmed absent (`False`)
- `git check-ignore -v`: confirmed `.env`, `.venv/`, `.cache/`, `checkpoints/`, `outputs/`, and `data/` are all ignored.
- `pip check` (unchanged environment): **No broken requirements found.**
- `notebooks/00_environment_check.ipynb`: **PASSED** (executed end-to-end via `intentfit-venv` kernel, exit code `0`, confirming workspace `.env` and `E:` cache paths load inside notebooks)

## 8. Remaining Limitations

1. **Low free space on `C:` (`3.47 GiB` free):** Driven primarily by the Windows-managed `13.10 GiB` pagefile plus pre-existing Recycle Bin / Visual Studio temp files (~`9.6 GiB` safely reclaimable once reviewed by the user).
2. **Low available RAM (`2.43 GiB` / `15.29 GiB`):** Close heavy background applications before Phase 1+.
3. **6 GB VRAM ceiling (RTX 4050 Laptop GPU):** Appropriate for DistilBERT with modest batch sizes and mixed precision.
4. **Slow download throughput:** Keep `.cache/huggingface` intact on `E:` for offline reuse.
5. **System-wide `nvcc` absent:** Only relevant if compiling custom CUDA C++ extensions later.

## 9. Recommended Next Steps (Phase 1)

1. Optionally free space on `C:` using the safe cleanup list in Section 3 (Recycle Bin, old VS installer temp folders, old `pip`/`uv` caches, old crash dumps).
2. Decide when to commit the Phase 0 files (`.env.example`, `docs/`, `notebooks/`, `requirements.txt`, `requirements-lock.txt`, `scripts/`).
3. Begin **Phase 1 (Data & Base Model Inspection):** analyze `PolyAI/banking77` train split class distribution, text lengths, duplicates/noise, and label names while keeping the `test` split untouched.
