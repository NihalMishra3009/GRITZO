"""Engineering guardrails: import bans, secret isolation, HMAC privacy, probes & hooks."""

from __future__ import annotations

import ast
import hashlib
import hmac
import json
from pathlib import Path
from types import SimpleNamespace

from backend.privacy import hash_customer_text
from backend.settings import POLICY_PRESET_FILES
from scripts.check_commit_size import (
    DEFAULT_MAX_FILES,
    DEFAULT_MAX_LINES,
    FileStat,
    evaluate_commit_size,
)
from scripts.eval_contrast_ablation import apply_shadow_guard

REPO_ROOT = Path(__file__).resolve().parents[1]

BANNED_IMPORT_PREFIXES = (
    "relevance",
    "scripts.relevance",
    "sentence_transformers",
    "sbert",
    "faiss",
    "chromadb",
    "openai",
    "anthropic",
    "oe_robust",
    "semantic_guardrail",
)

FORBIDDEN_FRONTEND_TOKENS = (
    "ELEVENLABS_API_KEY",
    "VITE_ELEVENLABS",
    "INTENTFIT_HASH_SALT",
    "VITE_HASH_SALT",
)


def _is_banned_module(name: str) -> bool:
    return any(name == p or name.startswith(p + ".") for p in BANNED_IMPORT_PREFIXES)


def test_no_quarantined_or_semantic_override_imports_in_active_paths() -> None:
    targets: list[Path] = []
    targets.extend(sorted((REPO_ROOT / "backend").rglob("*.py")))
    targets.extend(sorted((REPO_ROOT / "scripts" / "routing").rglob("*.py")))
    targets.append(REPO_ROOT / "scripts" / "inference.py")

    violations: list[str] = []
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _is_banned_module(alias.name):
                        rel = path.relative_to(REPO_ROOT)
                        violations.append(f"{rel}:{node.lineno} import {alias.name}")
            elif (
                isinstance(node, ast.ImportFrom)
                and node.module
                and _is_banned_module(node.module)
            ):
                violations.append(
                    f"{path.relative_to(REPO_ROOT)}:{node.lineno} from {node.module}"
                )

    assert not violations, f"Banned quarantined imports found: {violations}"


def test_no_server_secrets_referenced_in_frontend_source() -> None:
    files = list((REPO_ROOT / "frontend" / "src").rglob("*.ts"))
    files.extend((REPO_ROOT / "frontend" / "src").rglob("*.tsx"))
    files.append(REPO_ROOT / "frontend" / "index.html")

    hits: list[str] = []
    for path in files:
        content = path.read_text(encoding="utf-8")
        for token in FORBIDDEN_FRONTEND_TOKENS:
            if token in content:
                hits.append(f"{path.relative_to(REPO_ROOT)} -> {token}")

    assert not hits, f"Server-only secret identifiers found in frontend: {hits}"


def test_privacy_optional_keyed_hmac_salt(monkeypatch) -> None:
    sample = "Debit"
    monkeypatch.delenv("INTENTFIT_HASH_SALT", raising=False)
    plain = hash_customer_text(sample)
    assert plain == hashlib.sha256(sample.encode("utf-8")).hexdigest()
    assert len(plain) == 64

    monkeypatch.setenv("INTENTFIT_HASH_SALT", "demo-salt-123")
    keyed = hash_customer_text(sample)
    expected = hmac.new(b"demo-salt-123", sample.encode("utf-8"), hashlib.sha256).hexdigest()
    assert keyed == expected
    assert len(keyed) == 64
    assert keyed != plain

    other = hash_customer_text(sample, hmac_salt="different-salt")
    assert other != keyed
    assert other != plain


def test_contrast_benchmark_and_shadow_guard_non_blocking() -> None:
    bench_path = REPO_ROOT / "configs" / "contrast_shortcut_benchmark.jsonl"
    shadow_path = REPO_ROOT / "configs" / "policy_contrast_guard.json"
    rows = [
        json.loads(line)
        for line in bench_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) >= 12
    categories = {r["category"] for r in rows}
    assert {"in_scope_banking", "homonym_oos_trap", "ambiguous_stub"} <= categories
    texts = {r["text"] for r in rows}
    assert {"Debit", "Pin", "I want apple", "I want Google"} <= texts

    shadow_cfg = json.loads(shadow_path.read_text(encoding="utf-8"))
    assert shadow_cfg["shadow_only"] is True
    assert shadow_cfg["temperature"] == 1.254235
    assert "policy_contrast_guard.json" not in POLICY_PRESET_FILES.values()

    stub_dec = SimpleNamespace(
        action=SimpleNamespace(value="auto_handle"),
        calibrated_confidence=0.9873,
        top1_top2_margin=0.9862,
        energy=-8.375,
    )
    trap_dec = SimpleNamespace(
        action=SimpleNamespace(value="auto_handle"),
        calibrated_confidence=0.98,
        top1_top2_margin=0.9781,
        energy=-7.3518,
    )
    assert apply_shadow_guard("Debit", stub_dec, shadow_cfg) == "clarify_with_top_k"
    assert apply_shadow_guard("I want apple", trap_dec, shadow_cfg) == "clarify_with_top_k"
    assert (
        apply_shadow_guard(
            "My new debit card arrived today how do I activate it", stub_dec, shadow_cfg
        )
        == "auto_handle"
    )


def test_pre_commit_hook_enforces_bulk_change_limits() -> None:
    hook_path = REPO_ROOT / ".githooks" / "pre-commit"
    assert hook_path.exists()
    hook_text = hook_path.read_text(encoding="utf-8")
    assert "check_commit_size.py" in hook_text

    assert DEFAULT_MAX_LINES == 600
    assert DEFAULT_MAX_FILES == 20

    over_lines = evaluate_commit_size(
        [FileStat(path="a.py", insertions=600, deletions=0, is_binary=False)]
    )
    assert over_lines.exceeds_lines is True
    assert over_lines.exceeds_threshold is True

    over_files = evaluate_commit_size(
        [FileStat(path=f"f{i}.py", insertions=1, deletions=0, is_binary=False) for i in range(20)]
    )
    assert over_files.exceeds_files is True
    assert over_files.exceeds_threshold is True

    clean = evaluate_commit_size(
        [FileStat(path="small.py", insertions=10, deletions=2, is_binary=False)]
    )
    assert clean.exceeds_threshold is False
