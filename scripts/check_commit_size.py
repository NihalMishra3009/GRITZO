"""Check staged Git commit size against organizer bulk-commit thresholds.

Default thresholds:
- 600 total changed lines (insertions + deletions across non-binary files)
- 20 staged files

Blocks commits reaching either threshold unless ``ALLOW_LARGE_COMMIT=1`` is
explicitly set in the environment, in which case it prints a transparent
warning and exits 0. Contributors should document genuinely large cohesive
commits in the commit message rather than artificially splitting changes.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass

DEFAULT_MAX_LINES = 600
DEFAULT_MAX_FILES = 20


@dataclass(frozen=True)
class FileStat:
    path: str
    insertions: int
    deletions: int
    is_binary: bool

    @property
    def total_lines(self) -> int:
        return 0 if self.is_binary else self.insertions + self.deletions


@dataclass(frozen=True)
class CommitSizeReport:
    files: list[FileStat]
    file_count: int
    binary_count: int
    insertions: int
    deletions: int
    total_changed_lines: int
    exceeds_lines: bool
    exceeds_files: bool

    @property
    def exceeds_threshold(self) -> bool:
        return self.exceeds_lines or self.exceeds_files


def parse_numstat(output: str) -> list[FileStat]:
    """Parse ``git diff --cached --numstat`` stdout into structured file stats."""
    stats: list[FileStat] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split("\t", 2)
        if len(parts) != 3:
            continue
        ins_s, del_s, path = parts
        if ins_s == "-" or del_s == "-":
            stats.append(FileStat(path=path, insertions=0, deletions=0, is_binary=True))
        else:
            stats.append(
                FileStat(
                    path=path,
                    insertions=int(ins_s),
                    deletions=int(del_s),
                    is_binary=False,
                )
            )
    return stats


def evaluate_commit_size(
    files: list[FileStat],
    *,
    max_lines: int = DEFAULT_MAX_LINES,
    max_files: int = DEFAULT_MAX_FILES,
) -> CommitSizeReport:
    """Summarize staged stats and check whether thresholds are reached."""
    insertions = sum(f.insertions for f in files)
    deletions = sum(f.deletions for f in files)
    total_lines = insertions + deletions
    binary_count = sum(1 for f in files if f.is_binary)
    file_count = len(files)
    return CommitSizeReport(
        files=files,
        file_count=file_count,
        binary_count=binary_count,
        insertions=insertions,
        deletions=deletions,
        total_changed_lines=total_lines,
        exceeds_lines=total_lines >= max_lines,
        exceeds_files=file_count >= max_files,
    )


def _read_staged_numstat() -> str:
    proc = subprocess.run(
        ["git", "diff", "--cached", "--numstat"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return proc.stdout


def _format_report(report: CommitSizeReport, *, max_lines: int, max_files: int) -> str:
    lines = [
        f"Staged changes: {report.file_count} file(s) "
        f"({report.binary_count} binary), "
        f"+{report.insertions} / -{report.deletions} "
        f"({report.total_changed_lines} changed lines).",
        f"Thresholds: >= {max_lines} changed lines OR >= {max_files} files.",
        "Files:",
    ]
    for f in report.files:
        detail = "binary" if f.is_binary else f"+{f.insertions}/-{f.deletions}"
        lines.append(f"  - {f.path} ({detail})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-lines", type=int, default=DEFAULT_MAX_LINES)
    parser.add_argument("--max-files", type=int, default=DEFAULT_MAX_FILES)
    args = parser.parse_args(argv)

    try:
        raw = _read_staged_numstat()
    except subprocess.CalledProcessError as exc:
        print(f"[commit-size] Failed to inspect staged diff: {exc}", file=sys.stderr)
        return 1

    files = parse_numstat(raw)
    report = evaluate_commit_size(files, max_lines=args.max_lines, max_files=args.max_files)
    if not report.exceeds_threshold:
        print(
            f"[commit-size] OK: {report.file_count} file(s), "
            f"{report.total_changed_lines} changed line(s)."
        )
        return 0

    allow_override = os.environ.get("ALLOW_LARGE_COMMIT", "").strip() == "1"
    body = _format_report(report, max_lines=args.max_lines, max_files=args.max_files)
    guidance = (
        "Do NOT artificially split cohesive changes solely to bypass monitoring.\n"
        "If this commit is a genuinely cohesive unit, document the reason in the commit\n"
        "message and re-run with ALLOW_LARGE_COMMIT=1."
    )

    if allow_override:
        print("[commit-size] WARNING: Large commit override enabled (ALLOW_LARGE_COMMIT=1).")
        print(body)
        print(guidance)
        return 0

    print("[commit-size] BLOCKED: Staged commit reaches bulk-commit threshold.", file=sys.stderr)
    print(body, file=sys.stderr)
    print(guidance, file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
