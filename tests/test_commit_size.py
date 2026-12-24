"""Unit tests for the workspace commit-size pre-commit checker."""

from __future__ import annotations

import check_commit_size as ccs


def test_parse_numstat_handles_text_and_binary_entries() -> None:
    sample = "12\t3\tscripts/a.py\n-\t-\tdocs/assets/plot.png\n\n0\t5\tREADME.md\n"
    stats = ccs.parse_numstat(sample)

    assert len(stats) == 3
    assert stats[0].total_lines == 15
    assert stats[1].is_binary is True
    assert stats[1].total_lines == 0
    assert stats[2].deletions == 5


def test_evaluate_commit_size_exact_thresholds() -> None:
    ok_files = [ccs.FileStat("a.py", 500, 99, False)]
    assert not ccs.evaluate_commit_size(ok_files).exceeds_threshold

    line_hit = [ccs.FileStat("a.py", 500, 100, False)]
    report_lines = ccs.evaluate_commit_size(line_hit)
    assert report_lines.exceeds_lines is True
    assert report_lines.exceeds_files is False
    assert report_lines.total_changed_lines == 600

    file_hit = [ccs.FileStat(f"f{i}.png", 0, 0, True) for i in range(20)]
    report_files = ccs.evaluate_commit_size(file_hit)
    assert report_files.exceeds_files is True
    assert report_files.exceeds_lines is False
    assert report_files.binary_count == 20
    assert report_files.total_changed_lines == 0


def test_main_blocks_without_override_and_warns_with_override(monkeypatch, capsys) -> None:
    monkeypatch.setattr(ccs, "_read_staged_numstat", lambda: "400\t250\tbig.py\n")
    monkeypatch.delenv("ALLOW_LARGE_COMMIT", raising=False)
    assert ccs.main([]) == 1
    assert "BLOCKED" in capsys.readouterr().err

    monkeypatch.setenv("ALLOW_LARGE_COMMIT", "1")
    assert ccs.main([]) == 0
    assert "WARNING" in capsys.readouterr().out


def test_main_allows_small_commits(monkeypatch, capsys) -> None:
    monkeypatch.setattr(ccs, "_read_staged_numstat", lambda: "10\t2\tsmall.py\n")
    assert ccs.main([]) == 0
    assert "OK" in capsys.readouterr().out
