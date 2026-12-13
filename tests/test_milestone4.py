"""Unit & CLI tests for Milestone 4: SQLite storage, history, usage, pr, and hooks."""

from __future__ import annotations

import subprocess
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from git_guard.cli import app
from git_guard.hooks import (
    HOOK_MARKER,
    HookError,
    install_pre_commit_hook,
    uninstall_pre_commit_hook,
)
from git_guard.models import AuditRecord, ReviewReport, TokenUsage
from git_guard.pr_generator import PRResult
from git_guard.storage import (
    get_audit_record,
    get_usage_stats,
    list_audit_records,
    save_audit_record,
)

runner = CliRunner()


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture()
def repo_with_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    repo = tmp_path / "demo-repo"
    repo.mkdir()
    db_path = tmp_path / "history.db"
    _git(repo, "init", "-b", "main", "-q")
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "Dev")
    _git(repo, "config", "core.autocrlf", "false")
    (repo / "README.md").write_text("# Demo\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "chore: initial commit")
    monkeypatch.chdir(repo)
    monkeypatch.setenv("GIT_GUARD_DB_PATH", str(db_path))
    monkeypatch.setenv("COLUMNS", "160")
    return repo, db_path


def test_storage_save_list_get_and_usage(tmp_path: Path) -> None:
    db_path = tmp_path / "audit.db"
    r1 = ReviewReport(
        timestamp="2026-12-12T10:00:00+00:00",
        repo_name="repo-a",
        branch_name="develop",
        provider="gemini",
        model="gemini-3.5-flash-lite",
        files_checked=2,
        safety_score=90,
        summary="Good.",
        usage=TokenUsage(input_tokens=1000, output_tokens=200, total_tokens=1200, estimated_cost_usd=0.001),
    )
    r2 = ReviewReport(
        timestamp="2026-12-01T08:00:00+00:00",
        repo_name="repo-b",
        branch_name="main",
        provider="openai",
        model="gpt-4o-mini",
        files_checked=1,
        safety_score=75,
        summary="Ok.",
        usage=TokenUsage(input_tokens=500, output_tokens=100, total_tokens=600, estimated_cost_usd=0.0005),
    )
    id1 = save_audit_record(AuditRecord.from_report(r1), db_path=db_path)
    id2 = save_audit_record(AuditRecord.from_report(r2), db_path=db_path)

    assert id1 == 1 and id2 == 2
    fetched = get_audit_record(id1, db_path=db_path)
    assert fetched is not None and fetched.repo_name == "repo-a"

    records = list_audit_records(limit=10, db_path=db_path)
    assert len(records) == 2
    assert records[0].id == 2

    now = datetime(2026, 12, 12, 15, 0, tzinfo=timezone.utc)
    stats = get_usage_stats(db_path=db_path, now=now)
    assert stats.today.runs == 1
    assert stats.today.total_tokens == 1200
    assert stats.last_7_days.runs == 1
    assert stats.last_7_days.total_tokens == 1200
    assert stats.month.runs == 2
    assert stats.month.total_tokens == 1800
    assert len(stats.by_repo) == 2
    assert len(stats.by_model) == 2


def test_install_and_uninstall_pre_commit_hook(repo_with_db: tuple[Path, Path]) -> None:
    repo, _ = repo_with_db
    hook_path = install_pre_commit_hook(repo)
    assert hook_path.exists()
    raw = hook_path.read_bytes()
    assert b"\r\n" not in raw
    assert HOOK_MARKER.encode() in raw
    text = raw.decode("utf-8")
    assert text.index("-m git_guard check") < text.index("command -v git-guard")

    # Custom hook should not be overwritten without force=True
    hook_path.write_text("#!/bin/sh\necho custom\n", encoding="utf-8", newline="\n")
    with pytest.raises(HookError):
        install_pre_commit_hook(repo, force=False)
    with pytest.raises(HookError):
        uninstall_pre_commit_hook(repo)

    install_pre_commit_hook(repo, force=True)
    assert uninstall_pre_commit_hook(repo) is True
    assert not hook_path.exists()
    assert uninstall_pre_commit_hook(repo) is False


def test_cli_history_and_usage(repo_with_db: tuple[Path, Path]) -> None:
    _, db_path = repo_with_db
    report = ReviewReport(
        repo_name="demo-repo",
        branch_name="develop",
        provider="gemini",
        model="gemini-3.5-flash-lite",
        files_checked=3,
        safety_score=88,
        summary="Added feature.",
        usage=TokenUsage(input_tokens=800, output_tokens=150, total_tokens=950, estimated_cost_usd=0.0),
    )
    rec_id = save_audit_record(AuditRecord.from_report(report), db_path=db_path)

    hist = runner.invoke(app, ["history"])
    assert hist.exit_code == 0, hist.output
    assert "demo-repo" in hist.output
    assert "950" in hist.output

    detail = runner.invoke(app, ["history", "--id", str(rec_id)])
    assert detail.exit_code == 0, detail.output
    assert "88/100" in detail.output

    usage_res = runner.invoke(app, ["usage"])
    assert usage_res.exit_code == 0, usage_res.output
    assert "Today (UTC)" in usage_res.output
    assert "Last 7 Days" in usage_res.output
    assert "Budget Progress" in usage_res.output
    assert "Local statistics tracked by AI Git Guard" in usage_res.output
    assert "950" in usage_res.output


def test_cli_pr_dry_run_and_generate(repo_with_db: tuple[Path, Path]) -> None:
    repo, db_path = repo_with_db
    _git(repo, "checkout", "-qb", "feat/login")
    (repo / "auth.py").write_text("def login(user: str) -> bool:\n    return bool(user)\n", encoding="utf-8")
    _git(repo, "add", "auth.py")
    _git(repo, "commit", "-qm", "feat(auth): add login helper")

    dry = runner.invoke(app, ["pr", "--base", "main", "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert "Dry Run Complete" in dry.output

    fake_pr = PRResult(
        base_branch="main",
        current_branch="feat/login",
        markdown="# Add Login Helper\n\n## Summary\nAdds basic login helper.",
        usage=TokenUsage(input_tokens=300, output_tokens=80, total_tokens=380, estimated_cost_usd=0.0),
        commit_count=1,
        files_included=1,
    )
    out_file = repo / "PR_BODY.md"
    with patch("git_guard.cli.generate_pr_description", return_value=fake_pr):
        res = runner.invoke(app, ["pr", "--base", "main", "--output", str(out_file)])

    assert res.exit_code == 0, res.output
    assert out_file.is_file()
    assert "Add Login Helper" in out_file.read_text(encoding="utf-8")
    assert len(list_audit_records(db_path=db_path)) == 1


def test_cli_install_and_uninstall_hook(repo_with_db: tuple[Path, Path]) -> None:
    res_in = runner.invoke(app, ["install-hook"])
    assert res_in.exit_code == 0, res_in.output
    assert "Installed pre-commit hook" in res_in.output

    res_out = runner.invoke(app, ["uninstall-hook"])
    assert res_out.exit_code == 0, res_out.output
    assert "Removed AI Git Guard pre-commit hook" in res_out.output