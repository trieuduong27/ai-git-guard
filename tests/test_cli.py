"""End-to-end tests for `git-guard check` inside a throwaway Git repository."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from git_guard.cli import app

runner = CliRunner()
FAKE_GOOGLE = "AIza" + "Q" * 35


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture()
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "Test")
    _git(tmp_path, "config", "core.autocrlf", "false")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_check_outside_git_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    result = runner.invoke(app, ["check"])
    assert result.exit_code == 1
    assert "not inside a Git repository" in result.output


def test_check_no_staged_changes(repo: Path) -> None:
    result = runner.invoke(app, ["check"])
    assert result.exit_code == 0
    assert "No staged changes" in result.output


def test_check_clean_diff_passes(repo: Path) -> None:
    (repo / "app.py").write_text("print('hi')\n", encoding="utf-8")
    (repo / "package-lock.json").write_text("{}\n", encoding="utf-8")
    _git(repo, "add", ".")

    result = runner.invoke(app, ["check"])
    assert result.exit_code == 0, result.output
    assert "app.py" in result.output
    assert "no secrets detected" in result.output
    assert "Filtered out 1 file" in result.output


def test_check_blocks_on_secret(repo: Path) -> None:
    (repo / "settings.py").write_text(f"KEY = '{FAKE_GOOGLE}'\n", encoding="utf-8")
    _git(repo, "add", ".")

    result = runner.invoke(app, ["check"])
    assert result.exit_code == 1
    assert "CRITICAL" in result.output
    assert FAKE_GOOGLE not in result.output


def test_check_secret_not_blocking_when_disabled(repo: Path) -> None:
    (repo / ".gitguard.yaml").write_text("block_on_critical: false\n", encoding="utf-8")
    (repo / "settings.py").write_text(f"KEY = '{FAKE_GOOGLE}'\n", encoding="utf-8")
    _git(repo, "add", "settings.py")

    result = runner.invoke(app, ["check"])
    assert result.exit_code == 0
    assert "CRITICAL" in result.output


def test_check_all_includes_unstaged(repo: Path) -> None:
    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "init")
    (repo / "a.py").write_text("x = 2\n", encoding="utf-8")

    assert "No staged changes" in runner.invoke(app, ["check"]).output
    result = runner.invoke(app, ["check", "--all"])
    assert result.exit_code == 0
    assert "a.py" in result.output


def test_init_creates_config(repo: Path) -> None:
    result = runner.invoke(app, ["init"])
    assert result.exit_code == 0
    content = (repo / ".gitguard.yaml").read_bytes()
    assert b"provider: gemini" in content
    assert b"\r\n" not in content
