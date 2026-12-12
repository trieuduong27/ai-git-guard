"""End-to-end tests for `git-guard check` inside a throwaway Git repository."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from git_guard.cli import app
from git_guard.models import BatchResult, LLMReviewResponse, TokenUsage

runner = CliRunner()
FAKE_GOOGLE = "AIza" + "Q" * 35


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def _mock_clean_review(batches, config, repo_root=None) -> list[BatchResult]:
    return [
        BatchResult(
            index=idx,
            files=[fd.path for fd in batch.files],
            response=LLMReviewResponse(
                safety_score=95,
                summary="Changes look clean.",
                issues=[],
                suggested_commit_message="chore: update files",
            ),
            usage=TokenUsage(
                input_tokens=120,
                output_tokens=45,
                total_tokens=165,
                estimated_cost_usd=0.00005,
            ),
        )
        for idx, batch in enumerate(batches, start=1)
    ]


@pytest.fixture()
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "Test")
    _git(tmp_path, "config", "core.autocrlf", "false")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GIT_GUARD_DB_PATH", str(tmp_path / "test_history.db"))
    monkeypatch.setattr("git_guard.cli.review_batches", _mock_clean_review)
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
    assert "95/100" in result.output
    assert "165" in result.output


def test_check_blocks_on_secret(repo: Path) -> None:
    (repo / "settings.py").write_text(f"KEY = '{FAKE_GOOGLE}'\n", encoding="utf-8")
    _git(repo, "add", ".")

    result = runner.invoke(app, ["check"])
    assert result.exit_code == 1
    assert "CRITICAL" in result.output
    assert FAKE_GOOGLE not in result.output


def test_check_secret_not_blocking_when_disabled(repo: Path) -> None:
    (repo / ".gitguard.yaml").write_text(
        "block_on_critical: false\nmin_safety_score: 0\n",
        encoding="utf-8",
    )
    (repo / "settings.py").write_text(f"KEY = '{FAKE_GOOGLE}'\n", encoding="utf-8")
    _git(repo, "add", "settings.py")

    result = runner.invoke(app, ["check"])
    assert result.exit_code == 0
    assert "CRITICAL" in result.output


def test_check_blocks_on_low_safety_score(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _low_score_review(batches, config, repo_root=None) -> list[BatchResult]:
        return [
            BatchResult(
                index=1,
                files=[fd.path for fd in batches[0].files],
                response=LLMReviewResponse(
                    safety_score=40,
                    summary="Risky SQL query.",
                    issues=[],
                    suggested_commit_message="fix: risky change",
                ),
            )
        ]

    monkeypatch.setattr("git_guard.cli.review_batches", _low_score_review)
    (repo / "db.py").write_text("query = 'SELECT * FROM users'\n", encoding="utf-8")
    _git(repo, "add", "db.py")

    result = runner.invoke(app, ["check"])
    assert result.exit_code == 1
    assert "40/100" in result.output


def test_check_handles_llm_error_gracefully(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _failed_review(batches, config, repo_root=None) -> list[BatchResult]:
        return [BatchResult(index=1, files=["a.py"], error="API timeout")]

    monkeypatch.setattr("git_guard.cli.review_batches", _failed_review)
    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", "a.py")

    result = runner.invoke(app, ["check"])
    assert result.exit_code == 0
    assert "N/A" in result.output
    assert "API timeout" in result.output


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