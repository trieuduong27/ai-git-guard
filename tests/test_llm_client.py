"""Unit tests for LLM client, safety_score aggregation, and --dry-run CLI flow."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from git_guard.cli import app
from git_guard.config import GitGuardConfig
from git_guard.diff_parser import FileDiff
from git_guard.llm_client import (
    _parse_llm_json,
    build_review_report,
    build_system_prompt,
    compute_safety_score,
    estimate_cost_usd,
    load_project_rules,
    review_single_batch,
)
from git_guard.models import (
    BatchResult,
    Category,
    LLMReviewResponse,
    ReviewIssue,
    Severity,
    TokenUsage,
)
from git_guard.secret_scanner import ScanResult, SecretFinding
from git_guard.token_manager import Batch, BatchPlan

runner = CliRunner()


def _sample_response(score: int = 92, summary: str = "Clean change.") -> LLMReviewResponse:
    return LLMReviewResponse(
        safety_score=score,
        summary=summary,
        issues=[],
        suggested_commit_message="feat(core): add helper function",
    )


def test_parse_llm_json_strips_markdown_fences() -> None:
    raw = """```json
    {
      "safety_score": 88,
      "summary": "Refactored parser.",
      "issues": [
        {
          "file": "app.py",
          "line": 12,
          "severity": "med",
          "category": "dead_code",
          "message": "Unused variable tmp.",
          "suggestion": "Remove tmp."
        }
      ],
      "suggested_commit_message": "refactor(parser): clean up helper"
    }
    ```"""
    parsed = _parse_llm_json(raw)
    assert parsed.safety_score == 88
    assert len(parsed.issues) == 1
    assert parsed.issues[0].severity == Severity.MEDIUM
    assert parsed.issues[0].category == Category.DEAD_CODE


def test_compute_safety_score_multi_batch_takes_min() -> None:
    results = [
        BatchResult(index=1, files=["a.py"], response=_sample_response(95)),
        BatchResult(index=2, files=["b.py"], response=_sample_response(68)),
    ]
    assert compute_safety_score(results, secret_count=0) == 68


def test_compute_safety_score_caps_on_secrets() -> None:
    results = [BatchResult(index=1, files=["a.py"], response=_sample_response(95))]
    assert compute_safety_score(results, secret_count=1) == 20
    assert compute_safety_score(results, secret_count=2) == 0


def test_compute_safety_score_on_llm_error() -> None:
    failed = [BatchResult(index=1, files=["a.py"], error="Network timeout")]
    assert compute_safety_score(failed, secret_count=0) is None
    assert compute_safety_score(failed, secret_count=1) == 0


def test_estimate_cost_usd() -> None:
    assert estimate_cost_usd("ollama", "qwen2.5-coder", 5000, 1000) == 0.0
    cost = estimate_cost_usd("gemini", "gemini-2.5-flash", 1_000_000, 1_000_000)
    assert cost == 0.75
    assert estimate_cost_usd("openai", "unknown-custom-model", 1000, 500) is None


def test_load_project_rules_and_prompt_injection(tmp_path: Path) -> None:
    (tmp_path / "rules.md").write_text("- Never use print() in production.", encoding="utf-8")
    rules = load_project_rules(tmp_path, "rules.md")
    assert rules is not None
    prompt = build_system_prompt(rules)
    assert "Never use print() in production." in prompt


def test_review_single_batch_missing_api_key(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    batch = Batch(
        files=[FileDiff(path="a.py", status="modified", diff_content="+x = 1", additions=1)],
        tokens=10,
    )
    result = review_single_batch(batch, 1, GitGuardConfig(provider="gemini"))
    assert not result.ok
    assert result.error is not None
    assert "GEMINI_API_KEY" in result.error


def test_build_review_report_merges_secrets_and_usage() -> None:
    secret = SecretFinding(
        file="config.py",
        line=4,
        rule_id="google_api_key",
        description="Google API Key",
        masked_preview="AIza***1234",
    )
    scan = ScanResult(redacted_files=[], findings=[secret])
    plan = BatchPlan(batches=[], skipped=[], total_tokens=0, budget=7000)
    batch_results = [
        BatchResult(
            index=1,
            files=["config.py"],
            response=LLMReviewResponse(
                safety_score=90,
                summary="Updated config.",
                issues=[
                    ReviewIssue(
                        file="config.py",
                        line=10,
                        severity=Severity.LOW,
                        category=Category.STYLE,
                        message="Minor style issue.",
                        suggestion="Format line.",
                    )
                ],
                suggested_commit_message="chore(config): update settings",
            ),
            usage=TokenUsage(
                input_tokens=400,
                output_tokens=100,
                total_tokens=500,
                estimated_cost_usd=0.00012,
            ),
        )
    ]

    report = build_review_report(
        repo_name="demo",
        branch_name="develop",
        config=GitGuardConfig(),
        files_checked=1,
        scan=scan,
        plan=plan,
        batch_results=batch_results,
    )
    assert report.safety_score == 20
    assert report.critical_count == 1
    assert report.issues[0].severity == Severity.CRITICAL
    assert report.usage.total_tokens == 500
    assert report.suggested_commit_message == "chore(config): update settings"


def test_cli_dry_run_skips_llm(tmp_path: Path, monkeypatch) -> None:
    subprocess.run(["git", "init", "-b", "main"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "dev@example.com"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Dev"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    sample = tmp_path / "hello.py"
    sample.write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
    subprocess.run(["git", "add", "hello.py"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)

    sample.write_text("def greet(name: str):\n    return f'hi {name}'\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    with patch("git_guard.cli.review_batches") as mock_review:
        result = runner.invoke(app, ["check", "--all", "--dry-run"])

    assert result.exit_code == 0
    assert "Dry Run Complete" in result.stdout
    mock_review.assert_not_called()