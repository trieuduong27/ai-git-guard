"""Typer CLI entry point for AI Git Guard."""

from __future__ import annotations

import typer
from rich.console import Console

from git_guard import __version__
from git_guard.config import (
    CONFIG_FILENAME,
    ConfigError,
    load_config,
    render_default_config_yaml,
)
from git_guard.diff_parser import filter_diffs, parse_diff
from git_guard.git_utils import (
    GitError,
    NotAGitRepoError,
    get_current_branch,
    get_git_diff,
    get_repo_root,
)
from git_guard.llm_client import build_review_report, review_batches
from git_guard.reporter import (
    render_batch_plan,
    render_dry_run_notice,
    render_excluded,
    render_files,
    render_header,
    render_review_report,
    render_secret_findings,
)
from git_guard.secret_scanner import scan_diffs
from git_guard.token_manager import count_tokens, plan_batches, using_tiktoken

app = typer.Typer(
    name="git-guard",
    help="AI Git Guard — Local CLI gatekeeper for git commits and Pull Requests.",
    no_args_is_help=True,
)
console = Console()


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"ai-git-guard {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        "-v",
        help="Show the AI Git Guard version and exit.",
        callback=_version_callback,
        is_eager=True,
    ),
) -> None:
    """AI Git Guard CLI."""


@app.command()
def init(
    force: bool = typer.Option(
        False,
        "--force",
        "-f",
        help="Overwrite existing .gitguard.yaml if present.",
    ),
) -> None:
    """Create a default .gitguard.yaml configuration file in the repository root."""
    try:
        repo_root = get_repo_root()
    except GitError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    config_path = repo_root / CONFIG_FILENAME
    if config_path.exists() and not force:
        console.print(
            f"[yellow]{CONFIG_FILENAME} already exists at {config_path}.[/yellow] "
            "Use [bold]--force[/bold] to overwrite."
        )
        raise typer.Exit(code=0)

    config_path.write_text(render_default_config_yaml(), encoding="utf-8", newline="\n")
    console.print(f"[bold green]Created[/bold green] {config_path}")


@app.command()
def check(
    all_changes: bool = typer.Option(
        False,
        "--all",
        "-a",
        help="Check both staged and unstaged changes (instead of staged only).",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Run filtering, secret scan, and token estimation without calling the LLM.",
    ),
) -> None:
    """Scan changes: filter noise, detect secrets locally, plan batches, and run AI review."""
    try:
        repo_root = get_repo_root()
        branch = get_current_branch(cwd=repo_root)
        config = load_config(repo_root=repo_root)
        raw_diff = get_git_diff(staged_only=not all_changes, context_lines=3, cwd=repo_root)
    except NotAGitRepoError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc
    except (GitError, ConfigError) as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    if not raw_diff.strip():
        if all_changes:
            console.print("[yellow]No changes detected in the working tree.[/yellow]")
        else:
            console.print(
                "[yellow]No staged changes found.[/yellow] "
                "Stage files with [bold]git add[/bold] or run "
                "[bold]git-guard check --all[/bold] to include unstaged changes."
            )
        raise typer.Exit(code=0)

    # 1-2. Git + Filter layers
    filtered = filter_diffs(parse_diff(raw_diff), config.get_effective_ignore_patterns())
    scope = "staged + unstaged (--all)" if all_changes else "staged (--staged)"
    render_header(console, repo_root, branch, scope)

    if not filtered.included:
        console.print(
            "[yellow]All changed files were filtered out (binary or ignored). "
            "Nothing to review.[/yellow]"
        )
        render_excluded(console, filtered.excluded)
        raise typer.Exit(code=0)

    # 3. Secret Guard layer (offline, always before any LLM call)
    scan = scan_diffs(filtered.included)

    # 4. Token Manager layer (operates on REDACTED content only)
    plan = plan_batches(scan.redacted_files, config.max_tokens_per_request)
    token_counts = {fd.path: count_tokens(fd.diff_content) for fd in scan.redacted_files}
    skipped_paths = {s.path for s in plan.skipped}

    render_files(console, filtered.included, token_counts, skipped_paths)
    render_excluded(console, filtered.excluded)
    render_secret_findings(console, scan.findings)
    render_batch_plan(console, plan, config.max_tokens_per_request, using_tiktoken())

    if dry_run:
        render_dry_run_notice(console, plan, config)
        if scan.has_secrets and config.block_on_critical:
            console.print(
                "[bold red]✖ Blocked:[/bold red] CRITICAL secret(s) found. "
                "Remove them (or bypass with [bold]git commit --no-verify[/bold])."
            )
            raise typer.Exit(code=1)
        raise typer.Exit(code=0)

    # 5. LLM Reviewer layer
    batch_results = []
    llm_skipped_reason: str | None = None

    if scan.has_secrets and config.strict:
        llm_skipped_reason = "Strict mode is enabled and secrets were detected."
        console.print(
            "[bold red]Strict mode:[/bold red] secrets detected — AI review is disabled for this run."
        )
    elif not plan.batches:
        llm_skipped_reason = "All changed files exceeded the per-request token budget."
    else:
        batch_label = (
            "1 request" if len(plan.batches) == 1 else f"{len(plan.batches)} batches"
        )
        with console.status(
            f"[cyan]Reviewing code with {config.provider}/{config.model} ({batch_label})...[/cyan]"
        ):
            batch_results = review_batches(plan.batches, config, repo_root=repo_root)

    # 6. Merge & Render report
    report = build_review_report(
        repo_name=repo_root.name,
        branch_name=branch,
        config=config,
        files_checked=len(filtered.included),
        scan=scan,
        plan=plan,
        batch_results=batch_results,
        llm_skipped_reason=llm_skipped_reason,
    )
    render_review_report(console, report, config.min_safety_score)

    if report.critical_count > 0 and config.block_on_critical:
        console.print(
            "[bold red]✖ Blocked:[/bold red] CRITICAL issue(s) found. "
            "Fix them (or bypass with [bold]git commit --no-verify[/bold])."
        )
        raise typer.Exit(code=1)

    if report.safety_score is not None and report.safety_score < config.min_safety_score:
        console.print(
            f"[bold red]✖ Blocked:[/bold red] safety score {report.safety_score}/100 "
            f"is below minimum threshold ({config.min_safety_score}). "
            "Address the issues above (or bypass with [bold]git commit --no-verify[/bold])."
        )
        raise typer.Exit(code=1)