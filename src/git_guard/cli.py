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
from git_guard.reporter import (
    render_batch_plan,
    render_excluded,
    render_files,
    render_header,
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
) -> None:
    """Scan changes: filter noise, detect secrets locally, and plan token batches."""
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

    if scan.has_secrets and config.strict:
        console.print(
            "[bold red]Strict mode:[/bold red] secrets detected — AI review is disabled for this run."
        )

    if scan.has_secrets and config.block_on_critical:
        console.print(
            "[bold red]✖ Blocked:[/bold red] CRITICAL secret(s) found. "
            "Remove them (or bypass with [bold]git commit --no-verify[/bold])."
        )
        raise typer.Exit(code=1)
