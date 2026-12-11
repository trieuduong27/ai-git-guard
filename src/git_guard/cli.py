"""Typer CLI entry point for AI Git Guard."""

from __future__ import annotations

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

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
    except NotAGitRepoError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc
    except GitError as exc:
        console.print(f"[bold red]Git Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    config_path = repo_root / CONFIG_FILENAME
    if config_path.exists() and not force:
        console.print(
            f"[yellow]{CONFIG_FILENAME} already exists at {config_path}.[/yellow] "
            "Use [bold]--force[/bold] to overwrite."
        )
        raise typer.Exit(code=0)

    config_path.write_text(
        render_default_config_yaml(),
        encoding="utf-8",
        newline="\n",
    )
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
    """Inspect git diff, filter noise/binary files, and display reviewable changes."""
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

    parsed_files = parse_diff(raw_diff)
    result = filter_diffs(parsed_files, config.get_effective_ignore_patterns())

    mode_label = "staged + unstaged (--all)" if all_changes else "staged (--staged)"
    console.print(
        Panel.fit(
            f"[bold cyan]AI Git Guard[/bold cyan]  •  "
            f"Repo: [bold]{repo_root.name}[/bold]  •  "
            f"Branch: [bold green]{branch}[/bold green]  •  "
            f"Scope: {mode_label}",
            border_style="cyan",
        )
    )

    if not result.included:
        console.print(
            "[yellow]All changed files were filtered out (binary or ignored). "
            "Nothing to review.[/yellow]"
        )
    else:
        table = Table(title="Reviewable Files", show_lines=False)
        table.add_column("File", style="bold white", overflow="fold")
        table.add_column("Status", style="cyan", justify="center")
        table.add_column("+Added", style="green", justify="right")
        table.add_column("-Deleted", style="red", justify="right")

        total_added = 0
        total_deleted = 0
        for item in result.included:
            total_added += item.additions
            total_deleted += item.deletions
            display_path = (
                f"{item.old_path} -> {item.path}"
                if item.status == "renamed" and item.old_path
                else item.path
            )
            table.add_row(
                display_path,
                item.status,
                f"+{item.additions}",
                f"-{item.deletions}",
            )

        console.print(table)
        console.print(
            f"[bold]Summary:[/bold] {len(result.included)} file(s) ready for review "
            f"([green]+{total_added}[/green] / [red]-{total_deleted}[/red])."
        )

    if result.excluded:
        console.print(
            f"[dim]Skipped {len(result.excluded)} file(s): "
            + ", ".join(f"{f.path} [{f.reason}]" for f in result.excluded)
            + "[/dim]"
        )
