"""Rich terminal rendering for AI Git Guard reports."""

from __future__ import annotations

from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from git_guard.diff_parser import ExcludedFile, FileDiff
from git_guard.secret_scanner import SecretFinding
from git_guard.token_manager import BatchPlan


def render_header(console: Console, repo_root: Path, branch: str, scope: str) -> None:
    console.print(
        Panel.fit(
            f"[bold cyan]AI Git Guard[/bold cyan]  •  "
            f"Repo: [bold]{repo_root.name}[/bold]  •  "
            f"Branch: [bold green]{branch}[/bold green]  •  "
            f"Scope: {scope}",
            border_style="cyan",
        )
    )


def render_files(
    console: Console,
    files: list[FileDiff],
    token_counts: dict[str, int],
    skipped_paths: set[str],
) -> None:
    table = Table(title="Reviewable Files")
    table.add_column("File", style="bold white", overflow="fold")
    table.add_column("Status", style="cyan", justify="center")
    table.add_column("+Added", style="green", justify="right")
    table.add_column("-Deleted", style="red", justify="right")
    table.add_column("Tokens", style="magenta", justify="right")

    total_added = total_deleted = 0
    for item in files:
        total_added += item.additions
        total_deleted += item.deletions
        display_path = (
            f"{item.old_path} -> {item.path}"
            if item.status == "renamed" and item.old_path
            else item.path
        )
        tokens = f"{token_counts.get(item.path, 0):,}"
        if item.path in skipped_paths:
            tokens = f"[yellow]{tokens} (too large)[/yellow]"
        table.add_row(display_path, item.status, f"+{item.additions}", f"-{item.deletions}", tokens)

    console.print(table)
    console.print(
        f"[bold]Summary:[/bold] {len(files)} file(s) "
        f"([green]+{total_added}[/green] / [red]-{total_deleted}[/red])."
    )


def render_excluded(console: Console, excluded: list[ExcludedFile]) -> None:
    if excluded:
        console.print(
            f"[dim]Filtered out {len(excluded)} file(s): "
            + ", ".join(f"{f.path} [{f.reason}]" for f in excluded)
            + "[/dim]"
        )


def render_secret_findings(console: Console, findings: list[SecretFinding]) -> None:
    if not findings:
        console.print("[bold green]✔ Secret scan:[/bold green] no secrets detected.")
        return

    table = Table(title="[bold red]Secret Scan — CRITICAL[/bold red]", border_style="red")
    table.add_column("Severity", style="bold white on red", justify="center")
    table.add_column("File", style="bold", overflow="fold")
    table.add_column("Line", justify="right")
    table.add_column("Type")
    table.add_column("Preview", style="dim")
    for finding in findings:
        table.add_row(
            finding.severity,
            finding.file,
            str(finding.line) if finding.line is not None else "-",
            finding.description,
            finding.masked_preview,
        )
    console.print(table)
    console.print(
        "[red]Secrets were replaced with [bold][REDACTED_SECRET][/bold] "
        "and will never be sent to the LLM.[/red]"
    )


def render_batch_plan(console: Console, plan: BatchPlan, max_tokens: int, tiktoken_used: bool) -> None:
    method = "tiktoken" if tiktoken_used else "estimate len/4"
    if plan.batches:
        mode = "single request" if plan.is_single_request else f"{len(plan.batches)} batches"
        console.print(
            f"[bold]Token budget:[/bold] {plan.total_tokens:,} tokens → {mode} "
            f"(limit {max_tokens:,}/request, {plan.budget:,} for diff; counted via {method})."
        )
        if not plan.is_single_request:
            for index, batch in enumerate(plan.batches, start=1):
                console.print(
                    f"  [dim]Batch {index}: {len(batch.files)} file(s), {batch.tokens:,} tokens[/dim]"
                )
    for skipped in plan.skipped:
        console.print(
            f"[yellow]⚠ Skipping AI review of {skipped.path}: "
            f"{skipped.tokens:,} tokens exceeds the per-request budget ({plan.budget:,}).[/yellow]"
        )
