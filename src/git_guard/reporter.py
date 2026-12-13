"""Rich terminal rendering for AI Git Guard reports."""

from __future__ import annotations

from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table

from git_guard.config import GitGuardConfig
from git_guard.diff_parser import ExcludedFile, FileDiff
from git_guard.models import AuditRecord, ReviewReport, Severity, TokenUsage
from git_guard.secret_scanner import SecretFinding
from git_guard.storage import UsageStats
from git_guard.token_manager import BatchPlan

_SEVERITY_STYLES: dict[Severity, str] = {
    Severity.CRITICAL: "bold white on red",
    Severity.HIGH: "bold red",
    Severity.MEDIUM: "bold yellow",
    Severity.LOW: "cyan",
}


def render_header(console: Console, repo_root: Path, branch: str, scope: str) -> None:
    console.print(
        Panel.fit(
            f"[bold cyan]AI Git Guard[/bold cyan]  •  "
            f"Repo: [bold]{escape(repo_root.name)}[/bold]  •  "
            f"Branch: [bold green]{escape(branch)}[/bold green]  •  "
            f"Scope: {escape(scope)}",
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
        table.add_row(
            escape(display_path),
            item.status,
            f"+{item.additions}",
            f"-{item.deletions}",
            tokens,
        )

    console.print(table)
    console.print(
        f"[bold]Summary:[/bold] {len(files)} file(s) "
        f"([green]+{total_added}[/green] / [red]-{total_deleted}[/red])."
    )


def render_excluded(console: Console, excluded: list[ExcludedFile]) -> None:
    if excluded:
        console.print(
            f"[dim]Filtered out {len(excluded)} file(s): "
            + ", ".join(f"{escape(f.path)} [{escape(f.reason)}]" for f in excluded)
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
            escape(finding.file),
            str(finding.line) if finding.line is not None else "-",
            escape(finding.description),
            escape(finding.masked_preview),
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
            f"[yellow]⚠ Skipping AI review of {escape(skipped.path)}: "
            f"{skipped.tokens:,} tokens exceeds the per-request budget ({plan.budget:,}).[/yellow]"
        )


def render_dry_run_notice(
    console: Console,
    plan: BatchPlan,
    config: GitGuardConfig,
) -> None:
    batch_count = len(plan.batches)
    batch_label = f"{batch_count} batch" if batch_count == 1 else f"{batch_count} batches"
    console.print(
        Panel.fit(
            f"[bold cyan]Dry Run Complete[/bold cyan] — stopped before calling LLM "
            f"([bold]{escape(config.provider)}/{escape(config.model)}[/bold]).\n"
            f"Estimated diff input: [bold magenta]~{plan.total_tokens:,} tokens[/bold magenta] "
            f"across [bold]{batch_label}[/bold].\n"
            f"[dim]Re-run without --dry-run to perform the AI review.[/dim]",
            border_style="cyan",
        )
    )


def _format_score(score: int | None, min_safety_score: int) -> tuple[str, str]:
    if score is None:
        return "[bold yellow]N/A[/bold yellow]", "yellow"
    if score >= 80:
        return f"[bold green]{score}/100[/bold green]", "green"
    if score >= min_safety_score:
        return f"[bold yellow]{score}/100[/bold yellow]", "yellow"
    return f"[bold red]{score}/100[/bold red]", "red"


def render_token_usage_footer(
    console: Console,
    usage: TokenUsage,
    *,
    today_tokens: int | None = None,
    month_tokens: int | None = None,
) -> None:
    if usage.total_tokens <= 0 and usage.input_tokens <= 0 and usage.output_tokens <= 0:
        return

    parts = [
        f"Tokens: [bold]{usage.input_tokens:,}[/bold] in + "
        f"[bold]{usage.output_tokens:,}[/bold] out = "
        f"[bold magenta]{usage.total_tokens:,}[/bold magenta] total"
    ]
    if today_tokens is not None:
        parts.append(f"Today: {today_tokens:,}")
    if month_tokens is not None:
        parts.append(f"Month: {month_tokens:,}")
    if usage.estimated_cost_usd is not None:
        parts.append(f"~${usage.estimated_cost_usd:.5f}")

    console.print("[dim]" + " | ".join(parts) + "[/dim]")


def render_review_report(
    console: Console,
    report: ReviewReport,
    min_safety_score: int,
    *,
    today_tokens: int | None = None,
    month_tokens: int | None = None,
) -> None:
    """Render the merged AI review report, issues table, commit suggestion, and token footer."""
    score_text, border_color = _format_score(report.safety_score, min_safety_score)

    body_lines = [
        f"[bold]Safety Score:[/bold] {score_text}  "
        f"(min threshold: {min_safety_score})  •  "
        f"[bold]Model:[/bold] {escape(report.provider)}/{escape(report.model)}"
    ]
    if report.summary:
        body_lines.append(f"[bold]Summary:[/bold] {escape(report.summary)}")
    if report.llm_skipped_reason:
        body_lines.append(f"[yellow]AI review skipped:[/yellow] {escape(report.llm_skipped_reason)}")

    console.print(
        Panel(
            "\n".join(body_lines),
            title="[bold]AI Review Report[/bold]",
            border_style=border_color,
        )
    )

    for err in report.llm_errors:
        console.print(f"[bold yellow]⚠ LLM Warning:[/bold yellow] {escape(err)}")

    if report.issues:
        table = Table(title="Detected Issues", show_lines=True)
        table.add_column("Severity", justify="center", no_wrap=True)
        table.add_column("Category", style="bold", no_wrap=True)
        table.add_column("Location", style="cyan", overflow="fold")
        table.add_column("Issue", overflow="fold")
        table.add_column("Suggestion", style="green", overflow="fold")

        for issue in report.issues:
            style = _SEVERITY_STYLES.get(issue.severity, "white")
            location = f"{issue.file}:{issue.line}" if issue.line is not None else issue.file
            table.add_row(
                f"[{style}] {issue.severity.value} [/{style}]",
                escape(issue.category.value),
                escape(location),
                escape(issue.message),
                escape(issue.suggestion) if issue.suggestion else "-",
            )
        console.print(table)
    elif not report.llm_errors and not report.llm_skipped_reason:
        console.print("[bold green]✔ AI Review:[/bold green] no issues found.")

    if report.suggested_commit_message:
        console.print(
            Panel.fit(
                f"[bold green]{escape(report.suggested_commit_message)}[/bold green]",
                title="Suggested Commit Message",
                border_style="green",
            )
        )

    render_token_usage_footer(
        console,
        report.usage,
        today_tokens=today_tokens,
        month_tokens=month_tokens,
    )

def render_budget_warning(
    console: Console,
    today_tokens: int,
    month_tokens: int,
    config: GitGuardConfig,
) -> None:
    """Display a warning when daily or monthly token consumption reaches >= 80%."""
    if config.daily_token_budget > 0:
        pct = (today_tokens / config.daily_token_budget) * 100
        if pct >= 100:
            console.print(
                f"[bold red]⚠ Daily token budget exceeded:[/bold red] "
                f"{today_tokens:,} / {config.daily_token_budget:,} ({pct:.0f}%)."
            )
        elif pct >= 80:
            console.print(
                f"[bold yellow]⚠ Daily token budget warning:[/bold yellow] "
                f"{today_tokens:,} / {config.daily_token_budget:,} ({pct:.0f}%)."
            )

    if config.monthly_token_budget > 0:
        pct = (month_tokens / config.monthly_token_budget) * 100
        if pct >= 100:
            console.print(
                f"[bold red]⚠ Monthly token budget exceeded:[/bold red] "
                f"{month_tokens:,} / {config.monthly_token_budget:,} ({pct:.0f}%)."
            )
        elif pct >= 80:
            console.print(
                f"[bold yellow]⚠ Monthly token budget warning:[/bold yellow] "
                f"{month_tokens:,} / {config.monthly_token_budget:,} ({pct:.0f}%)."
            )


def render_history_table(console: Console, records: list[AuditRecord]) -> None:
    """Render recent audit logs from SQLite."""
    if not records:
        console.print("[yellow]No review history recorded yet.[/yellow]")
        return

    table = Table(title="AI Git Guard — Review History")
    table.add_column("ID", style="dim", justify="right")
    table.add_column("Time", style="cyan", no_wrap=True)
    table.add_column("Repo", style="bold white")
    table.add_column("Branch", style="green")
    table.add_column("Model", style="dim")
    table.add_column("Score", justify="right")
    table.add_column("C/H", justify="center")
    table.add_column("Tokens", style="magenta", justify="right")

    for rec in records:
        ts = rec.timestamp.replace("T", " ")[:16]
        if rec.safety_score is None:
            score_str = "[yellow]N/A[/yellow]"
        elif rec.safety_score >= 80:
            score_str = f"[green]{rec.safety_score}[/green]"
        elif rec.safety_score >= 60:
            score_str = f"[yellow]{rec.safety_score}[/yellow]"
        else:
            score_str = f"[bold red]{rec.safety_score}[/bold red]"

        crit_high = f"{rec.critical_count}/{rec.high_count}"
        if rec.critical_count > 0:
            crit_high = f"[bold red]{crit_high}[/bold red]"

        table.add_row(
            str(rec.id or "-"),
            ts,
            escape(rec.repo_name),
            escape(rec.branch_name),
            escape(f"{rec.provider}/{rec.model}"),
            score_str,
            crit_high,
            f"{rec.total_tokens:,}",
        )
    console.print(table)
    console.print("[dim]Tip: run `git-guard history --id <ID>` to inspect a full saved report.[/dim]")


def _budget_cell(used: int, budget: int) -> str:
    if budget <= 0:
        return "[dim]unlimited[/dim]"
    pct = (used / budget) * 100
    remaining = max(0, budget - used)
    color = "red" if pct >= 100 else ("yellow" if pct >= 80 else "green")
    return f"[{color}]{pct:.1f}%[/{color}] (left: {remaining:,} / {budget:,})"


def render_usage_dashboard(
    console: Console,
    stats: UsageStats,
    config: GitGuardConfig,
    *,
    repo_filter: str | None = None,
) -> None:
    """Render token consumption and budget status."""
    title = "Token Usage & Budget"
    if repo_filter:
        title += f" ({repo_filter})"

    summary_table = Table(title=title)
    summary_table.add_column("Period", style="bold cyan")
    summary_table.add_column("Runs", justify="right")
    summary_table.add_column("Input", justify="right")
    summary_table.add_column("Output", justify="right")
    summary_table.add_column("Total Tokens", style="bold magenta", justify="right")
    summary_table.add_column("Est. Cost", justify="right")
    summary_table.add_column("Budget Status")

    summary_table.add_row(
        "Today (UTC)",
        str(stats.today.runs),
        f"{stats.today.input_tokens:,}",
        f"{stats.today.output_tokens:,}",
        f"{stats.today.total_tokens:,}",
        f"${stats.today.estimated_cost_usd:.5f}",
        _budget_cell(stats.today.total_tokens, config.daily_token_budget),
    )
    summary_table.add_row(
        "Last 7 Days",
        str(stats.last_7_days.runs),
        f"{stats.last_7_days.input_tokens:,}",
        f"{stats.last_7_days.output_tokens:,}",
        f"{stats.last_7_days.total_tokens:,}",
        f"${stats.last_7_days.estimated_cost_usd:.5f}",
        "-",
    )
    summary_table.add_row(
        "This Month",
        str(stats.month.runs),
        f"{stats.month.input_tokens:,}",
        f"{stats.month.output_tokens:,}",
        f"{stats.month.total_tokens:,}",
        f"${stats.month.estimated_cost_usd:.5f}",
        _budget_cell(stats.month.total_tokens, config.monthly_token_budget),
    )
    summary_table.add_row(
        "All Time",
        str(stats.all_time.runs),
        f"{stats.all_time.input_tokens:,}",
        f"{stats.all_time.output_tokens:,}",
        f"{stats.all_time.total_tokens:,}",
        f"${stats.all_time.estimated_cost_usd:.5f}",
        "-",
    )
    console.print(summary_table)

    # Budget progress bars (yellow >= 80%, red >= 100%)
    budget_rows: list[tuple[str, int, int]] = []
    if config.daily_token_budget > 0:
        budget_rows.append(("Daily Budget", stats.today.total_tokens, config.daily_token_budget))
    if config.monthly_token_budget > 0:
        budget_rows.append(("Monthly Budget", stats.month.total_tokens, config.monthly_token_budget))

    if budget_rows:
        bar_table = Table(title="Budget Progress", box=None, pad_edge=False)
        bar_table.add_column("Budget", style="bold cyan", no_wrap=True)
        bar_table.add_column("Progress", width=28)
        bar_table.add_column("Usage", justify="right", no_wrap=True)
        for label, used, limit in budget_rows:
            pct = (used / limit) * 100
            bar_color = "red" if pct >= 100 else ("yellow" if pct >= 80 else "green")
            bar = ProgressBar(
                total=limit,
                completed=min(used, limit),
                width=26,
                complete_style=bar_color,
                finished_style=bar_color,
            )
            bar_table.add_row(
                label,
                bar,
                f"[{bar_color}]{pct:5.1f}%[/{bar_color}] ({used:,} / {limit:,})",
            )
        console.print(bar_table)

    if stats.by_repo:
        repo_table = Table(title="By Repository")
        repo_table.add_column("Repository", style="bold white")
        repo_table.add_column("Runs", justify="right")
        repo_table.add_column("Total Tokens", style="magenta", justify="right")
        repo_table.add_column("Est. Cost", justify="right")
        for item in stats.by_repo:
            repo_table.add_row(
                escape(item.label),
                str(item.runs),
                f"{item.total_tokens:,}",
                f"${item.estimated_cost_usd:.5f}",
            )
        console.print(repo_table)

    if stats.by_model:
        model_table = Table(title="By Model")
        model_table.add_column("Model", style="bold white")
        model_table.add_column("Runs", justify="right")
        model_table.add_column("Total Tokens", style="magenta", justify="right")
        model_table.add_column("Est. Cost", justify="right")
        for item in stats.by_model:
            model_table.add_row(
                escape(item.label),
                str(item.runs),
                f"{item.total_tokens:,}",
                f"${item.estimated_cost_usd:.5f}",
            )
        console.print(model_table)

    console.print(
        "[dim]Note: Local statistics tracked by AI Git Guard only "
        "(excludes tokens consumed by other apps sharing the same API key).[/dim]"
    )


def render_pr_description(
    console: Console,
    markdown: str,
    usage: TokenUsage,
    *,
    raw: bool = False,
    today_tokens: int | None = None,
    month_tokens: int | None = None,
) -> None:
    """Render the generated Pull Request Markdown description."""
    if raw:
        print(markdown)
    else:
        console.print(
            Panel(
                Markdown(markdown),
                title="[bold cyan]Generated Pull Request Description[/bold cyan]",
                border_style="cyan",
            )
        )
    render_token_usage_footer(
        console,
        usage,
        today_tokens=today_tokens,
        month_tokens=month_tokens,
    )