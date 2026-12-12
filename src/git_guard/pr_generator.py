"""Pull Request summary generator for `git-guard pr`."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from git_guard.config import GitGuardConfig
from git_guard.llm_client import LLMClientError, estimate_cost_usd, load_env_files
from git_guard.models import TokenUsage
from git_guard.token_manager import BatchPlan

_PR_SYSTEM_PROMPT = """\
You are a Senior Software Engineer writing a clean, concise Pull Request description in Markdown.
Base your response strictly on the provided commit list and git diff. Do not invent changes not present in the diff.

Use this exact Markdown structure:
# <Concise PR Title>

## Summary
<2-4 sentences explaining what this PR changes and why>

## Key Changes
- <Bulleted list of concrete changes grouped by area or file>

## Testing & Verification
- <How these changes are tested or should be verified>

## Notes / Risks
- <Breaking changes, migration steps, or "None.">"""


class PRGeneratorError(RuntimeError):
    """Raised when generating a PR description fails."""


@dataclass
class PRResult:
    base_branch: str
    current_branch: str
    markdown: str
    usage: TokenUsage
    commit_count: int
    files_included: int


def _run_git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def resolve_base_branch(repo_root: Path, explicit_base: str | None = None) -> str:
    """Resolve the base branch for PR diffing (explicit > main > master)."""
    if explicit_base:
        check = _run_git(repo_root, "rev-parse", "--verify", explicit_base)
        if check.returncode != 0:
            raise PRGeneratorError(
                f"Base branch/ref '{explicit_base}' does not exist in this repository."
            )
        return explicit_base

    for candidate in ("main", "master", "origin/main", "origin/master"):
        check = _run_git(repo_root, "rev-parse", "--verify", candidate)
        if check.returncode == 0:
            return candidate

    raise PRGeneratorError(
        "Could not auto-detect a base branch (main/master). Specify one with --base <branch>."
    )


def get_branch_diff_and_commits(
    repo_root: Path,
    base_branch: str,
    context_lines: int = 3,
) -> tuple[str, list[str]]:
    """Return (unified_diff, commit_subjects) between base_branch and HEAD."""
    diff_proc = _run_git(
        repo_root,
        "diff",
        f"-U{context_lines}",
        f"{base_branch}...HEAD",
    )
    if diff_proc.returncode != 0:
        raise PRGeneratorError(f"git diff failed: {diff_proc.stderr.strip()}")

    log_proc = _run_git(repo_root, "log", f"{base_branch}..HEAD", "--oneline")
    commits = [
        line.strip()
        for line in (log_proc.stdout.splitlines() if log_proc.returncode == 0 else [])
        if line.strip()
    ]
    return diff_proc.stdout, commits


def build_pr_user_prompt(
    *,
    current_branch: str,
    base_branch: str,
    commits: list[str],
    plan: BatchPlan,
) -> str:
    """Build the user prompt for PR summary generation using redacted diffs within budget."""
    commit_block = "\n".join(f"- {c}" for c in commits) if commits else "(no commits listed)"
    file_summaries: list[str] = []
    diff_chunks: list[str] = []

    # Include first batch in full; list remaining batch file names so we stay within 1 request.
    for idx, batch in enumerate(plan.batches):
        for fd in batch.files:
            file_summaries.append(f"- {fd.path} ({fd.status}, +{fd.additions}/-{fd.deletions})")
            if idx == 0:
                diff_chunks.append(fd.diff_content)

    for skipped in plan.skipped:
        file_summaries.append(f"- {skipped.path} (diff omitted: exceeds token budget)")

    extra_note = ""
    if len(plan.batches) > 1:
        extra_note = (
            f"\nNote: Diff was large ({len(plan.batches)} batches). "
            "Full diff below covers Batch 1; remaining files are listed in Changed Files.\n"
        )

    files_block = "\n".join(file_summaries) or "(none)"
    diffs_block = "\n\n".join(diff_chunks)
    return (
        f"Branch: {current_branch} -> {base_branch}\n\n"
        f"Commits:\n{commit_block}\n\n"
        f"Changed Files:\n{files_block}\n"
        f"{extra_note}\n"
        f"Git Diff (redacted):\n```diff\n{diffs_block}\n```"
    )


def _call_llm_markdown(
    config: GitGuardConfig,
    system_prompt: str,
    user_prompt: str,
) -> tuple[str, TokenUsage]:
    provider = config.provider.strip().lower()

    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise LLMClientError(
                "GEMINI_API_KEY is not set. Add it to .env (or ~/.git-guard/.env)."
            )
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=config.llm_timeout_seconds * 1000),
        )
        response = client.models.generate_content(
            model=config.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.2,
            ),
        )
        text = (getattr(response, "text", None) or "").strip()
        usage_meta: Any = getattr(response, "usage_metadata", None)
        in_tok = int(getattr(usage_meta, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(usage_meta, "candidates_token_count", 0) or 0)
        tot_tok = int(getattr(usage_meta, "total_token_count", 0) or (in_tok + out_tok))
        usage = TokenUsage(
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=tot_tok,
            estimated_cost_usd=estimate_cost_usd("gemini", config.model, in_tok, out_tok),
        )
        return text, usage

    if provider in ("openai", "ollama"):
        is_ollama = provider == "ollama"
        if is_ollama:
            base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/")
            if not base_url.endswith("/v1"):
                base_url = f"{base_url}/v1"
            api_key = os.getenv("OLLAMA_API_KEY", "ollama").strip() or "ollama"
        else:
            base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None
            api_key = os.getenv("OPENAI_API_KEY", "").strip()
            if not api_key:
                raise LLMClientError(
                    "OPENAI_API_KEY is not set. Add it to .env (or ~/.git-guard/.env)."
                )
        from openai import OpenAI

        kwargs: dict[str, Any] = {
            "api_key": api_key,
            "timeout": float(config.llm_timeout_seconds),
        }
        if base_url:
            kwargs["base_url"] = base_url
        client = OpenAI(**kwargs)
        response = client.chat.completions.create(
            model=config.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
        choices = getattr(response, "choices", None) or []
        text = (getattr(choices[0].message, "content", None) or "").strip() if choices else ""
        usage_obj: Any = getattr(response, "usage", None)
        in_tok = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(usage_obj, "completion_tokens", 0) or 0)
        tot_tok = int(getattr(usage_obj, "total_tokens", 0) or (in_tok + out_tok))
        usage = TokenUsage(
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=tot_tok,
            estimated_cost_usd=estimate_cost_usd(provider, config.model, in_tok, out_tok),
        )
        return text, usage

    raise LLMClientError(
        f"Unsupported LLM provider '{config.provider}'. Use 'gemini', 'openai', or 'ollama'."
    )


def generate_pr_description(
    *,
    repo_root: Path,
    current_branch: str,
    base_branch: str,
    commits: list[str],
    plan: BatchPlan,
    config: GitGuardConfig,
) -> PRResult:
    """Call the configured LLM to generate a Markdown Pull Request description."""
    load_env_files(repo_root)
    user_prompt = build_pr_user_prompt(
        current_branch=current_branch,
        base_branch=base_branch,
        commits=commits,
        plan=plan,
    )
    try:
        markdown, usage = _call_llm_markdown(config, _PR_SYSTEM_PROMPT, user_prompt)
    except Exception as exc:
        raise PRGeneratorError(f"Failed to generate PR description: {exc}") from exc

    if not markdown:
        raise PRGeneratorError("LLM returned an empty PR description.")

    files_included = sum(len(b.files) for b in plan.batches)
    return PRResult(
        base_branch=base_branch,
        current_branch=current_branch,
        markdown=markdown,
        usage=usage,
        commit_count=len(commits),
        files_included=files_included,
    )