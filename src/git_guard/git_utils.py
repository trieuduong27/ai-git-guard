"""Git CLI interaction helpers via subprocess."""

from __future__ import annotations

import subprocess
from pathlib import Path


class GitError(RuntimeError):
    """Base error raised when a Git command fails."""


class NotAGitRepoError(GitError):
    """Raised when running outside of a Git working tree."""


def _run_git(args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    """Execute a git command with UTF-8 decoding safe for Windows terminals."""
    try:
        return subprocess.run(
            ["git", *args],
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except FileNotFoundError as exc:
        raise GitError("Git executable was not found in PATH.") from exc


def get_repo_root(cwd: Path | None = None) -> Path:
    """Return the root directory of the current Git repository."""
    result = _run_git(["rev-parse", "--show-toplevel"], cwd=cwd)
    if result.returncode != 0:
        raise NotAGitRepoError(
            "Current directory is not inside a Git repository. "
            "Please run this command inside a Git project."
        )
    return Path(result.stdout.strip())


def _has_head_commit(cwd: Path | None = None) -> bool:
    """Return True if the repository already has at least one commit (HEAD exists)."""
    result = _run_git(["rev-parse", "--verify", "HEAD"], cwd=cwd)
    return result.returncode == 0


def get_current_branch(cwd: Path | None = None) -> str:
    """Return the current Git branch name (works even on unborn branches)."""
    get_repo_root(cwd=cwd)
    result = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=cwd)
    if result.returncode == 0:
        branch = result.stdout.strip()
        if branch:
            return branch

    symbolic = _run_git(["symbolic-ref", "--short", "HEAD"], cwd=cwd)
    if symbolic.returncode == 0 and symbolic.stdout.strip():
        return symbolic.stdout.strip()

    return "HEAD"


def get_git_diff(
    staged_only: bool = True,
    context_lines: int = 3,
    cwd: Path | None = None,
) -> str:
    """Retrieve unified git diff text.

    Args:
        staged_only: If True, reads `git diff --staged -U<context_lines>`.
            If False, reads both staged and unstaged changes against HEAD.
        context_lines: Number of unchanged context lines around each hunk.
        cwd: Working directory inside the target Git repository.
    """
    repo_root = get_repo_root(cwd=cwd)
    unified_flag = f"-U{context_lines}"

    if staged_only:
        result = _run_git(
            ["diff", "--staged", unified_flag, "--no-color"],
            cwd=repo_root,
        )
        if result.returncode != 0:
            raise GitError(
                f"Failed to read staged git diff: {result.stderr.strip()}"
            )
        return result.stdout

    if _has_head_commit(cwd=repo_root):
        result = _run_git(
            ["diff", "HEAD", unified_flag, "--no-color"],
            cwd=repo_root,
        )
        if result.returncode != 0:
            raise GitError(f"Failed to read git diff: {result.stderr.strip()}")
        return result.stdout

    # Unborn repository (no commits yet): combine staged and unstaged diffs.
    staged = _run_git(["diff", "--staged", unified_flag, "--no-color"], cwd=repo_root)
    unstaged = _run_git(["diff", unified_flag, "--no-color"], cwd=repo_root)
    if staged.returncode != 0:
        raise GitError(f"Failed to read staged git diff: {staged.stderr.strip()}")
    if unstaged.returncode != 0:
        raise GitError(f"Failed to read unstaged git diff: {unstaged.stderr.strip()}")

    parts = [part for part in (staged.stdout, unstaged.stdout) if part]
    return "\n".join(parts)


def get_branch_diff(
    base_branch: str = "main",
    context_lines: int = 3,
    cwd: Path | None = None,
) -> str:
    """Retrieve unified git diff between base_branch and HEAD (for `git-guard pr`)."""
    repo_root = get_repo_root(cwd=cwd)
    result = _run_git(
        ["diff", f"{base_branch}...HEAD", f"-U{context_lines}", "--no-color"],
        cwd=repo_root,
    )
    if result.returncode != 0:
        raise GitError(
            f"Failed to diff against '{base_branch}': {result.stderr.strip()}"
        )
    return result.stdout
