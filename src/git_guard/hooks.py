"""Git pre-commit hook installation and removal for AI Git Guard."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

HOOK_MARKER = "# AI-GIT-GUARD-MANAGED-HOOK"


class HookError(RuntimeError):
    """Raised when installing or uninstalling the pre-commit hook fails."""


def get_hooks_dir(repo_root: Path) -> Path:
    """Resolve the active Git hooks directory (supports standard repos and worktrees)."""
    proc = subprocess.run(
        ["git", "rev-parse", "--git-path", "hooks"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        raw = Path(proc.stdout.strip())
        return raw if raw.is_absolute() else (repo_root / raw).resolve()
    return repo_root / ".git" / "hooks"


def render_pre_commit_script(python_executable: str | None = None) -> str:
    """Build a POSIX sh pre-commit hook script compatible with Windows Git Bash and Unix."""
    exe = (python_executable or sys.executable).replace("\\", "/")
    lines = [
        "#!/bin/sh",
        HOOK_MARKER,
        "# Installed by `git-guard install-hook`. Bypass once with `git commit --no-verify`.",
        "",
        "if command -v git-guard >/dev/null 2>&1; then",
        "    git-guard check",
        f'elif [ -x "{exe}" ]; then',
        f'    "{exe}" -m git_guard check',
        "else",
        '    echo "[ai-git-guard] Warning: git-guard not found; skipping pre-commit check."',
        "    exit 0",
        "fi",
        "",
    ]
    return "\n".join(lines)


def install_pre_commit_hook(
    repo_root: Path,
    *,
    force: bool = False,
    python_executable: str | None = None,
) -> Path:
    """Install the AI Git Guard pre-commit hook into the repository."""
    hooks_dir = get_hooks_dir(repo_root)
    hooks_dir.mkdir(parents=True, exist_ok=True)
    hook_path = hooks_dir / "pre-commit"

    if hook_path.exists():
        existing = hook_path.read_text(encoding="utf-8", errors="ignore")
        if HOOK_MARKER not in existing and not force:
            raise HookError(
                f"An existing pre-commit hook was found at {hook_path} "
                "and is not managed by AI Git Guard. Re-run with --force to overwrite."
            )

    script = render_pre_commit_script(python_executable=python_executable)
    hook_path.write_text(script, encoding="utf-8", newline="\n")

    if os.name != "nt":
        current_mode = hook_path.stat().st_mode
        hook_path.chmod(current_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    return hook_path


def uninstall_pre_commit_hook(repo_root: Path) -> bool:
    """Remove the AI Git Guard pre-commit hook if present and managed by this tool."""
    hook_path = get_hooks_dir(repo_root) / "pre-commit"
    if not hook_path.exists():
        return False

    content = hook_path.read_text(encoding="utf-8", errors="ignore")
    if HOOK_MARKER not in content:
        raise HookError(
            f"Refusing to remove {hook_path}: it was not created by AI Git Guard."
        )

    hook_path.unlink()
    return True