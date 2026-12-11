"""Parse unified git diffs per file and filter out noise/binary files."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import PurePosixPath
from typing import Iterable

_DIFF_HEADER_RE = re.compile(r'^diff --git (?:"?a/(.+?)"?) (?:"?b/(.+?)"?)$')


@dataclass
class FileDiff:
    """Represents a single file's parsed git diff."""

    path: str
    old_path: str | None = None
    status: str = "modified"  # added | deleted | renamed | modified
    additions: int = 0
    deletions: int = 0
    is_binary: bool = False
    diff_content: str = ""


@dataclass
class ExcludedFile:
    """Represents a file excluded by the filter layer."""

    path: str
    reason: str


@dataclass
class FilterResult:
    """Output of filtering parsed file diffs."""

    included: list[FileDiff] = field(default_factory=list)
    excluded: list[ExcludedFile] = field(default_factory=list)


def _normalize_path(raw_path: str) -> str:
    """Normalize a file path to forward-slash POSIX form without leading ./."""
    normalized = raw_path.strip().strip('"').replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


def _parse_single_block(block: str) -> FileDiff | None:
    """Parse one `diff --git ...` block into a FileDiff object."""
    lines = block.splitlines()
    if not lines:
        return None

    header_line = lines[0]
    match = _DIFF_HEADER_RE.match(header_line)
    a_path = _normalize_path(match.group(1)) if match else ""
    b_path = _normalize_path(match.group(2)) if match else ""

    status = "modified"
    old_path: str | None = None
    is_binary = False
    additions = 0
    deletions = 0
    in_hunk = False

    for line in lines[1:]:
        if line.startswith("@@ "):
            in_hunk = True
            continue

        if not in_hunk:
            if line.startswith("new file mode "):
                status = "added"
            elif line.startswith("deleted file mode "):
                status = "deleted"
            elif line.startswith("rename from "):
                status = "renamed"
                old_path = _normalize_path(line[len("rename from ") :])
            elif line.startswith("rename to "):
                status = "renamed"
                b_path = _normalize_path(line[len("rename to ") :])
            elif line.startswith("Binary files ") and line.endswith(" differ"):
                is_binary = True
            elif line == "GIT binary patch":
                is_binary = True
            elif line == "--- /dev/null":
                status = "added"
            elif line == "+++ /dev/null":
                status = "deleted"
            continue

        # Inside a diff hunk
        if line.startswith("+") and not line.startswith("+++ "):
            additions += 1
        elif line.startswith("-") and not line.startswith("--- "):
            deletions += 1

    final_path = b_path or a_path
    if not final_path:
        return None

    if status == "renamed" and old_path is None and a_path and a_path != final_path:
        old_path = a_path

    return FileDiff(
        path=final_path,
        old_path=old_path,
        status=status,
        additions=additions,
        deletions=deletions,
        is_binary=is_binary,
        diff_content=block.rstrip("\n"),
    )


def parse_diff(raw_diff: str) -> list[FileDiff]:
    """Split a unified `git diff` string into per-file FileDiff records."""
    if not raw_diff or not raw_diff.strip():
        return []

    blocks: list[list[str]] = []
    current: list[str] = []

    for line in raw_diff.splitlines():
        if line.startswith("diff --git "):
            if current:
                blocks.append(current)
            current = [line]
        elif current:
            current.append(line)

    if current:
        blocks.append(current)

    parsed: list[FileDiff] = []
    for block_lines in blocks:
        file_diff = _parse_single_block("\n".join(block_lines))
        if file_diff is not None:
            parsed.append(file_diff)
    return parsed


def matches_ignore_pattern(path: str, pattern: str) -> bool:
    """Return True if a normalized repository path matches an ignore pattern."""
    norm_path = _normalize_path(path)
    norm_pattern = _normalize_path(pattern)
    if not norm_pattern:
        return False

    # Direct full-path glob match
    if fnmatchcase(norm_path, norm_pattern):
        return True

    pure = PurePosixPath(norm_path)

    # Filename-only pattern (e.g. "*.lock", "package-lock.json", "*.min.js")
    if "/" not in norm_pattern:
        return fnmatchcase(pure.name, norm_pattern)

    # Directory prefix pattern (e.g. "dist/*", "dist/", "node_modules/*")
    if norm_pattern.endswith("/*") or norm_pattern.endswith("/"):
        dir_prefix = norm_pattern.rstrip("*").rstrip("/")
        if dir_prefix:
            if norm_path.startswith(f"{dir_prefix}/"):
                return True
            # Also match nested directories with the same name (e.g. "web/dist/app.js")
            if "/" not in dir_prefix and dir_prefix in pure.parts[:-1]:
                return True
            if f"/{dir_prefix}/" in norm_path:
                return True

    # Support recursive ** globbing via PurePosixPath.match as fallback
    try:
        if pure.match(norm_pattern):
            return True
    except ValueError:
        pass

    return False


def filter_diffs(
    file_diffs: Iterable[FileDiff],
    ignore_patterns: Iterable[str],
) -> FilterResult:
    """Separate valid reviewable FileDiffs from binary or ignored files."""
    patterns = [p.strip() for p in ignore_patterns if p and p.strip()]
    result = FilterResult()

    for file_diff in file_diffs:
        if file_diff.is_binary:
            result.excluded.append(ExcludedFile(path=file_diff.path, reason="binary"))
            continue

        matched_pattern: str | None = None
        for pattern in patterns:
            if matches_ignore_pattern(file_diff.path, pattern):
                matched_pattern = pattern
                break

        if matched_pattern is not None:
            result.excluded.append(
                ExcludedFile(
                    path=file_diff.path,
                    reason=f"ignored ({matched_pattern})",
                )
            )
        else:
            result.included.append(file_diff)

    return result
