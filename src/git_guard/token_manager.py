"""Token counting and batching (chunking) of file diffs under a per-request budget."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable

from git_guard.diff_parser import FileDiff

# Reserve room for the system prompt, rules.md and the JSON response schema.
DEFAULT_PROMPT_OVERHEAD = 1000


@lru_cache(maxsize=1)
def _get_encoder() -> Callable[[str], int] | None:
    """Return a tiktoken-based counter, or None if tiktoken is unavailable/offline."""
    try:
        import tiktoken

        encoding = tiktoken.get_encoding("cl100k_base")
    except Exception:  # ImportError, or failure downloading the BPE file offline
        return None
    return lambda text: len(encoding.encode(text, disallowed_special=()))


def estimate_tokens(text: str) -> int:
    """Cheap fallback estimate: ~4 characters per token."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def count_tokens(text: str) -> int:
    """Count tokens with tiktoken when available, otherwise estimate len(text)/4."""
    if not text:
        return 0
    encoder = _get_encoder()
    return encoder(text) if encoder is not None else estimate_tokens(text)


def using_tiktoken() -> bool:
    return _get_encoder() is not None


@dataclass
class Batch:
    files: list[FileDiff] = field(default_factory=list)
    tokens: int = 0


@dataclass
class SkippedFile:
    path: str
    tokens: int


@dataclass
class BatchPlan:
    batches: list[Batch] = field(default_factory=list)
    skipped: list[SkippedFile] = field(default_factory=list)
    total_tokens: int = 0
    budget: int = 0

    @property
    def is_single_request(self) -> bool:
        return len(self.batches) <= 1


def plan_batches(
    file_diffs: list[FileDiff],
    max_tokens_per_request: int,
    prompt_overhead: int = DEFAULT_PROMPT_OVERHEAD,
    counter: Callable[[str], int] = count_tokens,
) -> BatchPlan:
    """Group file diffs into batches whose diff tokens fit within the budget.

    - Everything fits  -> a single batch (LLM sees full context).
    - Too large overall -> greedy first-fit-decreasing grouping per file.
    - A single file larger than the budget -> skipped with a warning.
    """
    budget = max(1, max_tokens_per_request - prompt_overhead)
    plan = BatchPlan(budget=budget)

    sized: list[tuple[FileDiff, int]] = []
    for file_diff in file_diffs:
        tokens = counter(file_diff.diff_content)
        if tokens > budget:
            plan.skipped.append(SkippedFile(path=file_diff.path, tokens=tokens))
            continue
        sized.append((file_diff, tokens))

    if not sized:
        return plan

    reviewable_total = sum(tokens for _, tokens in sized)
    plan.total_tokens = reviewable_total

    if reviewable_total <= budget:
        plan.batches.append(
            Batch(files=[fd for fd, _ in sized], tokens=reviewable_total)
        )
        return plan

    # First-fit decreasing: place biggest files first to minimise batch count.
    for file_diff, tokens in sorted(sized, key=lambda item: item[1], reverse=True):
        for batch in plan.batches:
            if batch.tokens + tokens <= budget:
                batch.files.append(file_diff)
                batch.tokens += tokens
                break
        else:
            plan.batches.append(Batch(files=[file_diff], tokens=tokens))

    return plan
