"""Unit tests for token counting and batch planning."""

from __future__ import annotations

from git_guard.diff_parser import FileDiff
from git_guard.token_manager import count_tokens, estimate_tokens, plan_batches


def _fd(path: str, size: int) -> FileDiff:
    """FileDiff whose content length == size chars (counter below uses len)."""
    return FileDiff(path=path, diff_content="x" * size)


def _len_counter(text: str) -> int:
    return len(text)


def test_estimate_tokens_len_div_4() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2
    assert estimate_tokens("a" * 400) == 100


def test_count_tokens_returns_positive_for_text() -> None:
    assert count_tokens("") == 0
    assert count_tokens("def hello():\n    return 'world'\n") > 0


def test_small_diff_goes_in_single_batch() -> None:
    files = [_fd("a.py", 100), _fd("b.py", 200), _fd("c.py", 300)]
    plan = plan_batches(files, max_tokens_per_request=1000, prompt_overhead=0, counter=_len_counter)

    assert plan.is_single_request
    assert len(plan.batches) == 1
    assert [f.path for f in plan.batches[0].files] == ["a.py", "b.py", "c.py"]
    assert plan.total_tokens == 600
    assert plan.skipped == []


def test_large_diff_is_split_without_exceeding_budget() -> None:
    files = [_fd(f"f{i}.py", size) for i, size in enumerate([600, 500, 400, 300, 200, 100])]
    plan = plan_batches(files, max_tokens_per_request=1000, prompt_overhead=0, counter=_len_counter)

    assert len(plan.batches) > 1
    assert all(batch.tokens <= 1000 for batch in plan.batches)
    batched_paths = sorted(f.path for b in plan.batches for f in b.files)
    assert batched_paths == sorted(f.path for f in files)  # nothing lost
    assert plan.total_tokens == 2100
    # First-fit decreasing packs 2100 tokens into the minimum 3 batches.
    assert len(plan.batches) == 3


def test_oversized_single_file_is_skipped() -> None:
    files = [_fd("huge_data.json", 5000), _fd("small.py", 100)]
    plan = plan_batches(files, max_tokens_per_request=1000, prompt_overhead=0, counter=_len_counter)

    assert [s.path for s in plan.skipped] == ["huge_data.json"]
    assert plan.skipped[0].tokens == 5000
    assert [f.path for f in plan.batches[0].files] == ["small.py"]
    assert plan.total_tokens == 100


def test_prompt_overhead_reduces_budget() -> None:
    files = [_fd("a.py", 900)]
    plan = plan_batches(files, max_tokens_per_request=1000, prompt_overhead=200, counter=_len_counter)
    assert plan.budget == 800
    assert [s.path for s in plan.skipped] == ["a.py"]
    assert plan.batches == []


def test_empty_input() -> None:
    plan = plan_batches([], max_tokens_per_request=8000)
    assert plan.batches == []
    assert plan.skipped == []
    assert plan.total_tokens == 0
