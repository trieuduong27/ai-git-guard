"""LLM review client (Gemini, OpenAI, Ollama) and report aggregation for AI Git Guard."""

from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from git_guard.config import GitGuardConfig
from git_guard.models import (
    SEVERITY_ORDER,
    BatchResult,
    Category,
    LLMReviewResponse,
    ReviewIssue,
    ReviewReport,
    Severity,
    TokenUsage,
)
from git_guard.secret_scanner import ScanResult
from git_guard.token_manager import Batch, BatchPlan

# Approximate USD pricing per 1,000,000 tokens: (input_per_1m, output_per_1m)
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-flash-lite": (0.075, 0.30),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
}

_JSON_SCHEMA_HINT = """\
Return ONLY a valid JSON object matching this exact schema (no markdown, no extra text):
{
  "safety_score": <integer 0-100>,
  "summary": "<concise summary of the changes>",
  "issues": [
    {
      "file": "<repo-relative path>",
      "line": <integer line number in new file or null>,
      "severity": "CRITICAL" | "HIGH" | "MEDIUM" | "LOW",
      "category": "Security" | "Bug" | "Dead Code" | "Style",
      "message": "<concrete problem and exact failure scenario>",
      "suggestion": "<specific actionable fix>"
    }
  ],
  "suggested_commit_message": "<Conventional Commits format, e.g. feat(auth): add token validation>"
}"""

_BASE_SYSTEM_PROMPT = """\
You are a Senior Software Engineer acting as a local pre-commit code reviewer (AI Git Guard).
Analyze the provided git diff carefully for:
1. Security vulnerabilities (injection, unsafe deserialization, auth bypass, exposed secrets).
2. Bugs, logic errors, unhandled edge cases, resource leaks, or accidental deletions.
3. Dead code, leftover debug prints/logs (console.log, print debug), or unintended edits.
4. Violations of project-specific rules (if provided below).

Strict anti-hallucination rules:
- You only see limited context (-U3) around changed lines. Do NOT invent bugs about missing validation, imports, or types that may exist elsewhere in the file or codebase unless the flaw is clearly proven within the diff.
- If the diff is clean and has no meaningful issues, return an empty "issues" list and a high safety_score (90-100). Never fabricate nitpicks just to fill the list.
- Every reported issue must reference an actual file and line from the diff and explain the concrete scenario where the code breaks or poses a risk.
- Ignore "[REDACTED_SECRET]" placeholders as separate findings unless they indicate a wider structural issue (the local secret scanner already flagged them).
- Keep summary and suggestions concise and practical."""


class LLMClientError(RuntimeError):
    """Raised when calling an LLM provider fails."""


def load_env_files(repo_root: Path | None = None) -> None:
    """Load environment variables from repo .env and fallback ~/.git-guard/.env."""
    if repo_root is not None:
        repo_env = repo_root / ".env"
        if repo_env.is_file():
            load_dotenv(dotenv_path=repo_env, override=False)

    global_env = Path.home() / ".git-guard" / ".env"
    if global_env.is_file():
        load_dotenv(dotenv_path=global_env, override=False)


def load_project_rules(repo_root: Path | None, rules_file: str) -> str | None:
    """Read project-specific review rules (e.g. rules.md) if the file exists."""
    if repo_root is None or not rules_file.strip():
        return None
    rules_path = repo_root / rules_file
    if not rules_path.is_file():
        return None
    try:
        content = rules_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return content or None


def build_system_prompt(rules_text: str | None = None, include_json_schema: bool = False) -> str:
    """Construct the system prompt, optionally appending project rules and JSON schema."""
    parts = [_BASE_SYSTEM_PROMPT]
    if rules_text:
        parts.append(
            "Project-specific coding & review rules (enforce these strictly when violated in the diff):\n"
            f"---\n{rules_text}\n---"
        )
    if include_json_schema:
        parts.append(_JSON_SCHEMA_HINT)
    return "\n\n".join(parts)


def build_batch_user_prompt(batch: Batch) -> str:
    """Format a batch of redacted file diffs for the LLM."""
    file_list = ", ".join(fd.path for fd in batch.files)
    diffs = "\n\n".join(fd.diff_content for fd in batch.files)
    return f"Review the following git diff for file(s): {file_list}\n\n```diff\n{diffs}\n```"


def estimate_cost_usd(
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> float | None:
    """Estimate request cost in USD based on reference pricing."""
    normalized_provider = provider.strip().lower()
    if normalized_provider == "ollama":
        return 0.0

    normalized_model = model.strip().lower()
    pricing = MODEL_PRICING_USD_PER_1M.get(normalized_model)
    if pricing is None:
        for known_model, known_price in MODEL_PRICING_USD_PER_1M.items():
            if normalized_model.startswith(known_model):
                pricing = known_price
                break
    if pricing is None:
        return None

    in_rate, out_rate = pricing
    cost = (input_tokens / 1_000_000) * in_rate + (output_tokens / 1_000_000) * out_rate
    return round(cost, 6)


def _strip_json_fences(raw_text: str) -> str:
    """Strip optional markdown ```json ... ``` fences from LLM output."""
    text = raw_text.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text


def _parse_llm_json(raw_text: str) -> LLMReviewResponse:
    cleaned = _strip_json_fences(raw_text)
    if not cleaned:
        raise LLMClientError("LLM returned an empty response.")
    try:
        return LLMReviewResponse.model_validate_json(cleaned)
    except Exception as exc:
        # Fallback: extract first JSON object block if surrounded by stray text
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                data = json.loads(cleaned[start : end + 1])
                return LLMReviewResponse.model_validate(data)
            except Exception:
                pass
        raise LLMClientError(f"Failed to parse LLM JSON output: {exc}") from exc


def _call_gemini(
    config: GitGuardConfig,
    system_prompt: str,
    user_prompt: str,
) -> tuple[LLMReviewResponse, TokenUsage]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise LLMClientError(
            "GEMINI_API_KEY is not set. Add it to .env (or ~/.git-guard/.env) or your environment."
        )

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise LLMClientError(
            "google-genai package is not installed. Run `pip install -e \".[dev]\"`."
        ) from exc

    try:
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=config.llm_timeout_seconds * 1000),
        )
        response = client.models.generate_content(
            model=config.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                response_schema=LLMReviewResponse,
                temperature=0.1,
            ),
        )
    except Exception as exc:
        raise LLMClientError(f"Gemini API call failed: {exc}") from exc

    raw_text = getattr(response, "text", None) or ""
    if raw_text.strip():
        parsed = _parse_llm_json(raw_text)
    else:
        parsed_obj = getattr(response, "parsed", None)
        if isinstance(parsed_obj, LLMReviewResponse):
            parsed = parsed_obj
        else:
            raise LLMClientError("Gemini returned an empty structured response.")

    usage_meta: Any = getattr(response, "usage_metadata", None)
    input_tokens = int(getattr(usage_meta, "prompt_token_count", 0) or 0)
    output_tokens = int(getattr(usage_meta, "candidates_token_count", 0) or 0)
    total_tokens = int(getattr(usage_meta, "total_token_count", 0) or (input_tokens + output_tokens))

    usage = TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        estimated_cost_usd=estimate_cost_usd("gemini", config.model, input_tokens, output_tokens),
    )
    return parsed, usage


def _call_openai_compatible(
    config: GitGuardConfig,
    system_prompt: str,
    user_prompt: str,
    *,
    is_ollama: bool,
) -> tuple[LLMReviewResponse, TokenUsage]:
    provider_label = "ollama" if is_ollama else "openai"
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
                "OPENAI_API_KEY is not set. Add it to .env (or ~/.git-guard/.env) or your environment."
            )

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise LLMClientError(
            "openai package is not installed. Run `pip install -e \".[dev]\"`."
        ) from exc

    try:
        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "timeout": float(config.llm_timeout_seconds),
        }
        if base_url:
            client_kwargs["base_url"] = base_url

        client = OpenAI(**client_kwargs)
        response = client.chat.completions.create(
            model=config.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.1,
        )
    except Exception as exc:
        raise LLMClientError(f"{provider_label.title()} API call failed: {exc}") from exc

    choices = getattr(response, "choices", None) or []
    if not choices:
        raise LLMClientError(f"{provider_label.title()} returned no completion choices.")

    content = getattr(choices[0].message, "content", None) or ""
    parsed = _parse_llm_json(content)

    usage_obj: Any = getattr(response, "usage", None)
    input_tokens = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
    output_tokens = int(getattr(usage_obj, "completion_tokens", 0) or 0)
    total_tokens = int(getattr(usage_obj, "total_tokens", 0) or (input_tokens + output_tokens))

    usage = TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        estimated_cost_usd=estimate_cost_usd(
            provider_label, config.model, input_tokens, output_tokens
        ),
    )
    return parsed, usage


def review_single_batch(
    batch: Batch,
    index: int,
    config: GitGuardConfig,
    rules_text: str | None = None,
) -> BatchResult:
    """Send one batch of redacted diffs to the configured LLM provider."""
    provider = config.provider.strip().lower()
    files = [fd.path for fd in batch.files]
    user_prompt = build_batch_user_prompt(batch)

    try:
        if provider == "gemini":
            system_prompt = build_system_prompt(rules_text, include_json_schema=False)
            parsed, usage = _call_gemini(config, system_prompt, user_prompt)
        elif provider == "openai":
            system_prompt = build_system_prompt(rules_text, include_json_schema=True)
            parsed, usage = _call_openai_compatible(
                config, system_prompt, user_prompt, is_ollama=False
            )
        elif provider == "ollama":
            system_prompt = build_system_prompt(rules_text, include_json_schema=True)
            parsed, usage = _call_openai_compatible(
                config, system_prompt, user_prompt, is_ollama=True
            )
        else:
            raise LLMClientError(
                f"Unsupported LLM provider '{config.provider}'. Use 'gemini', 'openai', or 'ollama'."
            )
        return BatchResult(index=index, files=files, response=parsed, usage=usage)
    except LLMClientError as exc:
        return BatchResult(index=index, files=files, error=str(exc))
    except Exception as exc:
        return BatchResult(index=index, files=files, error=f"Unexpected LLM error: {exc}")


def review_batches(
    batches: list[Batch],
    config: GitGuardConfig,
    repo_root: Path | None = None,
) -> list[BatchResult]:
    """Review all diff batches (in parallel up to max_parallel_requests)."""
    if not batches:
        return []

    load_env_files(repo_root)
    rules_text = load_project_rules(repo_root, config.rules_file)

    if len(batches) == 1 or config.max_parallel_requests <= 1:
        return [
            review_single_batch(batch, idx, config, rules_text)
            for idx, batch in enumerate(batches, start=1)
        ]

    max_workers = min(len(batches), config.max_parallel_requests)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(review_single_batch, batch, idx, config, rules_text)
            for idx, batch in enumerate(batches, start=1)
        ]
        results = [future.result() for future in futures]

    results.sort(key=lambda item: item.index)
    return results


def compute_safety_score(
    batch_results: list[BatchResult],
    secret_count: int,
    *,
    llm_skipped_reason: str | None = None,
) -> int | None:
    """Apply PRD safety_score aggregation rules.

    - Multi-batch: take min() across successful batches.
    - Local CRITICAL secrets: cap at 20 (or 0 if >= 2 secrets).
    - LLM error with no successful batch: 0 if secrets found, else None (N/A).
    """
    ok_scores = [res.response.safety_score for res in batch_results if res.ok and res.response]
    has_llm_errors = any(res.error for res in batch_results)

    if ok_scores:
        score = min(ok_scores)
        if secret_count >= 2:
            return 0
        if secret_count == 1:
            return min(score, 20)
        return score

    if has_llm_errors:
        return 0 if secret_count > 0 else None

    if llm_skipped_reason is not None:
        if secret_count >= 2:
            return 0
        if secret_count == 1:
            return 20
        return None

    return None


def build_review_report(
    *,
    repo_name: str,
    branch_name: str,
    config: GitGuardConfig,
    files_checked: int,
    scan: ScanResult,
    plan: BatchPlan,
    batch_results: list[BatchResult],
    llm_skipped_reason: str | None = None,
) -> ReviewReport:
    """Merge local secret findings and all LLM batch results into one ReviewReport."""
    issues: list[ReviewIssue] = []

    for finding in scan.findings:
        issues.append(
            ReviewIssue(
                file=finding.file,
                line=finding.line,
                severity=Severity.CRITICAL,
                category=Category.SECURITY,
                message=f"Secret detected: {finding.description} ({finding.masked_preview})",
                suggestion="Remove the secret from source code, revoke/rotate it, and load via environment variables.",
            )
        )

    summaries: list[str] = []
    commit_message = ""
    total_usage = TokenUsage()
    llm_errors: list[str] = []

    for result in batch_results:
        total_usage = total_usage + result.usage
        if result.error:
            llm_errors.append(f"Batch {result.index}: {result.error}")
            continue
        if result.response is not None:
            issues.extend(result.response.issues)
            summary_clean = result.response.summary.strip()
            if summary_clean and summary_clean not in summaries:
                summaries.append(summary_clean)
            if not commit_message and result.response.suggested_commit_message.strip():
                commit_message = result.response.suggested_commit_message.strip()

    issues.sort(key=lambda item: (SEVERITY_ORDER[item.severity], item.file, item.line or 0))
    secret_count = len(scan.findings)
    safety_score = compute_safety_score(
        batch_results,
        secret_count,
        llm_skipped_reason=llm_skipped_reason,
    )

    return ReviewReport(
        repo_name=repo_name,
        branch_name=branch_name,
        provider=config.provider,
        model=config.model,
        files_checked=files_checked,
        safety_score=safety_score,
        summary=" ".join(summaries),
        issues=issues,
        suggested_commit_message=commit_message,
        usage=total_usage,
        secret_count=secret_count,
        llm_errors=llm_errors,
        skipped_files=[s.path for s in plan.skipped],
        llm_skipped_reason=llm_skipped_reason,
    )