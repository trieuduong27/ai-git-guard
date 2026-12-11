"""Pydantic v2 models: LLM structured output, merged report, token usage, audit record."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class Severity(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class Category(str, Enum):
    SECURITY = "Security"
    BUG = "Bug"
    DEAD_CODE = "Dead Code"
    STYLE = "Style"


SEVERITY_ORDER: dict[Severity, int] = {
    Severity.CRITICAL: 0,
    Severity.HIGH: 1,
    Severity.MEDIUM: 2,
    Severity.LOW: 3,
}

_CATEGORY_ALIASES: dict[str, Category] = {
    "security": Category.SECURITY,
    "bug": Category.BUG,
    "dead code": Category.DEAD_CODE,
    "deadcode": Category.DEAD_CODE,
    "dead_code": Category.DEAD_CODE,
    "style": Category.STYLE,
}


class ReviewIssue(BaseModel):
    """A single problem reported by the LLM (or by the local secret scanner)."""

    file: str = Field(description="Repository-relative file path.")
    line: int | None = Field(default=None, description="Line number in the new file, if known.")
    severity: Severity
    category: Category
    message: str = Field(description="What is wrong.")
    suggestion: str = Field(default="", description="How to fix it.")

    @field_validator("severity", mode="before")
    @classmethod
    def _normalize_severity(cls, value: Any) -> Any:
        if isinstance(value, str):
            upper = value.strip().upper()
            return {"MED": "MEDIUM", "CRIT": "CRITICAL", "INFO": "LOW"}.get(upper, upper)
        return value

    @field_validator("category", mode="before")
    @classmethod
    def _normalize_category(cls, value: Any) -> Any:
        if isinstance(value, str):
            return _CATEGORY_ALIASES.get(value.strip().lower(), Category.BUG)
        return value

    @field_validator("line", mode="before")
    @classmethod
    def _normalize_line(cls, value: Any) -> Any:
        if value in ("", None):
            return None
        try:
            line = int(value)
        except (TypeError, ValueError):
            return None
        return line if line > 0 else None


class LLMReviewResponse(BaseModel):
    """Exact JSON schema the LLM is forced to return (Structured Output)."""

    safety_score: int = Field(description="Safety score of the change, 0 (dangerous) to 100 (safe).")
    summary: str = Field(description="Short summary of the main changes.")
    issues: list[ReviewIssue] = Field(default_factory=list)
    suggested_commit_message: str = Field(
        description="Conventional Commits message, e.g. 'feat(auth): add token refresh validation'."
    )

    @field_validator("safety_score", mode="before")
    @classmethod
    def _clamp_score(cls, value: Any) -> Any:
        try:
            return max(0, min(100, int(round(float(value)))))
        except (TypeError, ValueError):
            return value


class TokenUsage(BaseModel):
    """Actual token usage reported by the provider API."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float | None = None

    def __add__(self, other: TokenUsage) -> TokenUsage:
        if self.estimated_cost_usd is None and other.estimated_cost_usd is None:
            cost = None
        else:
            cost = (self.estimated_cost_usd or 0.0) + (other.estimated_cost_usd or 0.0)
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            estimated_cost_usd=cost,
        )


class BatchResult(BaseModel):
    """Outcome of one LLM call for one batch of files."""

    index: int
    files: list[str]
    response: LLMReviewResponse | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.response is not None and self.error is None


class ReviewReport(BaseModel):
    """Final merged report: all batches + local secret scan."""

    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    repo_name: str = ""
    branch_name: str = ""
    provider: str = ""
    model: str = ""
    files_checked: int = 0
    safety_score: int | None = None
    summary: str = ""
    issues: list[ReviewIssue] = Field(default_factory=list)
    suggested_commit_message: str = ""
    usage: TokenUsage = Field(default_factory=TokenUsage)
    secret_count: int = 0
    llm_errors: list[str] = Field(default_factory=list)
    skipped_files: list[str] = Field(default_factory=list)
    llm_skipped_reason: str | None = None

    def count(self, severity: Severity) -> int:
        return sum(1 for issue in self.issues if issue.severity == severity)

    @property
    def critical_count(self) -> int:
        return self.count(Severity.CRITICAL)

    @property
    def high_count(self) -> int:
        return self.count(Severity.HIGH)


class AuditRecord(BaseModel):
    """One row of the SQLite `audit_logs` table (persisted in Milestone 4)."""

    id: int | None = None
    timestamp: str
    repo_name: str
    branch_name: str
    provider: str
    model: str
    files_checked: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: float | None
    safety_score: int | None
    critical_count: int
    high_count: int
    report_json: str

    @classmethod
    def from_report(cls, report: ReviewReport) -> AuditRecord:
        return cls(
            timestamp=report.timestamp,
            repo_name=report.repo_name,
            branch_name=report.branch_name,
            provider=report.provider,
            model=report.model,
            files_checked=report.files_checked,
            input_tokens=report.usage.input_tokens,
            output_tokens=report.usage.output_tokens,
            total_tokens=report.usage.total_tokens,
            estimated_cost_usd=report.usage.estimated_cost_usd,
            safety_score=report.safety_score,
            critical_count=report.critical_count,
            high_count=report.high_count,
            report_json=report.model_dump_json(),
        )

