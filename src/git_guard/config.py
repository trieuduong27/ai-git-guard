"""Configuration loading and validation for AI Git Guard (.gitguard.yaml)."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, ValidationError

CONFIG_FILENAME = ".gitguard.yaml"

DEFAULT_IGNORE_PATTERNS: tuple[str, ...] = (
    # Lock files
    "*.lock",
    "package-lock.json",
    "yarn.lock",
    "poetry.lock",
    "pnpm-lock.yaml",
    # Build & dependency directories
    "dist/*",
    "build/*",
    "node_modules/*",
    "__pycache__/*",
    # Minified assets
    "*.min.js",
    "*.min.css",
    # Common binary / media / archive files
    "*.png",
    "*.jpg",
    "*.jpeg",
    "*.gif",
    "*.ico",
    "*.webp",
    "*.svg",
    "*.pdf",
    "*.zip",
    "*.tar",
    "*.gz",
    "*.7z",
    "*.rar",
    "*.exe",
    "*.dll",
    "*.so",
    "*.dylib",
    "*.woff",
    "*.woff2",
    "*.ttf",
    "*.eot",
    "*.mp3",
    "*.mp4",
    "*.pyc",
)

TEMPLATE_IGNORE_PATTERNS: tuple[str, ...] = (
    "*.lock",
    "package-lock.json",
    "dist/*",
    "build/*",
    "node_modules/*",
    "__pycache__/*",
    "*.min.js",
    "*.min.css",
    "*.svg",
    "*.png",
)


class ConfigError(ValueError):
    """Raised when .gitguard.yaml cannot be parsed or fails validation."""


class GitGuardConfig(BaseModel):
    """Validated configuration for AI Git Guard."""

    provider: str = "gemini"
    model: str = "gemini-3.5-flash-lite"
    max_tokens_per_request: int = Field(default=8000, gt=0)
    daily_token_budget: int = Field(default=50000, ge=0)
    monthly_token_budget: int = Field(default=1000000, ge=0)
    llm_timeout_seconds: int = Field(default=60, gt=0)
    max_parallel_requests: int = Field(default=4, ge=1, le=16)
    min_safety_score: int = Field(default=60, ge=0, le=100)
    block_on_critical: bool = True
    # strict=True: when a secret is found, skip the LLM call entirely
    # (default: send the redacted diff to the LLM).
    strict: bool = False
    rules_file: str = "rules.md"
    ignore_patterns: list[str] = Field(
        default_factory=lambda: list(DEFAULT_IGNORE_PATTERNS)
    )

    def get_effective_ignore_patterns(self) -> list[str]:
        """Return deduplicated built-in ignore patterns combined with user patterns."""
        seen: set[str] = set()
        merged: list[str] = []
        for pattern in (*DEFAULT_IGNORE_PATTERNS, *self.ignore_patterns):
            cleaned = pattern.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                merged.append(cleaned)
        return merged


def load_config(repo_root: Path | None = None) -> GitGuardConfig:
    """Load and validate .gitguard.yaml from repo_root (or cwd).

    Returns default configuration when .gitguard.yaml does not exist.
    """
    base_dir = repo_root if repo_root is not None else Path.cwd()
    config_path = base_dir / CONFIG_FILENAME

    if not config_path.is_file():
        return GitGuardConfig()

    try:
        raw_text = config_path.read_text(encoding="utf-8")
        data = yaml.safe_load(raw_text)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Failed to read {config_path}: {exc}") from exc

    if data is None:
        return GitGuardConfig()

    if not isinstance(data, dict):
        raise ConfigError(
            f"Invalid {CONFIG_FILENAME}: expected a YAML mapping at top level."
        )

    try:
        return GitGuardConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"Invalid {CONFIG_FILENAME} schema:\n{exc}") from exc


def render_default_config_yaml() -> str:
    """Render the default .gitguard.yaml content for `git-guard init`."""
    lines = [
        "provider: gemini",
        "model: gemini-3.5-flash-lite",
        "max_tokens_per_request: 8000",
        "daily_token_budget: 50000",
        "monthly_token_budget: 1000000",
        "min_safety_score: 60",
        "block_on_critical: true",
        "strict: false",
        "rules_file: rules.md",
        "ignore_patterns:",
    ]
    for pattern in TEMPLATE_IGNORE_PATTERNS:
        lines.append(f'  - "{pattern}"')
    return "\n".join(lines) + "\n"
