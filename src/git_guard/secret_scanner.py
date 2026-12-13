"""Local regex-based secret scanner. Runs fully offline BEFORE any LLM call."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from git_guard.diff_parser import FileDiff

REDACTED = "[REDACTED_SECRET]"


@dataclass(frozen=True)
class SecretRule:
    """A named regex rule. If `group` > 0, only that capture group is redacted."""

    rule_id: str
    description: str
    pattern: re.Pattern[str]
    group: int = 0


SECRET_RULES: tuple[SecretRule, ...] = (
    SecretRule(
        "aws-access-key-id",
        "AWS Access Key ID",
        re.compile(r"\b((?:AKIA|ASIA|AGPA|AIDA|AROA|ANPA|ANVA|AIPA)[0-9A-Z]{16})\b"),
        1,
    ),
    SecretRule(
        "aws-secret-access-key",
        "AWS Secret Access Key",
        re.compile(
            r"(?i)aws_?secret_?access_?key\s*[:=]\s*[\"']?([A-Za-z0-9/+=]{40})[\"']?"
        ),
        1,
    ),
    SecretRule(
        "google-api-key",
        "Google / Gemini API Key",
        re.compile(r"\b(AIza[0-9A-Za-z_\-]{35})(?![0-9A-Za-z_\-])"),
        1,
    ),
    SecretRule(
        "google-api-key-aq",
        "Google API Key (new AQ. format)",
        re.compile(r"(?<![A-Za-z0-9_\-.])(AQ\.[A-Za-z0-9_\-]{40,})(?![A-Za-z0-9_\-])"),
        1,
    ),
    SecretRule(
        "openai-api-key",
        "OpenAI API Key",
        re.compile(
            r"\b(sk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_\-]{20,})(?![A-Za-z0-9_\-])"
        ),
        1,
    ),
    SecretRule(
        "github-pat",
        "GitHub Personal Access Token",
        re.compile(
            r"\b((?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{82})\b"
        ),
        1,
    ),
    SecretRule(
        "private-key",
        "Private Key block",
        re.compile(r"(-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY(?: BLOCK)?-----)"),
        1,
    ),
    SecretRule(
        "db-connection-password",
        "Database connection string with password",
        re.compile(
            r"(?i)\b(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|rediss|mssql|sqlserver|amqp)"
            r"://[^\s:/@\"']+:([^\s@/\"']+)@"
        ),
        1,
    ),
)

# Placeholder values that should not be treated as real secrets.
_PLACEHOLDER_RE = re.compile(
    r"(?i)^(?:x+|\*+|<[^>]*>|\$\{?[A-Z_][A-Z0-9_]*\}?|password|changeme|your[_-].*|example.*|dummy.*|placeholder.*)$"
)


@dataclass
class SecretFinding:
    """A detected secret. `masked_preview` never contains the full secret."""

    file: str
    line: int | None
    rule_id: str
    description: str
    masked_preview: str
    severity: str = "CRITICAL"


@dataclass
class ScanResult:
    findings: list[SecretFinding] = field(default_factory=list)
    redacted_files: list[FileDiff] = field(default_factory=list)

    @property
    def has_secrets(self) -> bool:
        return bool(self.findings)


def mask_value(value: str) -> str:
    """Show only a short prefix of the secret, e.g. `AKIA****`."""
    visible = min(4, max(len(value) // 5, 0))
    return f"{value[:visible]}{'*' * 8}"


def _is_placeholder(value: str) -> bool:
    return bool(_PLACEHOLDER_RE.match(value.strip()))


def scan_line(text: str) -> tuple[str, list[tuple[SecretRule, str]]]:
    """Scan one line. Returns (redacted_text, [(rule, matched_secret), ...])."""
    hits: list[tuple[SecretRule, str]] = []
    redacted = text

    for rule in SECRET_RULES:
        spans: list[tuple[int, int, str]] = []
        for match in rule.pattern.finditer(redacted):
            start, end = match.span(rule.group)
            value = match.group(rule.group)
            if not value or REDACTED in value or _is_placeholder(value):
                continue
            spans.append((start, end, value))
        # Replace from the end so earlier offsets remain valid.
        for start, end, value in reversed(spans):
            redacted = redacted[:start] + REDACTED + redacted[end:]
        hits.extend((rule, value) for _, _, value in spans)

    return redacted, hits


def _iter_hunk_lines(diff_content: str):
    """Yield (raw_line, new_file_line_number | None, is_added) for each diff line."""
    hunk_re = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
    new_line: int | None = None
    for raw in diff_content.splitlines():
        header = hunk_re.match(raw)
        if header:
            new_line = int(header.group(1))
            yield raw, None, False
            continue
        if new_line is None:
            yield raw, None, False
            continue
        if raw.startswith("+"):
            yield raw, new_line, True
            new_line += 1
        elif raw.startswith("-"):
            yield raw, None, False
        else:
            yield raw, new_line, False
            new_line += 1


_PRIVATE_KEY_END_RE = re.compile(
    r"-----END (?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY(?: BLOCK)?-----"
)


def _redact_diff_body_line(raw: str) -> str:
    """Replace the payload of a diff content line with REDACTED while keeping its +/-/space prefix."""
    if raw and raw[0] in ("+", "-", " "):
        return f"{raw[0]}{REDACTED}"
    return REDACTED


def scan_file_diff(file_diff: FileDiff) -> tuple[FileDiff, list[SecretFinding]]:
    """Scan a file diff. Every line (including removed/context) is redacted so it
    never reaches the LLM, but only ADDED lines are reported as findings."""
    findings: list[SecretFinding] = []
    out_lines: list[str] = []
    in_private_key = False

    for raw, line_no, is_added in _iter_hunk_lines(file_diff.diff_content):
        if raw.startswith("@@ "):
            in_private_key = False
            out_lines.append(raw)
            continue

        if in_private_key:
            out_lines.append(_redact_diff_body_line(raw))
            if _PRIVATE_KEY_END_RE.search(raw):
                in_private_key = False
            continue

        redacted, hits = scan_line(raw)
        if any(rule.rule_id == "private-key" for rule, _ in hits):
            if not _PRIVATE_KEY_END_RE.search(raw):
                in_private_key = True

        out_lines.append(redacted)
        if is_added:
            for rule, value in hits:
                findings.append(
                    SecretFinding(
                        file=file_diff.path,
                        line=line_no,
                        rule_id=rule.rule_id,
                        description=rule.description,
                        masked_preview=mask_value(value),
                    )
                )

    redacted_diff = FileDiff(
        path=file_diff.path,
        old_path=file_diff.old_path,
        status=file_diff.status,
        additions=file_diff.additions,
        deletions=file_diff.deletions,
        is_binary=file_diff.is_binary,
        diff_content="\n".join(out_lines),
    )
    return redacted_diff, findings


_SAFE_ENV_SUFFIXES = (".example", ".sample", ".template", ".dist")


def is_sensitive_env_file(path: str) -> bool:
    """True for `.env`, `.env.local`, `config/.env.prod`... but not `.env.example`."""
    name = path.replace("\\", "/").rsplit("/", 1)[-1].lower()
    if not (name == ".env" or name.startswith(".env.")):
        return False
    return not name.endswith(_SAFE_ENV_SUFFIXES)


def _redact_entire_env_diff(file_diff: FileDiff) -> FileDiff:
    """Redact all hunk content lines of a sensitive .env file so no values reach the LLM."""
    out_lines: list[str] = []
    in_hunk = False
    for raw in file_diff.diff_content.splitlines():
        if raw.startswith("@@ "):
            in_hunk = True
            out_lines.append(raw)
        elif in_hunk:
            out_lines.append(_redact_diff_body_line(raw))
        else:
            out_lines.append(raw)

    return FileDiff(
        path=file_diff.path,
        old_path=file_diff.old_path,
        status=file_diff.status,
        additions=file_diff.additions,
        deletions=file_diff.deletions,
        is_binary=file_diff.is_binary,
        diff_content="\n".join(out_lines),
    )


def scan_diffs(file_diffs: list[FileDiff]) -> ScanResult:
    """Scan all file diffs and return findings plus redacted copies."""
    result = ScanResult()
    for file_diff in file_diffs:
        sensitive_env = is_sensitive_env_file(file_diff.path)
        if file_diff.status != "deleted" and sensitive_env:
            result.findings.append(
                SecretFinding(
                    file=file_diff.path,
                    line=None,
                    rule_id="env-file",
                    description="Environment file should not be committed",
                    masked_preview="(whole file)",
                )
            )
        redacted, findings = scan_file_diff(file_diff)
        if sensitive_env:
            redacted = _redact_entire_env_diff(redacted)
        result.redacted_files.append(redacted)
        result.findings.extend(findings)
    return result
