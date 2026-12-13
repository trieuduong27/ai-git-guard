"""Unit tests for the local secret scanner.

Fake secrets are assembled at runtime so the repository itself never contains
literal key-shaped strings (avoids GitHub push protection false positives).
"""

from __future__ import annotations

import pytest

from git_guard.diff_parser import FileDiff, parse_diff
from git_guard.secret_scanner import (
    REDACTED,
    is_sensitive_env_file,
    mask_value,
    scan_diffs,
    scan_line,
)

FAKE_AWS = "AKIA" + "Z" * 16
FAKE_GOOGLE = "AIza" + "S" * 35
FAKE_GOOGLE_AQ = "AQ" + "." + "Ab3_x-" * 8
FAKE_OPENAI = "sk-" + "proj-" + "a1B2" * 8
FAKE_GITHUB = "ghp" + "_" + "x" * 36
FAKE_PRIVATE_KEY = "-----BEGIN " + "RSA PRIVATE KEY-----"
FAKE_DB_URL = "postgres://admin:" + "S3cretPass" + "@db.local:5432/app"


@pytest.mark.parametrize(
    ("line", "rule_id", "secret"),
    [
        (f'AWS_KEY = "{FAKE_AWS}"', "aws-access-key-id", FAKE_AWS),
        (f"GEMINI_API_KEY={FAKE_GOOGLE}", "google-api-key", FAKE_GOOGLE),
        (f'key = "{FAKE_GOOGLE_AQ}"', "google-api-key-aq", FAKE_GOOGLE_AQ),
        (f"client = OpenAI(api_key='{FAKE_OPENAI}')", "openai-api-key", FAKE_OPENAI),
        (f"token: {FAKE_GITHUB}", "github-pat", FAKE_GITHUB),
        (FAKE_PRIVATE_KEY, "private-key", FAKE_PRIVATE_KEY),
        (f'DATABASE_URL="{FAKE_DB_URL}"', "db-connection-password", "S3cretPass"),
    ],
)
def test_scan_line_detects_and_redacts(line: str, rule_id: str, secret: str) -> None:
    redacted, hits = scan_line(line)
    assert [rule.rule_id for rule, _ in hits] == [rule_id]
    assert hits[0][1] == secret
    assert secret not in redacted
    assert REDACTED in redacted


@pytest.mark.parametrize(
    "line",
    [
        "GEMINI_API_KEY=your_gemini_api_key_here",
        "postgres://user:${DB_PASSWORD}@localhost/app",
        "postgres://user:<password>@localhost/app",
        "def skip_this(): return 'sk-short'",
        "print('hello world')",
        "AQ.short_value",
        "x = obj.AQ.attribute_name",
    ],
)
def test_scan_line_ignores_placeholders_and_clean_code(line: str) -> None:
    redacted, hits = scan_line(line)
    assert hits == []
    assert redacted == line


def test_mask_value_never_reveals_full_secret() -> None:
    masked = mask_value(FAKE_AWS)
    assert FAKE_AWS not in masked
    assert masked.startswith("AKIA")
    assert masked.endswith("********")


def test_scan_diffs_reports_line_numbers_only_for_added_lines() -> None:
    raw = (
        "diff --git a/src/settings.py b/src/settings.py\n"
        "index 111..222 100644\n"
        "--- a/src/settings.py\n"
        "+++ b/src/settings.py\n"
        "@@ -10,3 +10,4 @@\n"
        " DEBUG = False\n"
        f"-OLD_KEY = '{FAKE_GITHUB}'\n"
        "+import os\n"
        f"+API_KEY = '{FAKE_GOOGLE}'\n"
        " TIMEOUT = 30\n"
    )
    result = scan_diffs(parse_diff(raw))

    assert result.has_secrets
    assert len(result.findings) == 1  # removed line is not a finding
    finding = result.findings[0]
    assert finding.file == "src/settings.py"
    assert finding.line == 12
    assert finding.rule_id == "google-api-key"
    assert finding.severity == "CRITICAL"
    assert FAKE_GOOGLE not in finding.masked_preview

    # Both the added AND removed secret are redacted before reaching the LLM.
    redacted_diff = result.redacted_files[0].diff_content
    assert FAKE_GOOGLE not in redacted_diff
    assert FAKE_GITHUB not in redacted_diff
    assert redacted_diff.count(REDACTED) == 2


def test_scan_diffs_flags_committed_env_file() -> None:
    env_diff = FileDiff(
        path="config/.env",
        status="added",
        additions=2,
        diff_content=(
            "diff --git a/config/.env b/config/.env\n"
            "@@ -0,0 +1,2 @@\n"
            "+DEBUG=1\n"
            "+JWT_SECRET=my_custom_jwt_secret_value"
        ),
    )
    result = scan_diffs([env_diff])
    assert [f.rule_id for f in result.findings] == ["env-file"]
    redacted_content = result.redacted_files[0].diff_content
    assert "my_custom_jwt_secret_value" not in redacted_content
    assert "DEBUG=1" not in redacted_content
    assert REDACTED in redacted_content


def test_scan_diffs_redacts_multiline_private_key_body() -> None:
    end_marker = "-----END " + "RSA PRIVATE KEY-----"
    body_line = "MIIEpAIBAAKCAQEA7fakeKeyBodyContent1234567890"
    raw = (
        "diff --git a/keys/dev.pem b/keys/dev.pem\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/keys/dev.pem\n"
        "@@ -0,0 +1,4 @@\n"
        f"+{FAKE_PRIVATE_KEY}\n"
        f"+{body_line}\n"
        f"+{end_marker}\n"
        "+# trailing comment\n"
    )
    result = scan_diffs(parse_diff(raw))
    assert [f.rule_id for f in result.findings] == ["private-key"]
    redacted = result.redacted_files[0].diff_content
    assert FAKE_PRIVATE_KEY not in redacted
    assert body_line not in redacted
    assert end_marker not in redacted
    assert "# trailing comment" in redacted


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (".env", True),
        (".env.local", True),
        ("deploy/.env.production", True),
        (".env.example", False),
        (".env.sample", False),
        ("src/environment.py", False),
    ],
)
def test_is_sensitive_env_file(path: str, expected: bool) -> None:
    assert is_sensitive_env_file(path) is expected
