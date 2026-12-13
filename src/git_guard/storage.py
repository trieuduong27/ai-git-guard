"""SQLite persistence for audit logs and token usage statistics."""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from git_guard.models import AuditRecord

DEFAULT_DB_PATH = Path.home() / ".git-guard" / "history.db"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    repo_name TEXT NOT NULL,
    branch_name TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    files_checked INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    estimated_cost_usd REAL,
    safety_score INTEGER,
    critical_count INTEGER NOT NULL DEFAULT 0,
    high_count INTEGER NOT NULL DEFAULT 0,
    report_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audit_logs_timestamp ON audit_logs (timestamp);
CREATE INDEX IF NOT EXISTS idx_audit_logs_repo ON audit_logs (repo_name);
"""


@dataclass
class PeriodUsage:
    runs: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


@dataclass
class BreakdownItem:
    label: str
    runs: int
    total_tokens: int
    estimated_cost_usd: float


@dataclass
class UsageStats:
    today: PeriodUsage = field(default_factory=PeriodUsage)
    last_7_days: PeriodUsage = field(default_factory=PeriodUsage)
    month: PeriodUsage = field(default_factory=PeriodUsage)
    all_time: PeriodUsage = field(default_factory=PeriodUsage)
    by_repo: list[BreakdownItem] = field(default_factory=list)
    by_model: list[BreakdownItem] = field(default_factory=list)


def resolve_db_path(db_path: Path | None = None) -> Path:
    """Resolve the SQLite database path (explicit arg > env var > default)."""
    if db_path is not None:
        return db_path
    env_override = os.getenv("GIT_GUARD_DB_PATH", "").strip()
    if env_override:
        return Path(env_override)
    return DEFAULT_DB_PATH


def init_db(db_path: Path | None = None) -> Path:
    """Ensure the SQLite database and `audit_logs` table exist."""
    path = resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.executescript(_SCHEMA_SQL)
    return path


def _row_to_record(row: sqlite3.Row) -> AuditRecord:
    return AuditRecord(
        id=row["id"],
        timestamp=row["timestamp"],
        repo_name=row["repo_name"],
        branch_name=row["branch_name"],
        provider=row["provider"],
        model=row["model"],
        files_checked=row["files_checked"],
        input_tokens=row["input_tokens"],
        output_tokens=row["output_tokens"],
        total_tokens=row["total_tokens"],
        estimated_cost_usd=row["estimated_cost_usd"],
        safety_score=row["safety_score"],
        critical_count=row["critical_count"],
        high_count=row["high_count"],
        report_json=row["report_json"],
    )


def save_audit_record(record: AuditRecord, db_path: Path | None = None) -> int:
    """Insert an AuditRecord into SQLite and return its generated row ID."""
    path = init_db(db_path)
    with sqlite3.connect(path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO audit_logs (
                timestamp, repo_name, branch_name, provider, model,
                files_checked, input_tokens, output_tokens, total_tokens,
                estimated_cost_usd, safety_score, critical_count, high_count, report_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.timestamp,
                record.repo_name,
                record.branch_name,
                record.provider,
                record.model,
                record.files_checked,
                record.input_tokens,
                record.output_tokens,
                record.total_tokens,
                record.estimated_cost_usd,
                record.safety_score,
                record.critical_count,
                record.high_count,
                record.report_json,
            ),
        )
        return int(cursor.lastrowid or 0)


def list_audit_records(
    *,
    limit: int = 20,
    repo_name: str | None = None,
    db_path: Path | None = None,
) -> list[AuditRecord]:
    """Return the most recent audit records, optionally filtered by repo_name."""
    path = init_db(db_path)
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        if repo_name:
            rows = conn.execute(
                """
                SELECT * FROM audit_logs
                WHERE repo_name = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (repo_name, max(1, limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM audit_logs
                ORDER BY id DESC
                LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()
    return [_row_to_record(row) for row in rows]


def get_audit_record(record_id: int, db_path: Path | None = None) -> AuditRecord | None:
    """Fetch a single audit record by ID."""
    path = init_db(db_path)
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM audit_logs WHERE id = ?",
            (record_id,),
        ).fetchone()
    return _row_to_record(row) if row is not None else None


def _query_period(
    conn: sqlite3.Connection,
    where_clause: str = "",
    params: tuple[object, ...] = (),
) -> PeriodUsage:
    sql = """
        SELECT
            COUNT(*) AS runs,
            COALESCE(SUM(input_tokens), 0) AS input_tokens,
            COALESCE(SUM(output_tokens), 0) AS output_tokens,
            COALESCE(SUM(total_tokens), 0) AS total_tokens,
            COALESCE(SUM(COALESCE(estimated_cost_usd, 0.0)), 0.0) AS estimated_cost_usd
        FROM audit_logs
    """
    if where_clause:
        sql += f" WHERE {where_clause}"
    row = conn.execute(sql, params).fetchone()
    if row is None:
        return PeriodUsage()
    return PeriodUsage(
        runs=int(row["runs"]),
        input_tokens=int(row["input_tokens"]),
        output_tokens=int(row["output_tokens"]),
        total_tokens=int(row["total_tokens"]),
        estimated_cost_usd=float(row["estimated_cost_usd"]),
    )


def get_usage_stats(
    *,
    repo_name: str | None = None,
    db_path: Path | None = None,
    now: datetime | None = None,
) -> UsageStats:
    """Aggregate today, last-7-days, current-month, and all-time token consumption."""
    path = init_db(db_path)
    current = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    today_prefix = current.strftime("%Y-%m-%d")
    seven_days_ago_prefix = (current - timedelta(days=6)).strftime("%Y-%m-%d")
    month_prefix = current.strftime("%Y-%m")

    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row

        if repo_name:
            today = _query_period(
                conn,
                "repo_name = ? AND substr(timestamp, 1, 10) = ?",
                (repo_name, today_prefix),
            )
            last_7_days = _query_period(
                conn,
                "repo_name = ? AND substr(timestamp, 1, 10) >= ? AND substr(timestamp, 1, 10) <= ?",
                (repo_name, seven_days_ago_prefix, today_prefix),
            )
            month = _query_period(
                conn,
                "repo_name = ? AND substr(timestamp, 1, 7) = ?",
                (repo_name, month_prefix),
            )
            all_time = _query_period(conn, "repo_name = ?", (repo_name,))
            repo_filter_sql = "WHERE repo_name = ?"
            repo_params: tuple[object, ...] = (repo_name,)
        else:
            today = _query_period(conn, "substr(timestamp, 1, 10) = ?", (today_prefix,))
            last_7_days = _query_period(
                conn,
                "substr(timestamp, 1, 10) >= ? AND substr(timestamp, 1, 10) <= ?",
                (seven_days_ago_prefix, today_prefix),
            )
            month = _query_period(conn, "substr(timestamp, 1, 7) = ?", (month_prefix,))
            all_time = _query_period(conn)
            repo_filter_sql = ""
            repo_params = ()

        repo_rows = conn.execute(
            f"""
            SELECT
                repo_name AS label,
                COUNT(*) AS runs,
                COALESCE(SUM(total_tokens), 0) AS total_tokens,
                COALESCE(SUM(COALESCE(estimated_cost_usd, 0.0)), 0.0) AS estimated_cost_usd
            FROM audit_logs
            {repo_filter_sql}
            GROUP BY repo_name
            ORDER BY total_tokens DESC
            LIMIT 10
            """,
            repo_params,
        ).fetchall()

        model_rows = conn.execute(
            f"""
            SELECT
                provider || '/' || model AS label,
                COUNT(*) AS runs,
                COALESCE(SUM(total_tokens), 0) AS total_tokens,
                COALESCE(SUM(COALESCE(estimated_cost_usd, 0.0)), 0.0) AS estimated_cost_usd
            FROM audit_logs
            {repo_filter_sql}
            GROUP BY provider, model
            ORDER BY total_tokens DESC
            LIMIT 10
            """,
            repo_params,
        ).fetchall()

    return UsageStats(
        today=today,
        last_7_days=last_7_days,
        month=month,
        all_time=all_time,
        by_repo=[
            BreakdownItem(
                label=str(r["label"]),
                runs=int(r["runs"]),
                total_tokens=int(r["total_tokens"]),
                estimated_cost_usd=float(r["estimated_cost_usd"]),
            )
            for r in repo_rows
        ],
        by_model=[
            BreakdownItem(
                label=str(r["label"]),
                runs=int(r["runs"]),
                total_tokens=int(r["total_tokens"]),
                estimated_cost_usd=float(r["estimated_cost_usd"]),
            )
            for r in model_rows
        ],
    )