"""Bounded read-only SQLite scoring for trusted in-memory teaching fixtures (Chapter 94)."""

from __future__ import annotations

import re
import sqlite3
from collections import Counter
from math import gcd, isfinite
from time import monotonic
from typing import Any, Sequence

ALLOWED_TABLES = frozenset({"teams", "matches", "deliveries"})
ALLOWED_SQLITE_ACTIONS = frozenset({
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
})
ALLOWED_SQLITE_FUNCTIONS = frozenset({
    "abs", "avg", "coalesce", "count", "glob", "ifnull", "length", "like", "lower", "ltrim",
    "max", "min", "nullif", "replace", "round", "rtrim", "substr", "sum", "total", "trim", "upper",
})
_SELECT_PREFIX = re.compile(r"SELECT\b", re.IGNORECASE | re.ASCII)
_LIMITS = {
    sqlite3.SQLITE_LIMIT_LENGTH: 16_384,
    sqlite3.SQLITE_LIMIT_SQL_LENGTH: 4_096,
    sqlite3.SQLITE_LIMIT_COLUMN: 32,
    sqlite3.SQLITE_LIMIT_EXPR_DEPTH: 32,
    sqlite3.SQLITE_LIMIT_COMPOUND_SELECT: 8,
    sqlite3.SQLITE_LIMIT_VDBE_OP: 10_000,
    sqlite3.SQLITE_LIMIT_FUNCTION_ARG: 16,
    sqlite3.SQLITE_LIMIT_LIKE_PATTERN_LENGTH: 512,
    sqlite3.SQLITE_LIMIT_ATTACHED: 0,
    sqlite3.SQLITE_LIMIT_WORKER_THREADS: 0,
}


def _normalize_cell(val: Any, *, float_decimals: int = 4) -> Any:
    if val is None:
        return ("__NULL__",)
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, float):
        return round(val, float_decimals)
    if isinstance(val, int):
        return val
    return str(val)


def normalize_rows(rows: Sequence[tuple[Any, ...]], *, float_decimals: int = 4) -> list[tuple[Any, ...]]:
    return [tuple(_normalize_cell(cell, float_decimals=float_decimals) for cell in row) for row in rows]


def compare_rows(
    expected: Sequence[tuple[Any, ...]],
    actual: Sequence[tuple[Any, ...]],
    *,
    order_sensitive: bool,
    float_decimals: int = 4,
) -> bool:
    """Compare SQL result rows preserving multiplicity (Counter) and normalized NULL/float semantics."""
    exp_n = normalize_rows(expected, float_decimals=float_decimals)
    act_n = normalize_rows(actual, float_decimals=float_decimals)
    if order_sensitive:
        return exp_n == act_n
    return Counter(exp_n) == Counter(act_n)


def execute_readonly_select(
    con: sqlite3.Connection,
    sql: str,
    *,
    allowed_tables: frozenset[str] = ALLOWED_TABLES,
    max_rows: int = 200,
    max_vm_steps: int = 50_000,
    timeout_s: float = 0.2,
) -> list[tuple[Any, ...]]:
    """Run one SELECT on a dedicated, trusted in-memory fixture connection.

    Does not isolate untrusted databases, custom functions, collations, or connection
    settings. The clock limit is cooperative; this is not a production sandbox.
    """
    if not isinstance(sql, str):
        raise ValueError("SQL must be a string")
    sql_limit = _LIMITS[sqlite3.SQLITE_LIMIT_SQL_LENGTH]
    if len(sql) > sql_limit or len(sql.encode("utf-8")) > sql_limit:
        raise ValueError("SQL exceeds the fixture statement length limit")
    cleaned = sql.strip()
    if not _SELECT_PREFIX.match(cleaned):
        raise PermissionError("Only SELECT queries are permitted")
    if type(max_rows) is not int or not 1 <= max_rows <= 1_000:
        raise ValueError("max_rows must be between 1 and 1000")
    if type(max_vm_steps) is not int or not 1 <= max_vm_steps <= 100_000:
        raise ValueError("max_vm_steps must be between 1 and 100000")
    if type(timeout_s) not in (int, float) or not 0 < timeout_s <= 1 or not isfinite(timeout_s):
        raise ValueError("timeout_s must be finite and in (0, 1]")
    if not isinstance(allowed_tables, frozenset) or not allowed_tables <= ALLOWED_TABLES:
        raise ValueError("allowed_tables must be a subset of the teaching fixture tables")
    if con.execute("PRAGMA database_list").fetchall() != [(0, "main", "")]:
        raise PermissionError("Only a dedicated in-memory fixture database is supported")

    def authorizer(action: int, arg1: str | None, arg2: str | None, dbname: str | None, source: str | None) -> int:
        if source is not None or action not in ALLOWED_SQLITE_ACTIONS:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in ALLOWED_SQLITE_FUNCTIONS:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ and arg1 in allowed_tables:
            # COUNT(*) can report an empty column and no schema on SQLite 3.45.
            if dbname == "main" or (dbname is None and arg2 == ""):
                return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    interval = gcd(100, max_vm_steps)
    deadline = monotonic() + timeout_s
    steps = 0
    limit_reached: str | None = None

    def progress_handler() -> int:
        nonlocal steps, limit_reached
        steps += interval
        if monotonic() >= deadline:
            limit_reached = "deadline"
        elif steps >= max_vm_steps:
            limit_reached = "vm"
        return int(limit_reached is not None)

    old_limits: dict[int, int] = {}
    cur: sqlite3.Cursor | None = None
    try:
        for category, cap in _LIMITS.items():
            old_limits[category] = con.getlimit(category)
            con.setlimit(category, min(old_limits[category], cap))
        con.set_authorizer(authorizer)
        con.set_progress_handler(progress_handler, interval)
        # sqlite3.execute itself rejects multiple statements without parsing quoted semicolons as separators.
        cur = con.execute(cleaned)
        rows = cur.fetchmany(max_rows + 1)
        if monotonic() >= deadline:
            raise TimeoutError("Query exceeded the fixture deadline")
        if len(rows) > max_rows:
            raise RuntimeError(f"Query exceeded max_rows={max_rows}")
        return rows
    except sqlite3.Error as exc:
        if limit_reached == "deadline" or monotonic() >= deadline:
            raise TimeoutError("Query exceeded the fixture deadline") from exc
        if limit_reached == "vm":
            raise RuntimeError(f"Query exceeded max_vm_steps={max_vm_steps}") from exc
        raise
    finally:
        if cur is not None:
            cur.close()
        con.set_authorizer(None)
        con.set_progress_handler(None, 0)
        for category, previous in old_limits.items():
            con.setlimit(category, previous)


def evaluate_sql_pair(
    gold_sql: str,
    candidate_sql: str,
    databases: Sequence[sqlite3.Connection],
    *,
    order_sensitive: bool = False,
) -> dict[str, Any]:
    """Run candidate SQL against every fixture DB; all DBs must match to reduce accidental equivalence."""
    if not databases:
        raise ValueError("Provide at least one fixture database")
    per_db: list[dict[str, Any]] = []
    for idx, db in enumerate(databases):
        gold_rows = execute_readonly_select(db, gold_sql)
        try:
            cand_rows = execute_readonly_select(db, candidate_sql)
        except Exception as exc:
            per_db.append({"db_index": idx, "passed": False, "error": f"{type(exc).__name__}: {exc}"})
            continue
        matched = compare_rows(gold_rows, cand_rows, order_sensitive=order_sensitive)
        per_db.append({
            "db_index": idx,
            "passed": matched,
            "error": None,
            "expected_count": len(gold_rows),
            "actual_count": len(cand_rows),
        })
    return {
        "passed": all(item["passed"] for item in per_db),
        "per_db": per_db,
    }
