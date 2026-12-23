"""SQL execution-based evaluation, authorizer safety, and multi-DB fixture tests (Chapter 94)."""

import sqlite3
from contextlib import closing

import pytest

from course import sql_eval
from course.fixtures import DATASETS_DIR, build_cricket_db, load_jsonl
from course.sql_eval import compare_rows, evaluate_sql_pair, execute_readonly_select


def test_compare_rows_order_and_multiplicity():
    gold = [("Team A", 2), ("Team B", 1)]
    pred = [("Team B", 1), ("Team A", 2)]
    assert compare_rows(gold, pred, order_sensitive=False)
    assert not compare_rows(gold, pred, order_sensitive=True)
    assert not compare_rows(gold, pred + [pred[0]], order_sensitive=False)


def test_all_22_sql_goldens_execute_cleanly_on_both_fixtures():
    db1 = build_cricket_db("primary")
    db2 = build_cricket_db("secondary")
    goldens = load_jsonl(DATASETS_DIR / "sql_goldens.jsonl")
    assert len(goldens) >= 20
    for item in goldens:
        res = evaluate_sql_pair(item["gold_sql"], item["gold_sql"], [db1, db2], order_sensitive=item["order_sensitive"])
        assert res["passed"], f"Failed {item['case_id']}: {res}"


def test_sql_authorizer_blocks_mutations_and_multi_db_catches_accidental_match():
    db1 = build_cricket_db("primary")
    db2 = build_cricket_db("secondary")

    for bad_sql in (
        "DROP TABLE matches",
        "DELETE FROM teams",
    ):
        with pytest.raises(PermissionError, match="Only SELECT"):
            execute_readonly_select(db1, bad_sql)
    with pytest.raises(sqlite3.ProgrammingError, match="one statement"):
        execute_readonly_select(db1, "SELECT 1; SELECT 2")
    for denied_read in (
        "SELECT * FROM sqlite_master",
        "SELECT typeof(1)",
    ):
        with pytest.raises(sqlite3.DatabaseError, match="prohibited|authorized"):
            execute_readonly_select(db1, denied_read)
    assert execute_readonly_select(db1, "SELECT 'score; result';") == [("score; result",)]

    # Hardcoded literal matches primary DB count (5) but fails secondary DB count (4)!
    res = evaluate_sql_pair("SELECT COUNT(*) FROM matches", "SELECT 5", [db1, db2])
    assert res["per_db"][0]["passed"] is True
    assert res["per_db"][1]["passed"] is False
    assert res["passed"] is False


def test_sql_limits_and_deadline_keep_fixture_reusable(monkeypatch):
    with closing(build_cricket_db()) as db:
        original_sql_limit = db.getlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH)
        sql = "SELECT venue FROM matches"
        with pytest.raises(RuntimeError, match="max_rows"):
            execute_readonly_select(db, sql, max_rows=1)
        with pytest.raises(RuntimeError, match="max_vm_steps"):
            execute_readonly_select(db, sql, max_vm_steps=5)
        with pytest.raises(ValueError, match="statement length"):
            execute_readonly_select(db, "SELECT '" + "x" * 4096 + "'")
        with monkeypatch.context() as patched:
            ticks = iter([1.0, 2.0])
            patched.setattr(sql_eval, "monotonic", lambda: next(ticks))
            with pytest.raises(TimeoutError, match="deadline"):
                execute_readonly_select(db, "SELECT 1", timeout_s=0.1)
        assert db.getlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH) == original_sql_limit
        assert execute_readonly_select(db, "SELECT COUNT(*) FROM matches") == [(5,)]


def test_sql_rejects_file_database(tmp_path):
    with closing(sqlite3.connect(tmp_path / "toy.sqlite")) as db:
        with pytest.raises(PermissionError, match="in-memory"):
            execute_readonly_select(db, "SELECT 1")
