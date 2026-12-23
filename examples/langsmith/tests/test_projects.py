from pathlib import Path

import pytest
from pydantic import ValidationError

from course.planner import (
    Plan,
    RouterDecision,
    Task,
    deterministic_plan,
    plan_assets,
    run_send_plan,
    run_workers,
    safe_export_name,
    ReportHistory,
)
from projects.observed_handbook.run import run_capstone
from projects.planning_report.run import run_report


def test_planner_stable_order_and_validation() -> None:
    plan = deterministic_plan()
    text = run_workers(plan, finish_order=["t2", "t1"])
    assert text.splitlines()[0].startswith("1.")
    assert "src-leave" in text
    sent = run_send_plan(plan)
    assert sent == text
    assert sent.splitlines()[0].startswith("1.")
    with pytest.raises(ValidationError):
        Plan(title="x", audience="y", tone="z", tasks=[])
    with pytest.raises(ValidationError):
        Plan(
            title="x",
            audience="y",
            tone="z",
            tasks=[
                Task(id="t1", position=1, goal="a"),
                Task(id="t1", position=2, goal="b"),
            ],
        )
    decision = RouterDecision(mode="hybrid", queries=["leave policy"], needs_research=True)
    assert decision.mode == "hybrid"
    with pytest.raises(ValidationError):
        RouterDecision(mode="closed_book", queries=[], needs_research=True)
    assert plan_assets(0) == []
    with pytest.raises(ValueError):
        plan_assets(4)
    history = ReportHistory()
    history.save("user-1", "run-1", text)
    assert history.list_for("user-2") == []
    assert history.list_for("user-1")[0]["run_id"] == "run-1"


def test_export_and_report(tmp_path: Path) -> None:
    result = run_report(tmp_path)
    assert Path(result["path"]).read_text(encoding="utf-8") == result["text"]
    with pytest.raises(ValueError):
        safe_export_name("../report.md")


def test_capstone_gate() -> None:
    result = run_capstone()
    assert result["verdict"] == "correct"
    assert "hr-26" in result["answer_citations"]
    assert result["reject_status"] == "rejected"
    assert result["eval_passed"] is True
    assert result["regression_blocked"] is True
    assert result["trace_metadata"]["api_key"] == "[redacted]"
    assert result["threads"] == {"thread-a": 2, "thread-b": 1}
