from pathlib import Path

import pytest

from course.approvals import EFFECTS, resume_approval, start_approval
from course.mcp_demo.client import call_allowed
from course.pdf_rag import DocumentRegistry, write_fixture_pdf
from course.subgraphs import run_both
from course.tool_chat import calculator, framework_tool_route, run_tool_chat
from langchain_core.messages import AIMessage, HumanMessage


def test_tool_chat_calculator_and_search() -> None:
    calc = run_tool_chat("calc:add:2:3")
    assert calc["answer"] == "Result: 5.0"
    assert calc["tool_calls_used"] == 1
    assert "tool:calculator" in calc["status"]
    search = run_tool_chat("search:leave policy")
    assert "hr-26" in search["answer"]
    routed = framework_tool_route(
        {
            "messages": [
                HumanMessage(content="calc"),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "calculator",
                            "args": {"operation": "add", "a": 1, "b": 1},
                            "id": "call-1",
                            "type": "tool_call",
                        }
                    ],
                ),
            ]
        }
    )
    assert routed == "tools"


def test_calculator_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        calculator.invoke({"operation": "divide", "a": 1, "b": 0})
    with pytest.raises(ValueError):
        calculator.invoke({"operation": "power", "a": 2, "b": 3})


def test_local_mcp_allowlist() -> None:
    added = call_allowed("add", {"a": 2, "b": 3})
    assert added["text"] == "5"
    assert "delete_everything" in added["discovered"]
    with pytest.raises(PermissionError):
        call_allowed("delete_everything", {})


def test_pdf_isolation_duplicate_and_cleanup(tmp_path: Path) -> None:
    pdf = tmp_path / "leave.pdf"
    write_fixture_pdf(pdf, "India leave 2026 is 20 days.")
    registry = DocumentRegistry()
    registry.own("thread-a", "user-1")
    registry.own("thread-b", "user-2")
    data = pdf.read_bytes()
    first = registry.ingest("user-1", "thread-a", "leave.pdf", data)
    second = registry.ingest("user-1", "thread-a", "leave.pdf", data)
    assert first["duplicate"] is False
    assert second["duplicate"] is True
    assert all(not path.exists() for path in registry.temp_paths)
    owned = registry.retrieve("user-1", "thread-a", "leave 2026")
    assert owned["citations"]
    with pytest.raises(PermissionError):
        registry.retrieve("user-2", "thread-a", "leave 2026")
    other = registry.retrieve("user-2", "thread-b", "leave 2026")
    assert other["answer"] == "Insufficient evidence."
    with pytest.raises(ValueError):
        registry.ingest("user-1", "thread-a", "../leave.pdf", data)


def test_approval_reject_approve_and_duplicate() -> None:
    started = start_approval("thread-approve")
    assert "__interrupt__" in started["first"]
    rejected = resume_approval(started["app"], started["config"], {"decision": "reject"})
    assert rejected["status"] == "rejected"
    assert rejected.get("receipt", "") == ""

    started = start_approval("thread-approve-2", title="laptop")
    edited = resume_approval(
        started["app"],
        started["config"],
        {"decision": "edit", "params": {"title": "monitor"}},
    )
    assert edited["status"] == "executed"
    assert "monitor" in edited["receipt"]
    again = started["app"].invoke(
        {"request_id": "req-1", "action": "draft_ticket", "params": {"title": "monitor"}, "decision": "approve"},
        started["config"],
    )
    # A fresh review is a new interrupt, not a second effect for the same paused run.
    assert "__interrupt__" in again or again.get("status") in {"executed", "duplicate"}
    assert EFFECTS["req-1"].endswith("monitor")


def test_subgraph_styles_match() -> None:
    result = run_both("hello")
    assert result["wrapped"] == "namaste"
    assert result["shared"] == "namaste"
