"""Chapter 76: tool-level approval with interrupt and a fake receipt."""

from __future__ import annotations

from typing import Literal

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from typing_extensions import NotRequired, TypedDict


class ApprovalState(TypedDict):
    request_id: str
    action: str
    params: dict
    decision: NotRequired[str]
    receipt: NotRequired[str]
    status: NotRequired[str]


EFFECTS: dict[str, str] = {}


def review(state: ApprovalState) -> dict:
    payload = {
        "request_id": state["request_id"],
        "action": state["action"],
        "params": state["params"],
    }
    decision = interrupt(payload)
    if not isinstance(decision, dict) or decision.get("decision") not in {"approve", "edit", "reject"}:
        return {"status": "rejected", "decision": "reject"}
    if decision["decision"] == "edit":
        params = decision.get("params") or {}
        if "title" not in params or not str(params["title"]).strip():
            return {"status": "rejected", "decision": "reject"}
        return {"decision": "edit", "params": params, "status": "edited"}
    status = "rejected" if decision["decision"] == "reject" else decision["decision"]
    return {"decision": decision["decision"], "status": status}


def apply_effect(state: ApprovalState) -> dict:
    if state.get("decision") not in {"approve", "edit"}:
        return {"status": "no-effect", "receipt": ""}
    key = state["request_id"]
    if key in EFFECTS:
        return {"status": "duplicate", "receipt": EFFECTS[key]}
    receipt = f"mock-ticket:{key}:{state['params'].get('title', 'untitled')}"
    EFFECTS[key] = receipt
    return {"status": "executed", "receipt": receipt}


def route(state: ApprovalState) -> Literal["apply", "end"]:
    if state.get("decision") in {"approve", "edit"}:
        return "apply"
    return "end"


def build_approval_app():
    graph = StateGraph(ApprovalState)
    graph.add_node("review", review)
    graph.add_node("apply", apply_effect)
    graph.add_edge(START, "review")
    graph.add_conditional_edges("review", route, {"apply": "apply", "end": END})
    graph.add_edge("apply", END)
    return graph.compile(checkpointer=InMemorySaver())


def start_approval(thread_id: str, title: str = "printer") -> dict:
    EFFECTS.clear()
    app = build_approval_app()
    config = {"configurable": {"thread_id": thread_id}}
    first = app.invoke(
        {"request_id": "req-1", "action": "draft_ticket", "params": {"title": title}},
        config,
    )
    return {"app": app, "config": config, "first": first}


def resume_approval(app, config: dict, decision: dict) -> dict:
    return app.invoke(Command(resume=decision), config)
