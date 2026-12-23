"""Chapters 29-32: why graphs exist, first graph, schemas, reducers."""

from __future__ import annotations

import operator
from typing import Annotated, Literal

from typing_extensions import NotRequired, TypedDict

from langgraph.errors import InvalidUpdateError
from langgraph.graph import END, START, StateGraph


def naive_approval(decision: str) -> str:
    """A plain Python loop can approve once, but it does not persist state."""
    if decision not in {"approve", "revise"}:
        raise ValueError("decision must be approve or revise")
    return "published-mock-event" if decision == "approve" else "needs-revision"


class HiringState(TypedDict):
    request: str
    decision: NotRequired[str]
    status: NotRequired[str]
    application_count: NotRequired[int]
    outcome: NotRequired[str]


def draft_request(state: HiringState) -> dict:
    return {"status": f"draft:{state['request']}"}


def record_decision(state: HiringState) -> dict:
    decision = state.get("decision", "revise")
    if decision == "approve":
        return {"status": "approved-simulated"}
    return {"status": "needs-revision"}


def publish_mock(state: HiringState) -> dict:  # noqa: ARG001
    return {"status": "published-mock-event"}


def route_applications(state: HiringState) -> dict:
    count = state.get("application_count")
    if count is None:
        return {"outcome": "waiting-for-external-count"}
    if count < 0:
        raise ValueError("application_count must be non-negative")
    if count == 0:
        return {"outcome": "no-applications-yet"}
    return {"outcome": "simulated-onboarding"}


def after_decision(state: HiringState) -> Literal["publish", "stop"]:
    return "publish" if state.get("status") == "approved-simulated" else "stop"


def build_hiring_graph():
    builder = StateGraph(HiringState)
    builder.add_node("draft", draft_request)
    builder.add_node("decide", record_decision)
    builder.add_node("publish", publish_mock)
    builder.add_node("route", route_applications)
    builder.add_edge(START, "draft")
    builder.add_edge("draft", "decide")
    builder.add_conditional_edges("decide", after_decision, {"publish": "publish", "stop": END})
    builder.add_edge("publish", "route")
    builder.add_edge("route", END)
    return builder.compile()


class InvoiceState(TypedDict):
    unit_price: int
    quantity: int
    total: NotRequired[int]
    discount: NotRequired[int]
    receipt: NotRequired[str]


def calculate(state: InvoiceState) -> dict:
    if state["quantity"] < 0 or state["unit_price"] < 0:
        raise ValueError("Price and quantity must be non-negative")
    return {"total": state["unit_price"] * state["quantity"]}


def apply_discount(state: InvoiceState) -> dict:
    # Teaching discount: 10 percent off totals of 100 or more. Not a tax engine.
    total = state["total"]
    discount = total // 10 if total >= 100 else 0
    return {"discount": discount, "total": total - discount}


def format_receipt(state: InvoiceState) -> dict:
    return {"receipt": f"Total: {state['total']} INR"}


def build_invoice_graph(two_node: bool = False):
    builder = StateGraph(InvoiceState)
    builder.add_node("calculate", calculate)
    if two_node:
        builder.add_node("discount", apply_discount)
        builder.add_node("receipt", format_receipt)
        builder.add_edge(START, "calculate")
        builder.add_edge("calculate", "discount")
        builder.add_edge("discount", "receipt")
        builder.add_edge("receipt", END)
    else:
        builder.add_edge(START, "calculate")
        builder.add_edge("calculate", END)
    return builder.compile()


class ReviewInput(TypedDict):
    text: str


class ReviewOutput(TypedDict):
    verdict: str


class ReviewState(ReviewInput):
    words: NotRequired[int]
    internal_flag: NotRequired[str]
    verdict: NotRequired[str]


def count_words(state: ReviewState) -> dict:
    return {"words": len(state["text"].split()), "internal_flag": "counted"}


def judge(state: ReviewState) -> dict:
    verdict = "short" if state["words"] < 5 else "long-enough"
    return {"verdict": verdict}


def build_review_graph():
    builder = StateGraph(ReviewState, input_schema=ReviewInput, output_schema=ReviewOutput)
    builder.add_node("count", count_words)
    builder.add_node("judge", judge)
    builder.add_edge(START, "count")
    builder.add_edge("count", "judge")
    builder.add_edge("judge", END)
    return builder.compile()


class ConflictState(TypedDict):
    note: str


def left_note(state: ConflictState) -> dict:  # noqa: ARG001
    return {"note": "left"}


def right_note(state: ConflictState) -> dict:  # noqa: ARG001
    return {"note": "right"}


def build_conflict_graph():
    builder = StateGraph(ConflictState)
    builder.add_node("left", left_note)
    builder.add_node("right", right_note)
    builder.add_edge(START, "left")
    builder.add_edge(START, "right")
    builder.add_edge("left", END)
    builder.add_edge("right", END)
    return builder.compile()


class ObservationState(TypedDict):
    observations: Annotated[list[str], operator.add]


def observe_a(state: ObservationState) -> dict:  # noqa: ARG001
    return {"observations": ["A"]}


def observe_b(state: ObservationState) -> dict:  # noqa: ARG001
    return {"observations": ["B"]}


def build_reducer_graph():
    builder = StateGraph(ObservationState)
    builder.add_node("a", observe_a)
    builder.add_node("b", observe_b)
    builder.add_edge(START, "a")
    builder.add_edge(START, "b")
    builder.add_edge("a", END)
    builder.add_edge("b", END)
    return builder.compile()


def run_conflict() -> None:
    build_conflict_graph().invoke({"note": ""})


__all__ = [
    "InvalidUpdateError",
    "Literal",
    "build_conflict_graph",
    "build_hiring_graph",
    "build_invoice_graph",
    "build_reducer_graph",
    "build_review_graph",
    "naive_approval",
    "run_conflict",
]
