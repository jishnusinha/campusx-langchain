"""Chapters 59-60: local serving helpers and the handbook capstone graph."""

from __future__ import annotations

import operator
from typing import Annotated, Literal

from typing_extensions import NotRequired, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from course.handbook import cite, retrieve

RECEIPTS: dict[str, str] = {}


class CapstoneState(TypedDict):
    question: str
    role: str
    user_id: str
    evidence: NotRequired[list[dict]]
    attempts: NotRequired[int]
    answer: NotRequired[str]
    citations: NotRequired[list[str]]
    status: NotRequired[str]
    draft: NotRequired[str]
    outcome: NotRequired[str]
    receipt: NotRequired[str]
    audit: Annotated[list[str], operator.add]


def classify(state: CapstoneState) -> dict:
    if "ticket" in state["question"].lower():
        return {"status": "ticket", "audit": ["route:ticket"]}
    return {"status": "question", "audit": ["route:question"]}


def route(state: CapstoneState) -> Literal["retrieve", "draft"]:
    return "draft" if state["status"] == "ticket" else "retrieve"


def retrieve_node(state: CapstoneState) -> dict:
    if state["role"] not in {"learner", "engineering"}:
        raise PermissionError("unauthorized role")
    docs = retrieve(state["question"], state["role"])
    return {"evidence": docs, "attempts": state.get("attempts", 0) + 1, "audit": [f"retrieve:{len(docs)}"]}


def grade(state: CapstoneState) -> dict:
    ok = bool(state.get("evidence"))
    return {"status": "sufficient" if ok else "insufficient", "audit": [f"grade:{ok}"]}


def after_grade(state: CapstoneState) -> Literal["answer", "rewrite", "abstain"]:
    if state["status"] == "sufficient":
        return "answer"
    if state.get("attempts", 0) < 2:
        return "rewrite"
    return "abstain"


def rewrite(state: CapstoneState) -> dict:
    return {"question": state["question"] + " 2026", "audit": ["rewrite"]}


def answer(state: CapstoneState) -> dict:
    docs = state.get("evidence") or []
    allowed = set()
    for document in retrieve(state["question"], state["role"]):
        allowed.add(document["id"])

    citations = []
    for document_id in cite(docs):
        if document_id in allowed:
            citations.append(document_id)

    if not citations:
        return {"answer": "Insufficient authorized evidence.", "citations": [], "status": "abstain", "audit": ["abstain"]}

    cited_texts = []
    for document in docs:
        if document["id"] in citations:
            cited_texts.append(document["text"])
    text = " ".join(cited_texts)
    return {"answer": text, "citations": citations, "status": "answered", "audit": ["answer"]}


def abstain(state: CapstoneState) -> dict:  # noqa: ARG001
    return {
        "answer": "Insufficient authorized evidence after one correction.",
        "citations": [],
        "status": "abstain",
        "audit": ["abstain"],
    }


def draft_ticket(state: CapstoneState) -> dict:
    return {"draft": f"Simulated ticket for {state['user_id']}: {state['question']}", "audit": ["draft"]}


def approve(state: CapstoneState) -> dict:
    decision = interrupt({"draft": state["draft"], "question": "Approve simulated ticket?"})
    if decision not in {"approve", "reject"}:
        raise ValueError("decision must be approve or reject")
    return {"outcome": decision, "audit": [f"decision:{decision}"]}


def effect(state: CapstoneState) -> dict:
    if state.get("outcome") != "approve":
        return {"receipt": "no-effect", "status": "rejected", "answer": "Ticket was not created.", "audit": ["reject"]}
    key = f"{state['user_id']}:{state['draft']}"
    RECEIPTS.setdefault(key, f"receipt:{key}")
    return {
        "receipt": RECEIPTS[key],
        "status": "approved",
        "answer": "Simulated ticket recorded.",
        "audit": ["effect"],
    }


def after_approval(state: CapstoneState) -> Literal["effect", "reject"]:
    return "effect" if state.get("outcome") == "approve" else "reject"


def reject(state: CapstoneState) -> dict:  # noqa: ARG001
    return {"receipt": "no-effect", "status": "rejected", "answer": "Ticket was not created.", "audit": ["reject"]}


def build_capstone(checkpointer: SqliteSaver):
    builder = StateGraph(CapstoneState)
    builder.add_node("classify", classify)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("grade", grade)
    builder.add_node("rewrite", rewrite)
    builder.add_node("answer", answer)
    builder.add_node("abstain", abstain)
    builder.add_node("draft", draft_ticket)
    builder.add_node("approve", approve)
    builder.add_node("effect", effect)
    builder.add_node("reject", reject)
    builder.add_edge(START, "classify")
    builder.add_conditional_edges("classify", route, {"retrieve": "retrieve", "draft": "draft"})
    builder.add_edge("retrieve", "grade")
    builder.add_conditional_edges("grade", after_grade, {"answer": "answer", "rewrite": "rewrite", "abstain": "abstain"})
    builder.add_edge("rewrite", "retrieve")
    builder.add_edge("answer", END)
    builder.add_edge("abstain", END)
    builder.add_edge("draft", "approve")
    builder.add_conditional_edges("approve", after_approval, {"effect": "effect", "reject": "reject"})
    builder.add_edge("effect", END)
    builder.add_edge("reject", END)
    return builder.compile(checkpointer=checkpointer)


def resume(app, thread_id: str, decision: str):
    return app.invoke(Command(resume=decision), config={"configurable": {"thread_id": thread_id}})
