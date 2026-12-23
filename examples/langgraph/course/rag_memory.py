"""Chapters 51-54: deterministic RAG, correction, agentic retrieval, memory store."""

from __future__ import annotations

from typing import Literal

from typing_extensions import NotRequired, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

from course.handbook import cite, retrieve


class RAGState(TypedDict):
    question: str
    role: str
    evidence: NotRequired[list[dict]]
    answer: NotRequired[str]
    citations: NotRequired[list[str]]
    status: NotRequired[str]
    attempts: NotRequired[int]


def authorize(state: RAGState) -> dict:
    if state["role"] not in {"learner", "engineering"}:
        raise PermissionError("role must be server-derived")
    return {"attempts": state.get("attempts", 0)}


def retrieve_node(state: RAGState) -> dict:
    docs = retrieve(state["question"], state["role"])
    return {"evidence": docs, "attempts": state.get("attempts", 0) + 1}


def generate_node(state: RAGState) -> dict:
    docs = state.get("evidence") or []
    if not docs:
        return {
            "answer": "Insufficient authorized evidence.",
            "citations": [],
            "status": "abstain",
        }
    citations = cite(docs)
    answer = " ".join(doc["text"] for doc in docs)
    return {"answer": answer, "citations": citations, "status": "answered"}


def build_rag_graph():
    builder = StateGraph(RAGState)
    builder.add_node("authorize", authorize)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("generate", generate_node)
    builder.add_edge(START, "authorize")
    builder.add_edge("authorize", "retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", END)
    return builder.compile()


def grade(state: RAGState) -> dict:
    docs = state.get("evidence") or []
    sufficient = bool(docs) and "2026" in state["question"]
    return {"status": "sufficient" if sufficient else "insufficient"}


def rewrite(state: RAGState) -> dict:
    return {"question": state["question"] + " 2026", "status": "rewritten"}


def after_grade(state: RAGState) -> Literal["generate", "rewrite", "abstain"]:
    if state.get("status") == "sufficient":
        return "generate"
    if state.get("attempts", 0) < 2:
        return "rewrite"
    return "abstain"


def abstain(state: RAGState) -> dict:  # noqa: ARG001
    return {"answer": "Insufficient authorized evidence after bounded correction.", "citations": [], "status": "abstain"}


def build_corrective_graph():
    builder = StateGraph(RAGState)
    builder.add_node("authorize", authorize)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("grade", grade)
    builder.add_node("rewrite", rewrite)
    builder.add_node("generate", generate_node)
    builder.add_node("abstain", abstain)
    builder.add_edge(START, "authorize")
    builder.add_edge("authorize", "retrieve")
    builder.add_edge("retrieve", "grade")
    builder.add_conditional_edges(
        "grade",
        after_grade,
        {"generate": "generate", "rewrite": "rewrite", "abstain": "abstain"},
    )
    builder.add_edge("rewrite", "retrieve")
    builder.add_edge("generate", END)
    builder.add_edge("abstain", END)
    return builder.compile()


def agentic_retrieve(question: str, role: str, max_hops: int = 2) -> dict:
    hops = 0
    evidence = []
    query = question
    while hops < max_hops:
        hops += 1
        evidence = retrieve(query, role)
        if evidence:
            break
        query = query + " leave"
    if not evidence:
        return {"answer": "abstain", "citations": [], "hops": hops}
    citations = cite(evidence)
    allowed = {doc["id"] for doc in retrieve(question + " " + query, role)} | set(citations)
    if not set(citations) <= allowed:
        raise PermissionError("citation escaped authorization")
    return {"answer": evidence[0]["text"], "citations": citations, "hops": hops}


def memory_demo():
    store = InMemoryStore()
    store.put(("user", "u1"), "tone", {"value": "short"})
    store.put(("user", "u2"), "tone", {"value": "formal"})
    saver = InMemorySaver()
    return store, saver


def read_preference(store: InMemoryStore, user_id: str) -> str | None:
    item = store.get(("user", user_id), "tone")
    return None if item is None else item.value["value"]


def delete_preference(store: InMemoryStore, user_id: str) -> None:
    store.delete(("user", user_id), "tone")
