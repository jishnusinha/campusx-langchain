"""Chapters 38-42: messages, checkpoints, time travel, interrupts, retries."""

from __future__ import annotations

from typing import Annotated

from typing_extensions import NotRequired, TypedDict

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, RetryPolicy, interrupt

from course.fakes import EchoModel


def echo_node(state: MessagesState) -> dict:
    model = EchoModel()
    return {"messages": [model.invoke(state["messages"])]}


def build_chat_graph(checkpointer=None):
    builder = StateGraph(MessagesState)
    builder.add_node("echo", echo_node)
    builder.add_edge(START, "echo")
    builder.add_edge("echo", END)
    return builder.compile(checkpointer=checkpointer)


def replace_same_id() -> list:
    first = [HumanMessage(content="hello", id="h1")]
    updated = add_messages(first, [HumanMessage(content="hello again", id="h1")])
    return updated


class JokeState(TypedDict):
    topic: str
    joke: NotRequired[str]
    explanation: NotRequired[str]


def write_joke(state: JokeState) -> dict:
    return {"joke": f"Why did the {state['topic']} cross the road? Teaching checkpoint."}


def explain(state: JokeState) -> dict:
    return {"explanation": f"The joke is about {state['topic']}."}


def build_joke_graph(checkpointer=None):
    builder = StateGraph(JokeState)
    builder.add_node("joke", write_joke)
    builder.add_node("explain", explain)
    builder.add_edge(START, "joke")
    builder.add_edge("joke", "explain")
    builder.add_edge("explain", END)
    return builder.compile(checkpointer=checkpointer or InMemorySaver())


class ApprovalState(TypedDict):
    draft: str
    outcome: NotRequired[str]
    receipt: NotRequired[str]
    effect_count: NotRequired[int]


RECEIPTS: dict[str, str] = {}


def review(state: ApprovalState) -> dict:
    choice = interrupt({"question": "Approve this draft?", "draft": state["draft"]})
    if choice not in {"approve", "reject", "edit"}:
        raise ValueError("Unknown approval response")
    if isinstance(choice, dict):
        raise ValueError("Use a plain decision string in this lab")
    if choice == "edit":
        return {"outcome": "edited"}
    return {"outcome": "approved" if choice == "approve" else "rejected"}


def publish_mock(state: ApprovalState) -> dict:
    if state.get("outcome") != "approved":
        return {"receipt": "no-effect", "effect_count": 0}
    key = f"ticket:{state['draft']}"
    if key not in RECEIPTS:
        RECEIPTS[key] = f"receipt:{key}"
    return {"receipt": RECEIPTS[key], "effect_count": 1}


def after_review(state: ApprovalState):
    return "publish" if state.get("outcome") == "approved" else END


def build_approval_graph(checkpointer=None):
    builder = StateGraph(ApprovalState)
    builder.add_node("review", review)
    builder.add_node("publish", publish_mock)
    builder.add_edge(START, "review")
    builder.add_conditional_edges("review", after_review, {"publish": "publish", END: END})
    builder.add_edge("publish", END)
    return builder.compile(checkpointer=checkpointer or InMemorySaver())


class RetryState(TypedDict):
    step: NotRequired[str]
    receipt: NotRequired[str]


ATTEMPTS = {"n": 0}


def prepare(state: RetryState) -> dict:  # noqa: ARG001
    return {"step": "prepared"}


def flaky_call(state: RetryState) -> dict:  # noqa: ARG001
    ATTEMPTS["n"] += 1
    if ATTEMPTS["n"] == 1:
        raise ConnectionError("simulated transient failure")
    key = "job:demo"
    RECEIPTS.setdefault(key, "receipt:job:demo")
    return {"step": "called", "receipt": RECEIPTS[key]}


def build_retry_graph(checkpointer=None):
    builder = StateGraph(RetryState)
    builder.add_node("prepare", prepare)
    builder.add_node(
        "call",
        flaky_call,
        retry_policy=RetryPolicy(max_attempts=2, initial_interval=0.01, jitter=False),
    )
    builder.add_edge(START, "prepare")
    builder.add_edge("prepare", "call")
    builder.add_edge("call", END)
    return builder.compile(checkpointer=checkpointer)


def authorize_thread(user_id: str, thread_id: str, registry: dict[str, set[str]]) -> None:
    if thread_id not in registry.get(user_id, set()):
        raise PermissionError("thread is not owned by this user")


# Re-export message reducer name used in the lessons.
MESSAGE_REDUCER = Annotated[list, add_messages]
