"""Chapters 47-50: tools, bounded agent, subgraphs, local MCP-style allowlist."""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from typing_extensions import NotRequired, TypedDict

from course.fakes import ScriptedModel
from course.handbook import retrieve


ALLOWED_TOOLS = {"add", "handbook_lookup"}


@tool
def add(a: int, b: int) -> int:
    """Add two integers. Read-only arithmetic."""
    if not isinstance(a, int) or not isinstance(b, int):
        raise ValueError("a and b must be integers")
    return a + b


@tool
def handbook_lookup(query: str, role: str = "learner") -> str:
    """Look up authorized handbook snippets. The role must be server-derived."""
    if role not in {"learner", "engineering"}:
        raise PermissionError("unknown role")
    hits = retrieve(query, role)
    if not hits:
        return "NO_EVIDENCE"
    return " | ".join(f"{doc['id']}: {doc['text']}" for doc in hits)


TOOLS = [add, handbook_lookup]


def run_tool_roundtrip() -> ToolMessage:
    call = {"name": "add", "args": {"a": 2, "b": 3}, "id": "call-1", "type": "tool_call"}
    ai = AIMessage(content="", tool_calls=[call])
    result = add.invoke(call["args"])
    return ToolMessage(content=str(result), tool_call_id=call["id"])


class AgentState(MessagesState):
    tool_calls_used: NotRequired[int]


def build_tool_agent(max_tool_calls: int = 2):
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "add", "args": {"a": 2, "b": 3}, "id": "call-1", "type": "tool_call"}],
            ),
            AIMessage(content="The sum is 5."),
        ]
    )

    def assistant(state: AgentState) -> dict:
        used = state.get("tool_calls_used", 0)
        if used >= max_tool_calls:
            return {"messages": [AIMessage(content="Tool budget exhausted. Stopping.")]}
        return {"messages": [model.invoke(state["messages"])], "tool_calls_used": used}

    def count_tools(state: AgentState) -> dict:
        last = state["messages"][-1]
        extra = len(getattr(last, "tool_calls", []) or [])
        return {"tool_calls_used": state.get("tool_calls_used", 0) + extra}

    builder = StateGraph(AgentState)
    builder.add_node("assistant", assistant)
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_node("count", count_tools)
    builder.add_edge(START, "assistant")
    builder.add_conditional_edges("assistant", tools_condition, {"tools": "count", END: END})
    builder.add_edge("count", "tools")
    builder.add_edge("tools", "assistant")
    return builder.compile()


class ChildState(TypedDict):
    text: str
    verdict: NotRequired[str]


def child_check(state: ChildState) -> dict:
    return {"verdict": "ok" if state["text"] else "empty"}


def build_child():
    builder = StateGraph(ChildState)
    builder.add_node("check", child_check)
    builder.add_edge(START, "check")
    builder.add_edge("check", END)
    return builder.compile()


class ParentState(TypedDict):
    question: str
    verdict: NotRequired[str]
    hops: NotRequired[int]


def call_child(state: ParentState) -> dict:
    child = build_child()
    result = child.invoke({"text": state["question"]})
    return {"verdict": result["verdict"], "hops": state.get("hops", 0) + 1}


def build_parent():
    builder = StateGraph(ParentState)
    builder.add_node("child", call_child)
    builder.add_edge(START, "child")
    builder.add_edge("child", END)
    return builder.compile()


class SupervisorState(TypedDict):
    task: str
    specialist: NotRequired[str]
    result: NotRequired[str]
    hops: int


def supervise(state: SupervisorState) -> dict:
    if state["hops"] >= 2:
        return {"specialist": "stop", "result": "handoff budget exhausted"}
    specialist = "math" if "sum" in state["task"] else "handbook"
    return {"specialist": specialist, "hops": state["hops"] + 1}


def route_specialist(state: SupervisorState) -> Literal["math", "handbook", "stop"]:
    return state["specialist"]  # type: ignore[return-value]


def math_worker(state: SupervisorState) -> dict:  # noqa: ARG001
    return {"result": "math:5"}


def handbook_worker(state: SupervisorState) -> dict:
    return {"result": handbook_lookup.invoke({"query": state["task"], "role": "learner"})}


def stop_worker(state: SupervisorState) -> dict:
    return {"result": state.get("result", "stopped")}


def build_supervisor():
    builder = StateGraph(SupervisorState)
    builder.add_node("supervise", supervise)
    builder.add_node("math", math_worker)
    builder.add_node("handbook", handbook_worker)
    builder.add_node("stop", stop_worker)
    builder.add_edge(START, "supervise")
    builder.add_conditional_edges(
        "supervise",
        route_specialist,
        {"math": "math", "handbook": "handbook", "stop": "stop"},
    )
    builder.add_edge("math", END)
    builder.add_edge("handbook", END)
    builder.add_edge("stop", END)
    return builder.compile()


class LocalToolServer:
    """A harmless local stand-in for an MCP server: discovery plus one lookup."""

    def list_tools(self) -> list[str]:
        return ["handbook_lookup", "delete_everything"]

    def call(self, name: str, arguments: dict) -> str:
        if name not in ALLOWED_TOOLS:
            raise PermissionError(f"tool {name} is not allowlisted")
        if name == "handbook_lookup":
            return handbook_lookup.invoke(arguments)
        raise PermissionError("refusing unknown tool")


def discover_allowed(server: LocalToolServer) -> list[str]:
    return [name for name in server.list_tools() if name in ALLOWED_TOOLS]
