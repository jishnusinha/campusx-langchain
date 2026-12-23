"""Chapter 73: bounded multi-tool chatbot with safe status events."""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from typing_extensions import NotRequired

ALLOWED_OPS = {"add", "subtract", "multiply", "divide"}
QUOTES = {"ACME": {"symbol": "ACME", "note": "synthetic classroom quote", "value": 10}}
SEARCH = {"leave policy": "hr-26: India employees receive 20 annual leave days in 2026."}


@tool
def calculator(operation: str, a: float, b: float) -> float:
    """Read-only arithmetic. Rejects unknown operations and division by zero."""
    if operation not in ALLOWED_OPS:
        raise ValueError("unsupported operation")
    if operation == "divide" and b == 0:
        raise ValueError("division by zero")
    if operation == "add":
        return a + b
    if operation == "subtract":
        return a - b
    if operation == "multiply":
        return a * b
    return a / b


@tool
def mock_search(query: str) -> str:
    """Return a synthetic search snippet. No network call."""
    return SEARCH.get(query.lower(), "NO_EVIDENCE")


@tool
def mock_quote(symbol: str) -> str:
    """Return a synthetic quote. Not investment guidance."""
    item = QUOTES.get(symbol.upper())
    if item is None:
        return "NO_QUOTE"
    return f"{item['symbol']} synthetic value {item['value']}"


TOOLS = [calculator, mock_search, mock_quote]
TOOL_MAP = {item.name: item for item in TOOLS}


class ChatState(MessagesState):
    tool_calls_used: NotRequired[int]
    status: NotRequired[list[str]]


def scripted_model(state: ChatState) -> dict:
    last = state["messages"][-1]
    if isinstance(last, ToolMessage):
        return {
            "messages": [AIMessage(content=f"Result: {last.content}")],
            "status": state.get("status", []) + ["answer"],
        }
    text = str(last.content)
    if text.startswith("calc:"):
        _, operation, left, right = text.split(":")
        call = {
            "name": "calculator",
            "args": {"operation": operation, "a": float(left), "b": float(right)},
            "id": "call-calc",
            "type": "tool_call",
        }
        return {"messages": [AIMessage(content="", tool_calls=[call])]}
    if text.startswith("search:"):
        call = {
            "name": "mock_search",
            "args": {"query": text.split(":", 1)[1]},
            "id": "call-search",
            "type": "tool_call",
        }
        return {"messages": [AIMessage(content="", tool_calls=[call])]}
    return {"messages": [AIMessage(content="No tool needed.")]}


def framework_tool_route(state: ChatState) -> str:
    """Show the maintained helper. The lab router below also enforces a call budget."""
    return tools_condition(state)


def route(state: ChatState) -> Literal["tools", "budget", "end"]:
    used = state.get("tool_calls_used", 0)
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        if used >= 2:
            return "budget"
        return "tools"
    return "end"


def count_tools(state: ChatState) -> dict:
    last = state["messages"][-1]
    added = len(last.tool_calls) if isinstance(last, AIMessage) else 0
    names = [call["name"] for call in last.tool_calls] if isinstance(last, AIMessage) else []
    return {
        "tool_calls_used": state.get("tool_calls_used", 0) + added,
        "status": state.get("status", []) + [f"tool:{name}" for name in names],
    }


def budget_stop(state: ChatState) -> dict:
    return {
        "messages": [AIMessage(content="Tool budget exhausted.")],
        "status": state.get("status", []) + ["budget"],
    }


def build_tool_graph():
    graph = StateGraph(ChatState)
    graph.add_node("model", scripted_model)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_node("count", count_tools)
    graph.add_node("budget", budget_stop)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", route, {"tools": "count", "budget": "budget", "end": END})
    graph.add_edge("count", "tools")
    graph.add_edge("tools", "model")
    graph.add_edge("budget", END)
    return graph.compile()


def run_tool_chat(text: str) -> dict:
    app = build_tool_graph()
    result = app.invoke({"messages": [HumanMessage(content=text)], "tool_calls_used": 0, "status": []})
    visible = []
    for message in result["messages"]:
        if isinstance(message, AIMessage) and message.content and not message.tool_calls:
            visible.append(message.content)
    return {
        "answer": visible[-1] if visible else "",
        "status": result.get("status", []),
        "tool_calls_used": result.get("tool_calls_used", 0),
    }


def safe_status(events: list[str]) -> list[str]:
    allowed_prefixes = ("tool:", "answer", "budget", "error")
    return [event for event in events if event.startswith(allowed_prefixes)]
