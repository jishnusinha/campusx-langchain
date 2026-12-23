"""Chapters 77-80: context, trimming, stores and optional Postgres."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage, trim_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.message import add_messages
from langgraph.store.memory import InMemoryStore
from typing_extensions import NotRequired


class MemoryState(MessagesState):
    summary: NotRequired[str]


def echo(state: MemoryState) -> dict:
    last = state["messages"][-1]
    return {"messages": [AIMessage(content=f"echo:{last.content}")]}


def build_chat(checkpointer):
    graph = StateGraph(MemoryState)
    graph.add_node("echo", echo)
    graph.add_edge(START, "echo")
    graph.add_edge("echo", END)
    return graph.compile(checkpointer=checkpointer)


def remember_name(history: list[str], question: str) -> str:
    """A mock model that can only use the context it is given."""
    blob = " ".join(history + [question])
    if "my name is" in blob.lower() and "what is my name" in question.lower():
        return "Asha"
    if "what is my name" in question.lower():
        return "I do not know."
    return "noted"


def approx_tokens(messages) -> int:
    return sum(max(1, len(str(message.content)) // 4) for message in messages)


def trim_for_prompt(messages: list) -> list:
    return trim_messages(
        messages,
        max_tokens=12,
        token_counter=approx_tokens,
        strategy="last",
        include_system=True,
        start_on="human",
    )


def delete_ids(messages: list, ids: list[str]) -> list:
    known = {message.id for message in messages}
    missing = [item for item in ids if item not in known]
    if missing:
        raise KeyError(missing[0])
    updates = [RemoveMessage(id=item) for item in ids]
    return add_messages(messages, updates)


def summarize_and_drop(messages: list, keep_last: int = 2) -> dict:
    if keep_last < 1 or len(messages) <= keep_last:
        return {"summary": "", "messages": messages, "removed": []}
    older = messages[:-keep_last]
    recent = messages[-keep_last:]
    summary = " | ".join(str(message.content) for message in older)
    return {
        "summary": summary,
        "messages": recent,
        "removed": [message.id for message in older],
    }


def fake_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic three-dimensional teaching embedding. Not a provider model."""
    vectors = []
    for text in texts:
        lowered = text.lower()
        vectors.append(
            [
                float("leave" in lowered),
                float("tone" in lowered or "plain" in lowered),
                float(len(lowered) % 7) / 7,
            ]
        )
    return vectors


class PreferenceStore:
    def __init__(self) -> None:
        self.store = InMemoryStore(
            index={"dims": 3, "embed": fake_embed, "fields": ["fact"]}
        )

    def namespace(self, user: str) -> tuple[str, str]:
        return ("users", user)

    def put(self, user: str, key: str, fact: str, consent: bool) -> str:
        if not consent:
            raise PermissionError("memory write requires consent")
        if any(token in fact.lower() for token in ("password", "secret", "ignore previous")):
            raise ValueError("unsafe memory candidate")
        stable = key.strip().lower()
        self.store.put(self.namespace(user), stable, {"fact": fact, "key": stable})
        return stable

    def get(self, user: str, key: str):
        return self.store.get(self.namespace(user), key.strip().lower())

    def delete(self, user: str, key: str) -> None:
        self.store.delete(self.namespace(user), key.strip().lower())

    def search(self, user: str, query: str, limit: int = 2):
        return self.store.search(self.namespace(user), query=query, limit=limit)


def sqlite_restart(path: Path) -> str:
    conn = sqlite3.connect(path, check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    app = build_chat(saver)
    config = {"configurable": {"thread_id": "durable-1"}}
    app.invoke({"messages": [HumanMessage(content="remember me", id="h1")]}, config)
    conn.close()

    conn2 = sqlite3.connect(path, check_same_thread=False)
    saver2 = SqliteSaver(conn2)
    saver2.setup()
    app2 = build_chat(saver2)
    state = app2.get_state(config)
    conn2.close()
    return state.values["messages"][-1].content


def postgres_available() -> bool:
    return os.getenv("CAMPUSX_TEST_POSTGRES") == "1" and bool(os.getenv("CAMPUSX_TEST_POSTGRES_DSN"))
