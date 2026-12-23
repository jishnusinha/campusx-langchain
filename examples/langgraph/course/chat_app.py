"""Chapters 43-46: chat backend, streaming filter, registry, SQLite restart."""

from __future__ import annotations

import sqlite3
import uuid
from pathlib import Path

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from course.graphs_persistence import build_chat_graph


class ThreadRegistry:
    """Owner-keyed registry. Listing every checkpoint thread is not authorization."""

    def __init__(self):
        self._owners: dict[str, set[str]] = {}
        self._titles: dict[str, str] = {}

    def new_thread(self, user_id: str, title: str = "New chat") -> str:
        thread_id = str(uuid.uuid4())
        self._owners.setdefault(user_id, set()).add(thread_id)
        self._titles[thread_id] = title
        return thread_id

    def list_threads(self, user_id: str) -> list[tuple[str, str]]:
        return [(thread_id, self._titles[thread_id]) for thread_id in sorted(self._owners.get(user_id, set()))]

    def require_owner(self, user_id: str, thread_id: str) -> None:
        if thread_id not in self._owners.get(user_id, set()):
            raise PermissionError("conversation is not owned by this user")

    def rename(self, user_id: str, thread_id: str, title: str) -> None:
        self.require_owner(user_id, thread_id)
        self._titles[thread_id] = title


def display_messages(messages: list[BaseMessage]) -> list[dict]:
    visible = []
    for message in messages:
        if isinstance(message, HumanMessage):
            visible.append({"role": "user", "content": message.content})
        elif isinstance(message, AIMessage):
            visible.append({"role": "assistant", "content": message.content})
    return visible


def safe_stream_updates(app, payload: dict, config: dict) -> list[str]:
    """Keep only assistant-visible text from the echo node."""
    chunks = []
    for event in app.stream(payload, config=config, stream_mode="updates"):
        update = event.get("echo", {})
        for message in update.get("messages", []):
            if isinstance(message, AIMessage):
                chunks.append(message.content)
    return chunks


def memory_backend():
    return build_chat_graph(InMemorySaver())


def open_sqlite_saver(path: Path) -> tuple[sqlite3.Connection, SqliteSaver]:
    conn = sqlite3.connect(path, check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return conn, saver


def ask(app, thread_id: str, text: str) -> dict:
    return app.invoke(
        {"messages": [HumanMessage(content=text)]},
        config={"configurable": {"thread_id": thread_id}},
    )


def load_history(app, thread_id: str) -> list[dict]:
    snapshot = app.get_state({"configurable": {"thread_id": thread_id}})
    messages = [] if not snapshot.values else snapshot.values.get("messages", [])
    return display_messages(messages)


def missing_thread_error(app) -> str:
    try:
        app.invoke({"messages": [HumanMessage(content="hi")]})
    except ValueError as exc:
        return str(exc)
    return "no-error"
