from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from course.memory import (
    PreferenceStore,
    delete_ids,
    remember_name,
    sqlite_restart,
    summarize_and_drop,
    trim_for_prompt,
)


def test_stateless_model_needs_history() -> None:
    assert remember_name([], "What is my name?") == "I do not know."
    assert remember_name(["My name is Asha"], "What is my name?") == "Asha"


def test_trim_does_not_require_mutating_source() -> None:
    messages = [
        SystemMessage(content="Stay within the handbook.", id="s1"),
        HumanMessage(content="one", id="h1"),
        AIMessage(content="two", id="a1"),
        HumanMessage(content="three", id="h2"),
        AIMessage(content="four", id="a2"),
    ]
    trimmed = trim_for_prompt(messages)
    assert messages[1].id == "h1"
    assert trimmed[0].id == "s1"
    assert trimmed[-1].id == "a2"


def test_delete_and_summary() -> None:
    messages = [
        HumanMessage(content="old", id="h1"),
        AIMessage(content="older", id="a1"),
        HumanMessage(content="new", id="h2"),
        AIMessage(content="newer", id="a2"),
    ]
    kept = delete_ids(messages, ["h1", "a1"])
    assert [message.id for message in kept] == ["h2", "a2"]
    summary = summarize_and_drop(messages, keep_last=2)
    assert summary["removed"] == ["h1", "a1"]
    assert "old" in summary["summary"]
    with pytest.raises(KeyError):
        delete_ids(messages, ["missing"])


def test_store_isolation_dedup_and_delete() -> None:
    store = PreferenceStore()
    store.put("user-1", "Tone", "plain", consent=True)
    store.put("user-1", "tone", "plain", consent=True)
    assert store.get("user-1", "tone").value["fact"] == "plain"
    assert store.get("user-2", "tone") is None
    with pytest.raises(PermissionError):
        store.put("user-1", "tone", "brief", consent=False)
    with pytest.raises(ValueError):
        store.put("user-1", "secret", "password=abc", consent=True)
    store.delete("user-1", "tone")
    assert store.get("user-1", "tone") is None
    store.put("user-1", "tone", "prefers a plain tone", consent=True)
    store.put("user-1", "topic", "asked about leave policy", consent=True)
    hits = store.search("user-1", "plain tone")
    assert hits[0].key == "tone"
    assert store.search("user-2", "plain tone") == []


def test_sqlite_restart(tmp_path: Path) -> None:
    assert sqlite_restart(tmp_path / "memory.sqlite") == "echo:remember me"
