"""Chapter 43 backend. The compiled graph is the authority; the UI is a view."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from course.chat_app import ask, load_history, memory_backend

APP = memory_backend()


def reply(thread_id: str, text: str) -> str:
    result = ask(APP, thread_id, text)
    return result["messages"][-1].content


def history(thread_id: str) -> list[dict]:
    return load_history(APP, thread_id)
