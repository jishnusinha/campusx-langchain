"""Tracing and provider guards for the offline course.

Default tests force tracing off. A remote upload requires both
LANGSMITH_DEMO_UPLOAD=1 and an API key. Provider calls require
LANGSMITH_DEMO_PROVIDER=1. Neither switch is enabled by the test suite.
"""

from __future__ import annotations

import os
from contextlib import contextmanager

import langsmith as ls
from langsmith.utils import tracing_is_enabled


SENSITIVE_KEYS = {"api_key", "password", "token", "authorization", "email"}


def force_offline() -> None:
    """Disable remote tracing for the current process."""
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ.pop("LANGCHAIN_TRACING_V2", None)


def upload_requested() -> bool:
    return os.getenv("LANGSMITH_DEMO_UPLOAD") == "1"


def provider_requested() -> bool:
    return os.getenv("LANGSMITH_DEMO_PROVIDER") == "1"


def require_upload_ready() -> None:
    if not upload_requested():
        raise RuntimeError("Remote tracing is opt-in. Set LANGSMITH_DEMO_UPLOAD=1.")
    if not os.getenv("LANGSMITH_API_KEY"):
        raise RuntimeError("Configure an authorized demo API key first.")


@contextmanager
def offline_trace():
    """Keep decorated functions local even if the machine enabled tracing."""
    with ls.tracing_context(enabled=False):
        yield


def tracing_enabled_now() -> bool | str:
    return tracing_is_enabled()


def redact(payload: dict) -> dict:
    cleaned = {}
    for key, value in payload.items():
        if key.lower() in SENSITIVE_KEYS or "secret" in key.lower():
            cleaned[key] = "[redacted]"
        elif isinstance(value, dict):
            cleaned[key] = redact(value)
        else:
            cleaned[key] = value
    return cleaned


def turn_config(owned_thread_id: str, app_version: str) -> dict:
    """Build graph and trace metadata after the caller has authorized the thread."""
    if not owned_thread_id or "@" in owned_thread_id:
        raise ValueError("thread id must be an opaque application id")
    return {
        "configurable": {"thread_id": owned_thread_id},
        "metadata": {
            "thread_id": owned_thread_id,
            "app_version": app_version,
        },
        "run_name": "chat_turn",
        "tags": ["synthetic-demo", "chat"],
    }
