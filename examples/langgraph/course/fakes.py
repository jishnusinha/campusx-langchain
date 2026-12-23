"""Deterministic stand-ins. These never call a paid API."""

from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage


class EchoModel:
    """A tiny chat-model substitute used by offline conversation labs."""

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        last = messages[-1]
        text = last.content if isinstance(last.content, str) else str(last.content)
        return AIMessage(content=f"echo:{text}", id=f"ai-{len(messages)}")


class ScriptedModel:
    """Returns a fixed list of AIMessage objects, one per invoke."""

    def __init__(self, replies: list[AIMessage]):
        self._replies = list(replies)
        self.calls = 0

    def bind_tools(self, tools):  # noqa: ARG002 - teaching double
        return self

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:  # noqa: ARG002
        if self.calls >= len(self._replies):
            return AIMessage(content="I have no further scripted reply.", id=f"ai-end-{self.calls}")
        reply = self._replies[self.calls]
        self.calls += 1
        return reply


def last_text(messages: list[BaseMessage]) -> str:
    content = messages[-1].content
    return content if isinstance(content, str) else str(content)
