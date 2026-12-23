"""Chapter 76: wrapped isolated translation subgraph and shared-state subgraph."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

TABLE = {"hello": "namaste", "handbook": "niyamavali"}


class ChildState(TypedDict):
    input_text: str
    translated_text: str


class ParentState(TypedDict):
    answer_eng: str
    answer_hin: str


def translate(state: ChildState) -> dict:
    word = state["input_text"].strip().lower()
    return {"translated_text": TABLE.get(word, "anuvad-upalabdh-nahi")}


def build_child():
    child = StateGraph(ChildState)
    child.add_node("translate", translate)
    child.add_edge(START, "translate")
    child.add_edge("translate", END)
    return child.compile()


def wrapped_parent():
    child = build_child()

    def call_child(state: ParentState) -> dict:
        result = child.invoke({"input_text": state["answer_eng"], "translated_text": ""})
        return {"answer_hin": result["translated_text"]}

    parent = StateGraph(ParentState)
    parent.add_node("translate_wrap", call_child)
    parent.add_edge(START, "translate_wrap")
    parent.add_edge("translate_wrap", END)
    return parent.compile()


class SharedState(TypedDict):
    input_text: str
    translated_text: str


def shared_parent():
    parent = StateGraph(SharedState)
    parent.add_node("translate_shared", build_child())
    parent.add_edge(START, "translate_shared")
    parent.add_edge("translate_shared", END)
    return parent.compile()


def run_both(text: str) -> dict:
    wrapped = wrapped_parent().invoke({"answer_eng": text, "answer_hin": ""})
    shared = shared_parent().invoke({"input_text": text, "translated_text": ""})
    return {"wrapped": wrapped["answer_hin"], "shared": shared["translated_text"]}
