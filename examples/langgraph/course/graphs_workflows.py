"""Chapters 33-37: sequential, parallel, conditional, cyclic, Send and Command."""

from __future__ import annotations

import operator
from typing import Annotated, Literal

from pydantic import BaseModel, Field
from typing_extensions import NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send


class ChainState(TypedDict):
    topic: str
    outline: NotRequired[str]
    draft: NotRequired[str]
    review: NotRequired[str]


def make_outline(state: ChainState) -> dict:
    return {"outline": f"1. What is {state['topic']}? 2. Why it matters."}


def make_draft(state: ChainState) -> dict:
    return {"draft": f"Draft about {state['topic']}: {state['outline']}"}


def review_draft(state: ChainState) -> dict:
    ok = len(state["draft"]) >= 20
    return {"review": "accepted" if ok else "too-short"}


def build_chain_graph():
    builder = StateGraph(ChainState)
    builder.add_node("outline", make_outline)
    builder.add_node("draft", make_draft)
    builder.add_node("review", review_draft)
    builder.add_edge(START, "outline")
    builder.add_edge("outline", "draft")
    builder.add_edge("draft", "review")
    builder.add_edge("review", END)
    return builder.compile()


class CricketState(TypedDict):
    runs: int
    balls: int
    boundaries: int
    strike_rate: NotRequired[float]
    balls_per_boundary: NotRequired[float]
    boundary_run_pct: NotRequired[float]
    summary: NotRequired[str]


def strike_rate(state: CricketState) -> dict:
    balls = state["balls"]
    value = 0.0 if balls == 0 else round(100 * state["runs"] / balls, 2)
    return {"strike_rate": value}


def balls_per_boundary(state: CricketState) -> dict:
    boundaries = state["boundaries"]
    value = 0.0 if boundaries == 0 else round(state["balls"] / boundaries, 2)
    return {"balls_per_boundary": value}


def boundary_pct(state: CricketState) -> dict:
    runs = state["runs"]
    value = 0.0 if runs == 0 else round(100 * (state["boundaries"] * 4) / runs, 2)
    return {"boundary_run_pct": value}


def cricket_summary(state: CricketState) -> dict:
    return {
        "summary": (
            f"SR {state['strike_rate']}; BPB {state['balls_per_boundary']}; "
            f"boundary% {state['boundary_run_pct']}"
        )
    }


def build_cricket_graph():
    builder = StateGraph(CricketState)
    builder.add_node("strike_rate", strike_rate)
    builder.add_node("balls_per_boundary", balls_per_boundary)
    builder.add_node("boundary_pct", boundary_pct)
    builder.add_node("summary", cricket_summary)
    builder.add_edge(START, "strike_rate")
    builder.add_edge(START, "balls_per_boundary")
    builder.add_edge(START, "boundary_pct")
    builder.add_edge(["strike_rate", "balls_per_boundary", "boundary_pct"], "summary")
    builder.add_edge("summary", END)
    return builder.compile()


class RubricScore(BaseModel):
    name: str
    score: int = Field(ge=0, le=10)


class EssayState(TypedDict):
    essay: str
    observations: Annotated[list[tuple[str, int]], operator.add]
    average: NotRequired[float]


def score_language(state: EssayState) -> dict:
    score = RubricScore(name="language", score=min(10, len(state["essay"].split()) // 2))
    return {"observations": [(score.name, score.score)]}


def score_clarity(state: EssayState) -> dict:
    score = RubricScore(name="clarity", score=8 if "." in state["essay"] else 4)
    return {"observations": [(score.name, score.score)]}


def score_analysis(state: EssayState) -> dict:
    score = RubricScore(name="analysis", score=7 if "because" in state["essay"].lower() else 3)
    return {"observations": [(score.name, score.score)]}


def average_scores(state: EssayState) -> dict:
    values = [score for _, score in state["observations"]]
    average = 0.0 if not values else round(sum(values) / len(values), 2)
    return {"average": average}


def build_essay_graph():
    builder = StateGraph(EssayState)
    builder.add_node("language", score_language)
    builder.add_node("clarity", score_clarity)
    builder.add_node("analysis", score_analysis)
    builder.add_node("aggregate", average_scores)
    builder.add_edge(START, "language")
    builder.add_edge(START, "clarity")
    builder.add_edge(START, "analysis")
    builder.add_edge(["language", "clarity", "analysis"], "aggregate")
    builder.add_edge("aggregate", END)
    return builder.compile()


class QuadState(TypedDict):
    a: int
    b: int
    c: int
    discriminant: NotRequired[int]
    route: NotRequired[str]
    roots: NotRequired[str]


def discriminant(state: QuadState) -> dict:
    if state["a"] == 0:
        return {"discriminant": 0, "route": "not_quadratic"}
    value = state["b"] ** 2 - 4 * state["a"] * state["c"]
    if value > 0:
        route = "two_real"
    elif value == 0:
        route = "one_real"
    else:
        route = "no_real"
    return {"discriminant": value, "route": route}


def choose_roots(state: QuadState) -> Literal["two_real", "one_real", "no_real", "not_quadratic"]:
    return state["route"]  # type: ignore[return-value]


def two_real(state: QuadState) -> dict:
    return {"roots": f"two real roots; D={state['discriminant']}"}


def one_real(state: QuadState) -> dict:
    return {"roots": "one repeated real root"}


def no_real(state: QuadState) -> dict:
    return {"roots": "no real roots; complex roots exist"}


def not_quadratic(state: QuadState) -> dict:  # noqa: ARG001
    return {"roots": "a=0 is not a quadratic equation"}


def build_quadratic_graph():
    builder = StateGraph(QuadState)
    builder.add_node("discriminant", discriminant)
    builder.add_node("two_real", two_real)
    builder.add_node("one_real", one_real)
    builder.add_node("no_real", no_real)
    builder.add_node("not_quadratic", not_quadratic)
    builder.add_edge(START, "discriminant")
    builder.add_conditional_edges(
        "discriminant",
        choose_roots,
        {
            "two_real": "two_real",
            "one_real": "one_real",
            "no_real": "no_real",
            "not_quadratic": "not_quadratic",
        },
    )
    for name in ("two_real", "one_real", "no_real", "not_quadratic"):
        builder.add_edge(name, END)
    return builder.compile()


class SupportState(TypedDict):
    review: str
    sentiment: NotRequired[str]
    reply: NotRequired[str]


def classify(state: SupportState) -> dict:
    text = state["review"].lower()
    if "love" in text or "great" in text:
        sentiment = "positive"
    elif "bad" in text or "broken" in text:
        sentiment = "negative"
    elif "ok" in text:
        sentiment = "neutral"
    else:
        sentiment = "uncertain"
    return {"sentiment": sentiment}


def route_support(state: SupportState) -> Literal["positive", "negative", "neutral", "uncertain"]:
    return state["sentiment"]  # type: ignore[return-value]


def positive_reply(state: SupportState) -> dict:  # noqa: ARG001
    return {"reply": "Thank the customer. No ticket."}


def negative_reply(state: SupportState) -> dict:  # noqa: ARG001
    return {"reply": "Diagnose the complaint. Draft a simulated follow-up only."}


def neutral_reply(state: SupportState) -> dict:  # noqa: ARG001
    return {"reply": "Ask one clarifying question."}


def uncertain_reply(state: SupportState) -> dict:  # noqa: ARG001
    return {"reply": "Fallback: route to a human. Do not guess."}


def build_support_graph():
    builder = StateGraph(SupportState)
    builder.add_node("classify", classify)
    builder.add_node("positive", positive_reply)
    builder.add_node("negative", negative_reply)
    builder.add_node("neutral", neutral_reply)
    builder.add_node("uncertain", uncertain_reply)
    builder.add_edge(START, "classify")
    builder.add_conditional_edges(
        "classify",
        route_support,
        {
            "positive": "positive",
            "negative": "negative",
            "neutral": "neutral",
            "uncertain": "uncertain",
        },
    )
    for name in ("positive", "negative", "neutral", "uncertain"):
        builder.add_edge(name, END)
    return builder.compile()


class LoopState(TypedDict):
    draft: str
    attempts: int
    max_attempts: int
    outcome: NotRequired[str]
    history: Annotated[list[str], operator.add]


def generate(state: LoopState) -> dict:
    draft = state["draft"] or "short"
    return {"draft": draft, "history": [f"draft:{draft}"], "attempts": state["attempts"] + 1}


def evaluate(state: LoopState) -> dict:
    # Deterministic rule: accept only when the draft contains the word final.
    if "final" in state["draft"]:
        return {"outcome": "accepted", "history": ["eval:accepted"]}
    if state["attempts"] >= state["max_attempts"]:
        return {"outcome": "budget_exhausted", "history": ["eval:budget_exhausted"]}
    return {"outcome": "needs_improvement", "history": ["eval:needs_improvement"]}


def revise(state: LoopState) -> dict:
    return {"draft": state["draft"] + " final", "history": ["revise"]}


def after_eval(state: LoopState) -> Literal["revise", "done"]:
    return "done" if state["outcome"] in {"accepted", "budget_exhausted"} else "revise"


def build_loop_graph():
    builder = StateGraph(LoopState)
    builder.add_node("generate", generate)
    builder.add_node("evaluate", evaluate)
    builder.add_node("revise", revise)
    builder.add_edge(START, "generate")
    builder.add_edge("generate", "evaluate")
    builder.add_conditional_edges("evaluate", after_eval, {"revise": "revise", "done": END})
    builder.add_edge("revise", "evaluate")
    return builder.compile()


class WorkerState(TypedDict):
    tasks: list[str]
    results: Annotated[list[str], operator.add]
    report: NotRequired[str]


def plan(state: WorkerState) -> dict:
    capped = state["tasks"][:3]
    return {"tasks": capped}


def fan_out(state: WorkerState):
    if not state["tasks"]:
        return "synthesize"
    return [Send("worker", {"task": task}) for task in state["tasks"]]


def worker(state: dict) -> dict:
    return {"results": [f"done:{state['task']}"]}


def synthesize(state: WorkerState) -> dict:
    ordered = sorted(state.get("results", []))
    return {"report": " | ".join(ordered) if ordered else "empty-plan"}


def build_send_graph():
    builder = StateGraph(WorkerState)
    builder.add_node("plan", plan)
    builder.add_node("worker", worker)
    builder.add_node("synthesize", synthesize)
    builder.add_edge(START, "plan")
    builder.add_conditional_edges("plan", fan_out, ["worker", "synthesize"])
    builder.add_edge("worker", "synthesize")
    builder.add_edge("synthesize", END)
    return builder.compile()


class CommandState(TypedDict):
    value: int
    label: NotRequired[str]


def route_with_command(state: CommandState) -> Command:
    if state["value"] >= 0:
        return Command(update={"label": "non-negative"}, goto="finish")
    return Command(update={"label": "negative"}, goto="finish")


def finish(state: CommandState) -> dict:
    return {"label": f"{state['label']}:{state['value']}"}


def build_command_graph():
    builder = StateGraph(CommandState)
    builder.add_node("route", route_with_command)
    builder.add_node("finish", finish)
    builder.add_edge(START, "route")
    builder.add_edge("finish", END)
    # No static edge from route to finish: Command.goto is the only route.
    return builder.compile()
