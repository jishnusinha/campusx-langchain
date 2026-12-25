#!/usr/bin/env python3
"""Generate the Syntax Guide catalog with verified offline snippets."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs-site" / "src" / "syntax-guide" / "catalog.json"

CATEGORIES = [
    {"id": "python", "title": "Python for AI Engineers", "path": "/syntax-guide/python"},
    {"id": "numpy", "title": "NumPy and Mathematical Operations", "path": "/syntax-guide/numpy"},
    {"id": "models", "title": "LangChain Models and Prompts", "path": "/syntax-guide/models"},
    {"id": "lcel", "title": "LCEL and Runnables", "path": "/syntax-guide/lcel"},
    {"id": "loading", "title": "Document Loading and Chunking", "path": "/syntax-guide/loading"},
    {"id": "vectors", "title": "Embeddings and Vector Stores", "path": "/syntax-guide/vectors"},
    {"id": "retrieval", "title": "Retrieval Techniques", "path": "/syntax-guide/retrieval"},
    {"id": "rag", "title": "End-to-End RAG Templates", "path": "/syntax-guide/rag"},
    {"id": "langgraph", "title": "LangGraph Workflow Patterns", "path": "/syntax-guide/langgraph"},
    {"id": "agents", "title": "AI Agents and Tools", "path": "/syntax-guide/agents"},
    {"id": "memory", "title": "Memory, Persistence and Production", "path": "/syntax-guide/memory"},
    {"id": "langsmith", "title": "LangSmith and Observability", "path": "/syntax-guide/langsmith"},
    {"id": "evals", "title": "LLM Evaluation", "path": "/syntax-guide/evals"},
    {"id": "interview", "title": "Interview Coding Patterns and Mini Challenges", "path": "/syntax-guide/interview"},
]


def entry(**kwargs):
    kwargs.setdefault("classification", "Standalone — Offline")
    kwargs.setdefault("keywords", [])
    kwargs.setdefault("related", [])
    kwargs.setdefault("lesson", "/")
    kwargs.setdefault("language", "python")
    return kwargs


ENTRIES = [
    entry(
        id="python-collections",
        category="python",
        title="Lists, tuples, dictionaries and sets",
        when="Store retrieved IDs, metadata records, and unique document sets.",
        setup="Python 3.11+. No external packages.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

hits = ["hr-26", "hr-us", "hr-26"]
record = {"id": "hr-26", "year": 2026}
pair = ("question", "India leave 2026")
unique_ids = set(hits)
print(hits[0], record["year"], pair[1], sorted(unique_ids))
# Expected: hr-26 2026 India leave 2026 ['hr-26', 'hr-us']
''',
        expected="hr-26 2026 India leave 2026 ['hr-26', 'hr-us']",
        types="list[str], dict[str, object], tuple[str, str], set[str]",
        params="Indexing is zero-based. Sets drop duplicates and do not preserve order.",
        interview="Interviewers often ask why a set is wrong for ranked retrieval. Ranked hits stay in a list; a set is only for membership tests.",
        mistake="Using a set for top-k results silently destroys ranking.",
        keywords=["list", "tuple", "dict", "set", "retrieval ids"],
        lesson="/retrievers",
    ),
    entry(
        id="python-comprehensions",
        category="python",
        title="List and dictionary comprehensions",
        when="Project document IDs or build a lookup from retrieved records.",
        setup="Python 3.11+. No external packages.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

docs = [
    {"id": "hr-26", "text": "India employees receive 20 days."},
    {"id": "eng-e403", "text": "E403 means permission failure."},
]
ids = [doc["id"] for doc in docs]
by_id = {doc["id"]: doc["text"] for doc in docs}
print(ids)
print(by_id["eng-e403"])
# Expected:
# ['hr-26', 'eng-e403']
# E403 means permission failure.
''',
        expected="['hr-26', 'eng-e403'] then E403 means permission failure.",
        types="list[dict] -> list[str] and dict[str, str]",
        params="Keep comprehensions readable; extract a helper if the expression needs branching.",
        interview="A comprehension is a map/filter over retrieved documents. Say the input and output types out loud.",
        mistake="Mutating the source list while iterating a comprehension over it.",
        keywords=["comprehension", "list", "dict"],
        lesson="/document-loaders",
    ),
    entry(
        id="python-sort-lambda",
        category="python",
        title="Sorting with lambda",
        when="Rank scored candidates with a deterministic tie-break.",
        setup="Python 3.11+. No external packages.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

scored = [("hr-us", 0.81), ("hr-26", 0.81), ("eng-e403", 0.93)]
ranked = sorted(scored, key=lambda item: (-item[1], item[0]))
print([doc_id for doc_id, _ in ranked])
# Expected: ['eng-e403', 'hr-26', 'hr-us']
''',
        expected="['eng-e403', 'hr-26', 'hr-us']",
        types="list[tuple[str, float]] -> list[tuple[str, float]]",
        params="Use a tuple key: primary score descending, then ID ascending.",
        interview="Always state the tie-break. Equal scores without a tie-break make tests flake.",
        mistake="Sorting by score only and assuming insertion order is stable across runs of different inputs.",
        keywords=["sorted", "lambda", "top-k", "tie-break"],
        lesson="/advanced-rag/retrieval",
    ),
    entry(
        id="python-enumerate-zip",
        category="python",
        title="enumerate() and zip()",
        when="Attach ranks to retrieved IDs or pair queries with gold labels.",
        setup="Python 3.11+. No external packages.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

ranked = ["eng-e403", "eng-token", "hr-26"]
for rank, doc_id in enumerate(ranked, start=1):
    print(rank, doc_id)

queries = ["E403", "leave"]
golds = [{"eng-e403"}, {"hr-26"}]
print(list(zip(queries, golds)))
# Expected ranks 1..3, then [('E403', {'eng-e403'}), ('leave', {'hr-26'})]
''',
        expected="Ranks start at 1; zip pairs each query with its gold set.",
        types="enumerate -> iterator[tuple[int, T]]; zip -> iterator[tuple]",
        params="start=1 matches ranking metrics. zip stops at the shorter input.",
        interview="MRR uses enumerate(..., start=1). Off-by-one ranks are a common interview bug.",
        mistake="Using enumerate default start=0 for rank metrics.",
        keywords=["enumerate", "zip", "rank"],
        lesson="/llm-evals",
    ),
    entry(
        id="python-dict-get-setdefault",
        category="python",
        title="Dictionary get() and setdefault()",
        when="Read optional metadata and accumulate postings without KeyError.",
        setup="Python 3.11+. No external packages.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

meta = {"id": "hr-26", "year": 2026}
print(meta.get("access", "all"))
inverted = {}
for token, doc_id in [("leave", "hr-26"), ("leave", "hr-25")]:
    inverted.setdefault(token, []).append(doc_id)
print(inverted)
# Expected: all
# {'leave': ['hr-26', 'hr-25']}
''',
        expected="all then {'leave': ['hr-26', 'hr-25']}",
        types="dict.get(key, default); dict.setdefault(key, default)",
        params="get never inserts. setdefault inserts the default when the key is missing.",
        interview="Inverted indexes are the sparse-retrieval teaching structure behind BM25.",
        mistake="Using meta['access'] on optional metadata and crashing the retriever.",
        keywords=["get", "setdefault", "metadata", "inverted index"],
        lesson="/advanced-rag/indexing",
    ),
    entry(
        id="python-defaultdict-counter",
        category="python",
        title="defaultdict and Counter",
        when="Count tokens for BM25 or accumulate RRF scores.",
        setup="Python 3.11+. No external packages.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

from collections import Counter, defaultdict

tokens = ["e403", "permission", "e403"]
print(Counter(tokens)["e403"])
scores = defaultdict(float)
scores["hr-26"] += 1 / 61
print(round(scores["hr-26"], 4), scores["missing"])
# Expected: 2
# 0.0164 0.0
''',
        expected="2 then 0.0164 0.0",
        types="Counter[str] -> int; defaultdict(float) -> float",
        params="Counter is a dict subclass. defaultdict(float) starts missing keys at 0.0.",
        interview="RRF implementations almost always use defaultdict(float).",
        mistake="Using a normal dict and forgetting to initialize the first score.",
        keywords=["defaultdict", "Counter", "RRF", "BM25"],
        related=["rrf-from-scratch"],
        lesson="/advanced-rag/retrieval",
    ),
    entry(
        id="python-slicing",
        category="python",
        title="Slicing and negative indexing",
        when="Take top-k hits or inspect the last packed chunk.",
        setup="Python 3.11+. No external packages.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

ranked = ["a", "b", "c", "d", "e"]
print(ranked[:3])
print(ranked[-1])
print(ranked[::-1][:2])
# Expected: ['a', 'b', 'c']
# e
# ['e', 'd']
''',
        expected="['a', 'b', 'c'] / e / ['e', 'd']",
        types="list[T] -> list[T] or T",
        params="slice stop is exclusive. ranked[:k] is the usual top-k cut.",
        interview="top-k is a slice after sorting, not a separate data structure.",
        mistake="Using ranked[:k] before sorting.",
        keywords=["slice", "top-k", "negative index"],
        lesson="/retrievers",
    ),
    entry(
        id="python-dedupe",
        category="python",
        title="Deduplication while preserving order",
        when="Merge hybrid hits without losing the first-seen rank.",
        setup="Python 3.11+. No external packages.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

hits = ["hr-26", "eng-e403", "hr-26", "hr-us"]
print(list(dict.fromkeys(hits)))
# Expected: ['hr-26', 'eng-e403', 'hr-us']
''',
        expected="['hr-26', 'eng-e403', 'hr-us']",
        types="list[str] -> list[str]",
        params="dict.fromkeys keeps first occurrence order in Python 3.7+.",
        interview="This is the usual unique() helper in fusion and parent-child retrieval.",
        mistake="list(set(hits)) drops order and can change evaluation metrics.",
        keywords=["dedupe", "unique", "fromkeys"],
        lesson="/advanced-rag/retrieval",
    ),
    entry(
        id="python-functions-args",
        category="python",
        title="Functions and variable arguments",
        when="Write retrieve(*queries) helpers and configurable metric functions.",
        setup="Python 3.11+. No external packages.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

def hit_at_k(gold, ranked, k=3, *extra_gold):
    labels = set(gold) | set(extra_gold)
    return int(any(doc_id in labels for doc_id in ranked[:k]))

print(hit_at_k({"hr-26"}, ["hr-us", "hr-26"], 2, "hr-25"))
# Expected: 1
''',
        expected="1",
        types="(set[str], list[str], int, *str) -> int",
        params="k is keyword-friendly. *extra_gold collects extra labels.",
        interview="Show default arguments and explain mutable default pitfalls.",
        mistake="def f(items=[]) shares one list across calls.",
        keywords=["def", "*args", "default argument"],
        lesson="/llm-evals",
    ),
    entry(
        id="python-classes",
        category="python",
        title="Classes and objects",
        when="Wrap a tiny in-memory retriever with state.",
        setup="Python 3.11+. No external packages.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

class KeywordRetriever:
    def __init__(self, docs):
        self.docs = docs

    def invoke(self, query, k=2):
        scored = [
            (sum(token in doc["text"].lower() for token in query.lower().split()), doc["id"])
            for doc in self.docs
        ]
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [doc_id for score, doc_id in scored[:k] if score > 0]

retriever = KeywordRetriever([
    {"id": "eng-e403", "text": "E403 permission failure"},
    {"id": "hr-26", "text": "India leave 2026"},
])
print(retriever.invoke("E403 permission"))
# Expected: ['eng-e403']
''',
        expected="['eng-e403']",
        types="KeywordRetriever.invoke(str, k=2) -> list[str]",
        params="self holds corpus state. invoke mirrors LangChain retriever naming.",
        interview="A retriever is an object with a query method, not a prompt.",
        mistake="Storing request-specific query text on self in a shared server object.",
        keywords=["class", "retriever", "invoke"],
        lesson="/retrievers",
    ),
    entry(
        id="python-type-hints",
        category="python",
        title="Type hints",
        when="Document retriever contracts in interviews and production code.",
        setup="Python 3.11+. No external packages.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

def top_k(scores: dict[str, float], k: int = 2) -> list[str]:
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))[:k]

print(top_k({"hr-26": 0.7, "eng-e403": 0.9, "hr-us": 0.7}))
# Expected: ['eng-e403', 'hr-26']
''',
        expected="['eng-e403', 'hr-26']",
        types="dict[str, float] -> list[str]",
        params="Hints are not runtime validators unless you add a checker or Pydantic.",
        interview="Say the signature before writing the body.",
        mistake="Believing type hints reject bad runtime values.",
        keywords=["type hints", "annotations"],
        lesson="/structured-output",
    ),
    entry(
        id="python-typeddict",
        category="python",
        title="TypedDict",
        when="Describe LangGraph state keys without runtime validation.",
        setup="Python 3.11+. No external packages.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

from typing import NotRequired, TypedDict

class InvoiceState(TypedDict):
    unit_price: int
    quantity: int
    total: NotRequired[int]

state: InvoiceState = {"unit_price": 50, "quantity": 3}
state["total"] = state["unit_price"] * state["quantity"]
print(state)
# Expected: {'unit_price': 50, 'quantity': 3, 'total': 150}
''',
        expected="{'unit_price': 50, 'quantity': 3, 'total': 150}",
        types="TypedDict instance is a plain dict at runtime.",
        params="NotRequired marks keys that may be absent from the input.",
        interview="TypedDict is a schema for readers and LangGraph channels. It does not validate values.",
        mistake="Expecting TypedDict to raise if quantity is a string.",
        keywords=["TypedDict", "NotRequired", "LangGraph", "state"],
        lesson="/langgraph/foundations#ch-31",
    ),
    entry(
        id="python-annotated-literal",
        category="python",
        title="Annotated and Literal",
        when="Constrain route labels and attach reducer metadata.",
        setup="Python 3.11+. No external packages.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

from typing import Annotated, Literal
import operator

Route = Literal["sparse", "dense", "sql"]
Messages = Annotated[list[str], operator.add]

def choose(route: Route) -> str:
    return f"using {route}"

print(choose("sparse"))
print(Messages.__metadata__)
# Expected: using sparse
# (<built-in function add>,)
''',
        expected="using sparse, then the add reducer metadata.",
        types="Literal limits allowed strings. Annotated attaches extra metadata.",
        params="LangGraph reducers are commonly written Annotated[list, operator.add].",
        interview="Literal is the routing vocabulary. Annotated is how reducers are declared.",
        mistake="Using a free string route and missing an unhandled branch.",
        keywords=["Annotated", "Literal", "operator.add", "reducer"],
        lesson="/langgraph/foundations#ch-32",
    ),
    entry(
        id="python-dataclasses",
        category="python",
        title="Dataclasses",
        when="Hold evaluation cases without writing boilerplate constructors.",
        setup="Python 3.11+. No external packages.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

from dataclasses import dataclass

@dataclass(frozen=True)
class EvalCase:
    case_id: str
    question: str
    gold_ids: tuple[str, ...]

case = EvalCase("c1", "India leave 2026?", ("hr-26",))
print(case.case_id, case.gold_ids)
# Expected: c1 ('hr-26',)
''',
        expected="c1 ('hr-26',)",
        types="EvalCase frozen dataclass",
        params="frozen=True makes cases hashable if all fields are hashable.",
        interview="Golden datasets are records. Dataclasses keep the schema visible.",
        mistake="Using a mutable list field as a default without default_factory.",
        keywords=["dataclass", "eval case"],
        lesson="/llm-evals",
    ),
    entry(
        id="python-pydantic",
        category="python",
        title="Pydantic models and Field validation",
        when="Validate structured LLM outputs and tool arguments.",
        setup="Install pydantic.",
        classification="Standalone — Offline",
        code='''# Classification: Standalone — Offline
# Install:
# python -m pip install pydantic

from pydantic import BaseModel, Field, ValidationError

class Rewrite(BaseModel):
    standalone: str = Field(min_length=3)
    step_back: str

print(Rewrite(standalone="Resolve E403", step_back="What is scoped-token auth?").standalone)
try:
    Rewrite(standalone="x", step_back="y")
except ValidationError as exc:
    print(type(exc).__name__)
# Expected: Resolve E403
# ValidationError
''',
        expected="Resolve E403 then ValidationError",
        types="dict-like input -> Rewrite instance",
        params="Field(min_length=3) rejects tiny rewrites.",
        interview="with_structured_output uses a Pydantic schema as the contract.",
        mistake="Reading .content after structured output already returned a model.",
        keywords=["Pydantic", "BaseModel", "Field", "ValidationError", "NameError"],
        lesson="/structured-output",
    ),
    entry(
        id="python-decorators",
        category="python",
        title="Decorators",
        when="Register tools or tracing wrappers around functions.",
        setup="Python 3.11+. No external packages.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

def counted(fn):
    def wrapper(*args, **kwargs):
        wrapper.calls += 1
        return fn(*args, **kwargs)
    wrapper.calls = 0
    return wrapper

@counted
def retrieve(query: str) -> str:
    return query.upper()

print(retrieve("e403"), retrieve.calls)
# Expected: E403 1
''',
        expected="E403 1",
        types="decorator(fn) -> wrapped fn",
        params="@tool and @traceable are decorators that register metadata.",
        interview="A decorator is a function that returns a function. Mention functools.wraps in production.",
        mistake="Forgetting that @tool changes the object from a plain function into a Tool.",
        keywords=["decorator", "tool", "traceable"],
        lesson="/tools",
    ),
    entry(
        id="python-exceptions",
        category="python",
        title="Exception handling",
        when="Fail closed on unknown departments or missing credentials.",
        setup="Python 3.11+. No external packages.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

def approved_total(dept: str) -> int:
    if dept not in {"hr", "engineering"}:
        raise ValueError("Unknown department")
    return {"hr": 600, "engineering": 1200}[dept]

try:
    print(approved_total("sales"))
except ValueError as exc:
    print(type(exc).__name__, str(exc))
# Expected: ValueError Unknown department
''',
        expected="ValueError Unknown department",
        types="raises ValueError before any query runs",
        params="Catch the specific exception you can handle.",
        interview="Allowlists should reject before SQL executes.",
        mistake="Bare except: hides the real failure.",
        keywords=["try", "except", "ValueError", "allowlist"],
        lesson="/advanced-rag/beyond-text#ch-23",
    ),
    entry(
        id="python-generators",
        category="python",
        title="Generators and yield",
        when="Stream chunks or evaluation rows without building a giant list.",
        setup="Python 3.11+. No external packages.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

def windows(tokens, size=2):
    for i in range(0, len(tokens), size):
        yield tokens[i:i + size]

print(list(windows(["retrieve", "fuse", "rerank", "pack"])))
# Expected: [['retrieve', 'fuse'], ['rerank', 'pack']]
''',
        expected="[['retrieve', 'fuse'], ['rerank', 'pack']]",
        types="Iterator[list[str]]",
        params="yield pauses the function and resumes on next().",
        interview="Streaming token output is a generator/iterator pattern.",
        mistake="Calling a generator twice and expecting the second pass to replay values.",
        keywords=["yield", "generator", "stream"],
        lesson="/models",
    ),
    entry(
        id="python-async",
        category="python",
        title="Async and await",
        when="Overlap independent model or retrieval calls.",
        setup="Python 3.11+. No external packages.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

import asyncio

async def fake_retrieve(query: str) -> str:
    await asyncio.sleep(0)
    return query.upper()

async def main():
    results = await asyncio.gather(fake_retrieve("e403"), fake_retrieve("leave"))
    print(results)

asyncio.run(main())
# Expected: ['E403', 'LEAVE']
''',
        expected="['E403', 'LEAVE']",
        types="coroutine -> awaited result",
        params="asyncio.run starts the event loop for a script.",
        interview="ainvoke is the async twin of invoke. Do not mix blocking calls into the loop.",
        mistake="Calling asyncio.run inside an already running notebook loop without nest_asyncio or await.",
        keywords=["async", "await", "ainvoke", "gather"],
        lesson="/langgraph/quality#ch-56",
    ),
    entry(
        id="python-files-jsonl",
        category="python",
        title="File handling, JSON and JSONL",
        when="Load golden datasets and write evaluation rows.",
        setup="Python 3.11+. No external packages.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

import json
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as folder:
    path = Path(folder) / "goldens.jsonl"
    rows = [{"id": "c1", "q": "E403?"}, {"id": "c2", "q": "leave?"}]
    path.write_text("\\n".join(json.dumps(row) for row in rows) + "\\n", encoding="utf-8")
    loaded = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    print([row["id"] for row in loaded])
# Expected: ['c1', 'c2']
''',
        expected="['c1', 'c2']",
        types="JSONL file -> list[dict]",
        params="One JSON object per line. Always set encoding='utf-8'.",
        interview="Eval datasets are usually JSONL so a bad line does not destroy the file.",
        mistake="json.load on a JSONL file.",
        keywords=["json", "jsonl", "pathlib", "file"],
        lesson="/llm-evals",
    ),
    entry(
        id="python-env",
        category="python",
        title="Environment variable management",
        when="Load API keys without hard-coding secrets.",
        setup="Optional python-dotenv. The snippet uses os.environ only.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

import os

os.environ.setdefault("CHAT_MODEL", "gpt-4o-mini")
print(os.getenv("CHAT_MODEL"))
print(os.getenv("OPENAI_API_KEY") is None)
# Expected: gpt-4o-mini
# True  (when the key is unset in this teaching process)
''',
        expected="gpt-4o-mini and a boolean for whether the key is missing.",
        types="os.getenv(name, default) -> str | None",
        params="Never print secret values. Check presence only.",
        interview="Say where the key comes from and what happens if it is missing.",
        mistake="Committing .env or hard-coding a key in a notebook.",
        keywords=["environment", "dotenv", "OPENAI_API_KEY", "NameError"],
        lesson="/models",
    ),
    entry(
        id="numpy-vectors",
        category="numpy",
        title="Creating vectors, matrices, shapes and axes",
        when="Inspect embedding batches before similarity math.",
        setup="Install numpy.",
        code='''# Classification: Standalone — Offline
# Install:
# python -m pip install numpy

import numpy as np

vec = np.array([3.0, 4.0])
mat = np.array([[3.0, 4.0], [0.0, 1.0]])
print(vec.shape, mat.shape, mat.mean(axis=0), mat.mean(axis=1))
# Expected: (2,) (2, 2) [1.5 2.5] [3.5 0.5]
''',
        expected="(2,) (2, 2) [1.5 2.5] [3.5 0.5]",
        types="ndarray",
        params="axis=0 collapses rows; axis=1 collapses columns.",
        interview="embed_documents returns a 2D array: (n_docs, dim).",
        mistake="Confusing shape (n,) with (n, 1) during broadcasting.",
        keywords=["numpy", "shape", "axis", "matrix"],
        lesson="/advanced-rag/fundamentals#ch-2",
    ),
    entry(
        id="numpy-broadcast-normalize",
        category="numpy",
        title="Broadcasting, normalization, /= and @",
        when="L2-normalize embeddings before cosine similarity.",
        setup="Install numpy.",
        code='''# Classification: Standalone — Offline
# Install:
# python -m pip install numpy

import numpy as np

vec = np.array([[3.0, 4.0], [0.0, 2.0]])
norms = np.linalg.norm(vec, axis=1, keepdims=True)
vec /= np.maximum(norms, 1e-12)
print(np.round(vec, 3))
print(round(float(vec[0] @ vec[1]), 3))
# Expected:
# [[0.6 0.8]
#  [0.  1. ]]
# 0.8
''',
        expected="normalized rows and cosine 0.8",
        types="ndarray /= broadcasts norms; @ is matrix multiply / dot",
        params="keepdims=True keeps shape (n, 1) so division broadcasts across columns.",
        interview="Explain /= as in-place divide and @ as the dot product after normalization.",
        mistake="Dividing by a 1D norm vector and hitting a shape error.",
        keywords=["broadcasting", "normalize", "/=", "@", "cosine"],
        lesson="/advanced-rag/fundamentals#ch-2",
    ),
    entry(
        id="numpy-similarity",
        category="numpy",
        title="Dot product, cosine similarity, cosine distance, Euclidean distance",
        when="Score a query vector against document vectors.",
        setup="Install numpy.",
        code='''# Classification: Standalone — Offline
# Install:
# python -m pip install numpy

import numpy as np

q = np.array([0.6, 0.8])
d = np.array([0.8, 0.6])
dot = float(q @ d)
cosine = dot / (np.linalg.norm(q) * np.linalg.norm(d))
print(round(dot, 2), round(float(cosine), 2), round(1 - float(cosine), 2), round(float(np.linalg.norm(q - d)), 3))
# Expected: 0.96 0.96 0.04 0.283
''',
        expected="0.96 0.96 0.04 0.283",
        types="vectors -> float scores",
        params="On unit vectors, dot product equals cosine similarity.",
        interview="Higher cosine is better. Lower cosine distance and Euclidean distance are better.",
        mistake="Comparing raw unnormalized dots across documents of different lengths.",
        keywords=["dot", "cosine", "euclidean", "distance"],
        lesson="/advanced-rag/fundamentals#ch-2",
    ),
    entry(
        id="numpy-topk",
        category="numpy",
        title="argmax, argsort, top-k, percentiles and thresholds",
        when="Select the best documents from a score array.",
        setup="Install numpy.",
        code='''# Classification: Standalone — Offline
# Install:
# python -m pip install numpy

import numpy as np

scores = np.array([0.12, 0.93, 0.44, 0.93])
print(int(scores.argmax()))
order = np.argsort(-scores, kind="stable")
print(order[:2].tolist())
print(float(np.median(scores)), float(np.percentile(scores, 50)))
print(scores[scores >= 0.9].tolist())
weights = np.array([0.2, 0.8])
print(round(float(np.average(np.array([0.5, 1.0]), weights=weights)), 2))
# Expected: 1 then a stable top-2, median 0.685, threshold hits, weighted 0.9
''',
        expected="argmax 1; stable argsort; median/percentile; threshold filter; weighted average 0.9",
        types="ndarray -> indices or filtered scores",
        params="kind='stable' keeps original order for ties.",
        interview="Top-k is argsort plus a slice. State whether higher scores are better.",
        mistake="Using argmax when you need the full ranking.",
        keywords=["argmax", "argsort", "topk", "percentile", "threshold"],
        lesson="/advanced-rag/retrieval",
    ),
    entry(
        id="chatopenai",
        category="models",
        title="ChatOpenAI invoke, batch and stream",
        when="Call a hosted chat model from LangChain.",
        setup="langchain-openai and OPENAI_API_KEY.",
        classification="Standalone — API Required",
        code='''# Classification: Standalone — API Required
# Install:
# python -m pip install langchain-openai
# Requires: OPENAI_API_KEY

from langchain_openai import ChatOpenAI

model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
message = model.invoke("Reply with the single word: ready")
print(type(message).__name__)
print(message.content)
# Live output is provider-dependent. Static check only unless credentials are authorized.
''',
        expected="AIMessage and a short content string. Live output is not claimed here.",
        types="str | list[messages] -> AIMessage; batch -> list[AIMessage]; stream -> iterator",
        params="temperature=0 for deterministic teaching. Pin the model name.",
        interview="invoke returns an AIMessage, not a bare string.",
        mistake="Printing the message object and expecting only the text.",
        keywords=["ChatOpenAI", "invoke", "batch", "stream", "ainvoke"],
        lesson="/models",
    ),
    entry(
        id="other-chat-models",
        category="models",
        title="ChatAnthropic, Google GenAI and Hugging Face chat models",
        when="Swap providers without rewriting the rest of the chain.",
        setup="Provider package plus the matching API key or local runtime.",
        classification="Standalone — API Required",
        code='''# Classification: Standalone — API Required
# Install:
# python -m pip install langchain-anthropic langchain-google-genai langchain-huggingface
# Requires: ANTHROPIC_API_KEY and/or GOOGLE_API_KEY, or a local Hugging Face runtime.

from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI

claude = ChatAnthropic(model="claude-3-5-sonnet-latest", temperature=0)
gemini = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)
print(type(claude).__name__, type(gemini).__name__)
# Construction can succeed without a call. Live invoke needs credentials and is not claimed here.
''',
        expected="Class names after construction. No live call is claimed.",
        types="same Runnable interface: invoke/batch/stream",
        params="Pin model IDs. Hugging Face can be local or endpoint-based.",
        interview="The point of the Models abstraction is provider swap with the same LCEL pipe.",
        mistake="Assuming every provider returns identical metadata fields.",
        keywords=["ChatAnthropic", "Google", "HuggingFace", "provider"],
        lesson="/models",
    ),
    entry(
        id="embeddings-api",
        category="models",
        title="OpenAIEmbeddings and local embedding alternatives",
        when="Turn queries and documents into vectors.",
        setup="langchain-openai for hosted embeddings; sentence-transformers for a local model.",
        classification="Standalone — API Required",
        code='''# Classification: Standalone — API Required
# Install:
# python -m pip install langchain-openai sentence-transformers
# Requires: OPENAI_API_KEY for OpenAIEmbeddings. Local models may download weights.

from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
# query_vec = embeddings.embed_query("India leave 2026")  # list[float]
# doc_vecs = embeddings.embed_documents(["doc one", "doc two"])  # list[list[float]]
print(type(embeddings).__name__)
''',
        expected="OpenAIEmbeddings. Live vectors are not claimed without an authorized API call.",
        types="embed_query(str) -> list[float]; embed_documents(list[str]) -> list[list[float]]",
        params="Query and documents must use the same embedding model.",
        interview="Never mix embedding models between index time and query time.",
        mistake="Calling embed_query on a list of documents.",
        keywords=["OpenAIEmbeddings", "embed_query", "embed_documents", "sentence-transformers"],
        lesson="/models",
    ),
    entry(
        id="prompts-messages",
        category="models",
        title="PromptTemplate, ChatPromptTemplate and messages",
        when="Fill slots and build role-based chat prompts.",
        setup="langchain-core.",
        code='''# Classification: Standalone — Offline
# Install:
# python -m pip install langchain-core

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, PromptTemplate

prompt = PromptTemplate.from_template("Explain {topic} in one sentence.")
print(prompt.invoke({"topic": "RAG"}).to_string())
chat = ChatPromptTemplate.from_messages([
    ("system", "Answer only from context."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])
value = chat.invoke({"history": [HumanMessage("Hi"), AIMessage("Hello")], "question": "Leave policy?"})
print(len(value.messages), isinstance(SystemMessage("x"), SystemMessage))
''',
        expected="Formatted prompt text, then message count 4.",
        types="dict -> PromptValue / ChatPromptValue",
        params="MessagesPlaceholder inserts a list of messages.",
        interview="Prompt templates separate the wording from the runtime values.",
        mistake="Forgetting a placeholder key and getting a KeyError at invoke time.",
        keywords=["PromptTemplate", "ChatPromptTemplate", "MessagesPlaceholder", "SystemMessage"],
        lesson="/prompts",
    ),
    entry(
        id="few-shot-structured-parsers",
        category="models",
        title="Few-shot prompting, structured output and parsers",
        when="Show examples, or force a typed result.",
        setup="langchain-core, langchain-openai, pydantic. Live structured output needs an API key.",
        classification="Standalone — API Required",
        code='''# Classification: Standalone — API Required
# Install:
# python -m pip install langchain-core langchain-openai pydantic
# Requires: OPENAI_API_KEY for a live model call.

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from pydantic import BaseModel

example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{question}"),
    ("ai", "{answer}"),
])
few_shot = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    examples=[{"question": "2+2?", "answer": "4"}],
)
print(few_shot.invoke({}).to_messages()[0].content)

class Topic(BaseModel):
    name: str

print(StrOutputParser().invoke("plain text"))
# model.with_structured_output(Topic) returns Topic, not AIMessage.
''',
        expected="Few-shot example text and parser output 'plain text'. Live structured output is not claimed.",
        types="StrOutputParser -> str; with_structured_output(Model) -> Model instance",
        params="JsonOutputParser and PydanticOutputParser remain useful when native structured output is unavailable.",
        interview="Prefer native structured output; keep parsers as the fallback contract.",
        mistake="Parsing a Pydantic object as if it were still an AIMessage.",
        keywords=["few-shot", "structured output", "StrOutputParser", "PydanticOutputParser"],
        lesson="/output-parsers",
    ),
    entry(
        id="lcel-pipe",
        category="lcel",
        title="Pipe operator, sequential chains and RunnableSequence",
        when="Compose prompt, model and parser without manual handoff.",
        setup="langchain-core. A live model is optional for this shape demo.",
        code='''# Classification: Standalone — Offline
# Install:
# python -m pip install langchain-core

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableSequence

prompt = PromptTemplate.from_template("Topic: {topic}")
fake_model = RunnableLambda(lambda prompt_value: prompt_value.to_string().upper())
parser = StrOutputParser()
chain = prompt | fake_model | parser
same = RunnableSequence(prompt, fake_model, parser)
print(chain.invoke({"topic": "rag"}))
print(same.invoke({"topic": "rag"}))
# Expected: TOPIC: RAG twice
''',
        expected="TOPIC: RAG twice",
        types="dict -> str",
        params="| builds a sequence. RunnableSequence is the explicit form.",
        interview="LCEL is function composition with a shared Runnable interface.",
        mistake="Calling invoke on each step by hand after already building a pipe.",
        keywords=["LCEL", "pipe", "RunnableSequence"],
        related=["runnable-table"],
        lesson="/chains",
    ),
    entry(
        id="runnable-parallel-passthrough",
        category="lcel",
        title="RunnableParallel, RunnableLambda and RunnablePassthrough",
        when="Fan out branches or keep the original input beside a retrieval result.",
        setup="langchain-core.",
        code='''# Classification: Standalone — Offline
# Install:
# python -m pip install langchain-core

from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough

chain = RunnableParallel({
    "original": RunnablePassthrough(),
    "upper": RunnableLambda(lambda text: text.upper()),
})
print(chain.invoke("e403"))
# Expected: {'original': 'e403', 'upper': 'E403'}
''',
        expected="{'original': 'e403', 'upper': 'E403'}",
        types="input -> dict of branch outputs",
        params="RunnablePassthrough returns its input unchanged.",
        interview="RAG chains often use passthrough to keep the question next to retrieved context.",
        mistake="Expecting RunnableParallel to return a list instead of a dict.",
        keywords=["RunnableParallel", "RunnableLambda", "RunnablePassthrough"],
        lesson="/runnables",
    ),
    entry(
        id="runnable-branch-retry",
        category="lcel",
        title="Conditional chains, retry, fallback, config and streaming",
        when="Route by input, retry a flaky step, or stream tokens.",
        setup="langchain-core.",
        code='''# Classification: Standalone — Offline
# Install:
# python -m pip install langchain-core

from langchain_core.runnables import RunnableBranch, RunnableLambda

branch = RunnableBranch(
    (lambda text: text.startswith("sql:"), RunnableLambda(lambda text: "SQL path")),
    RunnableLambda(lambda text: "RAG path"),
)
print(branch.invoke("sql: trips"))
print(branch.invoke("leave policy"))
# Retry/fallback: runnable.with_retry() and runnable.with_fallbacks([backup])
# Config: chain.invoke(value, config={"tags": ["interview"], "metadata": {"user": "demo"}})
# Stream: for chunk in chain.stream(value): ...
''',
        expected="SQL path then RAG path",
        types="branch input -> selected runnable output",
        params="The last branch is the default. Tags and metadata flow into tracing.",
        interview="Name the condition, the selected path, and the default path.",
        mistake="Putting the default branch first so later conditions never run.",
        keywords=["RunnableBranch", "retry", "fallback", "tags", "stream"],
        lesson="/chains",
    ),
    entry(
        id="runnable-table",
        category="lcel",
        title="Runnable input and output table",
        when="Revise what each primitive receives and returns.",
        setup="Reference table. No code execution required.",
        classification="Illustrative Excerpt",
        language="text",
        code='''RunnableSequence: input of step 1 -> output of last step
RunnableParallel: same input -> dict of branch outputs
RunnableLambda: any Python value -> function return value
RunnablePassthrough: input -> same input
RunnableBranch: input -> output of the first matching branch
Retriever: query string -> list[Document]
Chat model: messages or string -> AIMessage
Parser: model output -> str / dict / Pydantic object
''',
        expected="Use this table while explaining an LCEL graph.",
        types="See each row.",
        params="Always state the invoke input type.",
        interview="Interviewers listen for input/output types more than class names.",
        mistake="Saying a chat model returns a string by default.",
        keywords=["Runnable", "table", "invoke"],
        lesson="/runnables",
    ),
    entry(
        id="document-object",
        category="loading",
        title="Document object creation",
        when="Normalize any loader output before splitting or indexing.",
        setup="langchain-core.",
        code='''# Classification: Standalone — Offline
# Install:
# python -m pip install langchain-core

from langchain_core.documents import Document

doc = Document(page_content="India employees receive 20 days.", metadata={"id": "hr-26"})
print(doc.page_content)
print(doc.metadata["id"])
# Expected: India employees receive 20 days.
# hr-26
''',
        expected="page text and id hr-26",
        types="Document(page_content: str, metadata: dict)",
        params="Keep a stable metadata id for citations and evaluation.",
        interview="Every loader should end as Document objects.",
        mistake="Indexing raw strings and losing source IDs.",
        keywords=["Document", "metadata"],
        lesson="/document-loaders",
    ),
    entry(
        id="text-loaders",
        category="loading",
        title="Text, CSV, Markdown, directory and PDF loading",
        when="Bring local files into Documents.",
        setup="langchain-community and pypdf for PDFs. Provide a real file path.",
        classification="Local Project Example",
        code='''# Classification: Local Project Example
# Setup:
# Create sample files first. PDF loading requires an explicit path such as ./notes.pdf.
# Install:
# python -m pip install langchain-community langchain-core pypdf

from pathlib import Path
from langchain_community.document_loaders import CSVLoader, DirectoryLoader, PyPDFLoader, TextLoader

Path("sample.txt").write_text("Scoped tokens expire after 60 minutes.", encoding="utf-8")
print(TextLoader("sample.txt", encoding="utf-8").load()[0].page_content)
# CSVLoader("rows.csv").load()
# DirectoryLoader("docs", glob="**/*.md", loader_cls=TextLoader).load()
# PyPDFLoader("notes.pdf").load()  # requires that PDF path to exist
''',
        expected="The sample text sentence. Other loaders need their files.",
        types="loader.load() -> list[Document]",
        params="Always pass encoding for text. PDF path is a prerequisite.",
        interview="Name the loader, the path, and the Document fields you keep.",
        mistake="Calling PyPDFLoader without a real file.",
        keywords=["TextLoader", "CSVLoader", "PyPDFLoader", "DirectoryLoader", "Markdown"],
        lesson="/document-loaders",
    ),
    entry(
        id="web-loader",
        category="loading",
        title="Web document loading",
        when="Fetch a public page for a teaching demo.",
        setup="Network access and a maintained HTML loader. Opt in only.",
        classification="Standalone — API Required",
        code='''# Classification: Standalone — API Required
# Install:
# python -m pip install langchain-community beautifulsoup4
# Requires: network access. Do not scrape private pages.

# from langchain_community.document_loaders import WebBaseLoader
# docs = WebBaseLoader("https://example.com").load()
print("Web loading is opt-in and needs a reachable URL.")
''',
        expected="No live fetch is claimed in the default offline path.",
        types="URL -> list[Document]",
        params="Set a user agent if the site requires it. Respect robots and auth.",
        interview="Web loaders are ingestion, not retrieval.",
        mistake="Treating fetched HTML as already cleaned text.",
        keywords=["WebBaseLoader", "html"],
        lesson="/document-loaders",
    ),
    entry(
        id="recursive-token-markdown-split",
        category="loading",
        title="Recursive, token and Markdown heading splitters",
        when="Chunk long text while preserving useful boundaries.",
        setup="langchain-text-splitters. Token splitting may need tiktoken.",
        code='''# Classification: Standalone — Offline
# Install:
# python -m pip install langchain-text-splitters tiktoken

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter, TokenTextSplitter

text = "Leave policy. " * 20
chunks = RecursiveCharacterTextSplitter(chunk_size=40, chunk_overlap=10).split_text(text)
print(len(chunks) > 1, chunks[0][:12])
headers = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "h1")]).split_text("# Leave\\nIndia 20 days")
print(headers[0].metadata.get("h1"))
print(len(TokenTextSplitter(chunk_size=8, chunk_overlap=0).split_text(text)) > 1)
''',
        expected="Multiple recursive chunks, Markdown header metadata, and multiple token chunks.",
        types="str -> list[str] or list[Document]",
        params="chunk_size and chunk_overlap control recall vs duplication.",
        interview="Recursive splitting is the default teaching splitter. Token splitting matches model context units.",
        mistake="Setting overlap larger than chunk_size.",
        keywords=["RecursiveCharacterTextSplitter", "TokenTextSplitter", "MarkdownHeaderTextSplitter"],
        lesson="/text-splitters",
    ),
    entry(
        id="semantic-window-parent-chunking",
        category="loading",
        title="Semantic, sentence-window and parent-child chunking",
        when="Keep local coherence or retrieve small chunks and return larger parents.",
        setup="Offline teaching versions need no API. Library semantic chunking needs embeddings.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

sentences = [
    "India employees receive 20 days.",
    "Contractors follow signed contracts.",
    "Scoped tokens expire after 60 minutes.",
]

def sentence_window(items, index, radius=1):
    start = max(0, index - radius)
    stop = min(len(items), index + radius + 1)
    return " ".join(items[start:stop])

parent = " ".join(sentences[:2])
child = sentences[0]
print(sentence_window(sentences, 1, 1))
print(parent)
print(child)
# Semantic chunking compares neighbouring sentence embeddings and splits on a distance threshold.
''',
        expected="A 3-sentence window around the contractor sentence, then parent and child text.",
        types="list[str] -> window string; parent/child keep metadata links",
        params="radius controls neighbour context. Parent-child retrieval returns the parent after a child hit.",
        interview="Small-to-big retrieval indexes children and answers from parents.",
        mistake="Returning only the child and losing the exception sentence.",
        keywords=["semantic chunking", "sentence window", "parent-child"],
        lesson="/advanced-rag/indexing#ch-3",
    ),
    entry(
        id="chunk-metadata",
        category="loading",
        title="Chunk metadata",
        when="Carry source IDs, page numbers and ACL fields through splitting.",
        setup="langchain-core and langchain-text-splitters.",
        code='''# Classification: Standalone — Offline
# Install:
# python -m pip install langchain-core langchain-text-splitters

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

doc = Document(page_content="A " * 30, metadata={"id": "hr-26", "page": 1})
chunks = RecursiveCharacterTextSplitter(chunk_size=20, chunk_overlap=0).split_documents([doc])
print(chunks[0].metadata["id"], chunks[0].metadata["page"])
# Expected: hr-26 1
''',
        expected="hr-26 1",
        types="list[Document] -> list[Document]",
        params="split_documents copies metadata onto each chunk.",
        interview="Citations fail when chunking drops the source ID.",
        mistake="Using split_text on a Document and losing metadata.",
        keywords=["chunk metadata", "split_documents"],
        lesson="/text-splitters",
    ),
    entry(
        id="inmemory-vectorstore",
        category="vectors",
        title="InMemoryVectorStore add, search, scores and retriever",
        when="Practice vector search without a database server.",
        setup="langchain-core plus an embeddings object. Hosted embeddings need an API key.",
        classification="Standalone — API Required",
        code='''# Classification: Standalone — API Required
# Install:
# python -m pip install langchain-core langchain-openai
# Requires: OPENAI_API_KEY

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
store = InMemoryVectorStore(embeddings)
store.add_documents([Document(page_content="E403 means permission failure.", metadata={"id": "eng-e403"})], ids=["eng-e403"])
# hits = store.similarity_search("permission error", k=1)           # list[Document]
# scored = store.similarity_search_with_score("permission error", k=1)  # list[tuple[Document, float]]
retriever = store.as_retriever(search_kwargs={"k": 1})
print(type(retriever).__name__)
''',
        expected="VectorStoreRetriever after construction. Live search is not claimed without credentials.",
        types="add_documents -> ids; similarity_search -> list[Document]; as_retriever -> retriever",
        params="k controls result count. Filter support depends on the store.",
        interview="A vector store becomes a retriever through as_retriever().",
        mistake="Calling similarity_search on the retriever instead of invoke.",
        keywords=["InMemoryVectorStore", "similarity_search", "as_retriever", "FAISS", "Chroma"],
        lesson="/vector-stores",
    ),
    entry(
        id="faiss-chroma",
        category="vectors",
        title="FAISS and Chroma local indexes",
        when="Persist a local prototype index.",
        setup="faiss-cpu or langchain-chroma. Load only indexes you created.",
        classification="Standalone — API Required",
        code='''# Classification: Standalone — API Required
# Install:
# python -m pip install langchain-community faiss-cpu langchain-chroma langchain-openai
# Requires: OPENAI_API_KEY for hosted embeddings.
# Security: never enable unsafe deserialization for untrusted saved indexes.

print("Create the index locally, save it, and reload only files you trust.")
# FAISS.from_documents(docs, embeddings).save_local("faiss-handbook")
# FAISS.load_local("faiss-handbook", embeddings, allow_dangerous_deserialization=False)
# Chroma.from_documents(docs, embeddings, persist_directory="./chroma-handbook")
''',
        expected="Setup notes. Persistence APIs vary by package version; verify against the installed docs.",
        types="save/load local index objects",
        params="persist_directory keeps Chroma on disk.",
        interview="Say how you would rebuild the index and how you protect saved files.",
        mistake="Loading a downloaded pickle/FAISS file with dangerous deserialization enabled.",
        keywords=["FAISS", "Chroma", "save_local", "persist_directory"],
        lesson="/vector-stores",
    ),
    entry(
        id="vector-ops",
        category="vectors",
        title="Metadata filtering, update, delete and production stores",
        when="Restrict search by year or tenant and maintain the index.",
        setup="Store-specific. Teaching filter example is offline.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

docs = [
    {"id": "hr-26", "year": 2026, "text": "20 days"},
    {"id": "hr-25", "year": 2025, "text": "15 days"},
]
print([doc["id"] for doc in docs if doc["year"] == 2026])
# Production stores: pgvector, Qdrant, Weaviate, Pinecone. Filter before generation.
# Update/delete by stable ID. Do not rebuild the whole corpus for one changed page unless required.
''',
        expected="['hr-26']",
        types="filter predicate -> matching IDs",
        params="ACL filters are authorization, not relevance ranking.",
        interview="Metadata filters must be applied before the model sees restricted text.",
        mistake="Retrieving everything and asking the model to ignore private pages.",
        keywords=["metadata filter", "delete", "update", "pgvector", "Qdrant"],
        lesson="/advanced-rag/indexing#ch-6",
    ),
    entry(
        id="bm25-sparse-retrieval",
        category="retrieval",
        title="BM25 sparse retrieval",
        when="Exact codes, names and rare tokens matter.",
        setup="rank-bm25.",
        code='''# Classification: Standalone — Offline
# Install:
# python -m pip install rank-bm25

import re
from rank_bm25 import BM25Okapi

docs = ["E403 means permission failure", "India employees receive 20 leave days"]
def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

bm25 = BM25Okapi([tokenize(doc) for doc in docs])
scores = bm25.get_scores(tokenize("E403"))
best = int(scores.argmax()) if hasattr(scores, "argmax") else max(range(len(scores)), key=lambda i: scores[i])
print(docs[best])
# Expected: E403 means permission failure
''',
        expected="E403 means permission failure",
        types="query tokens -> score per document",
        params="k1 and b control term saturation and length normalization.",
        interview="BM25 is lexical. It will miss paraphrases that dense retrieval can catch.",
        mistake="Tokenizing documents and queries with different rules.",
        keywords=["BM25", "rank_bm25", "sparse"],
        lesson="/advanced-rag/retrieval#ch-8",
    ),
    entry(
        id="rrf-from-scratch",
        category="retrieval",
        title="Reciprocal Rank Fusion from scratch",
        when="Merge rankings whose raw scores are not comparable.",
        setup="Python 3.11+. No external packages.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

from collections import defaultdict

def reciprocal_rank_fusion(rankings, k=60):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(dict.fromkeys(ranking), start=1):
            scores[doc_id] += 1 / (k + rank)
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))

rankings = [
    ["A", "B", "C"],
    ["B", "D", "A"],
]
print(reciprocal_rank_fusion(rankings))
# Expected: ['B', 'A', 'D', 'C']
''',
        expected="['B', 'A', 'D', 'C']",
        types="list[list[str]] -> list[str]",
        params="k=60 is a common constant, not a universal optimum. Tie-break is alphabetical here.",
        interview="RRF ignores raw scores and adds 1/(k+rank). State the tie-break.",
        mistake="Adding BM25 and cosine scores directly.",
        keywords=["RRF", "reciprocal rank fusion", "hybrid"],
        lesson="/advanced-rag/retrieval#ch-9",
    ),
    entry(
        id="hybrid-mmr-filter",
        category="retrieval",
        title="Dense, hybrid, MMR and metadata-filtered retrieval",
        when="Combine lexical and semantic search, then diversify or filter.",
        setup="Offline teaching sketch. Industry dense search needs a vector store.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

dense = ["hr-26", "hr-us", "finance-26"]
sparse = ["hr-26", "eng-e403"]
hybrid = list(dict.fromkeys(sparse + dense))
print(hybrid)
docs = {"hr-26": 2026, "hr-25": 2025, "hr-us": 2026}
print([doc_id for doc_id in hybrid if docs.get(doc_id) == 2026])
# MMR teaching idea: prefer a relevant hit that is not a near-duplicate of an already chosen hit.
''',
        expected="Merged IDs, then 2026 survivors.",
        types="rankings -> fused IDs -> filtered IDs",
        params="MMR uses fetch_k and lambda_mult. Filters use trusted metadata.",
        interview="Hybrid retrieval is usually sparse + dense + fusion, not one magic class.",
        mistake="Filtering after generation.",
        keywords=["dense", "hybrid", "MMR", "metadata"],
        lesson="/retrievers",
    ),
    entry(
        id="rerank-multiquery-hyde",
        category="retrieval",
        title="Reranking, multi-query, RAG-Fusion, rewrite, HyDE and decomposition",
        when="Improve candidate order or repair a weak query.",
        setup="Teaching sketch is offline. Cross-encoders and LLM rewrites need models.",
        classification="Illustrative Excerpt",
        code='''# Classification: Illustrative Excerpt
# These techniques are assembled from retrievers, fusion and optional model calls.
# Cross-encoder rerank: score (question, passage) pairs and sort descending.
# Multi-query: generate paraphrases, retrieve each, union or fuse.
# RAG-Fusion: multi-query retrieval plus RRF.
# Query rewrite: turn a follow-up into a standalone search string.
# HyDE: embed a hypothetical passage, retrieve real docs, never cite the hypothesis.
# Decomposition: split a multi-part question, retrieve per part, merge with unique IDs.
print("assembled retrieval patterns")
''',
        expected="Conceptual map. Use the linked chapters for runnable cores.",
        types="Depends on the assembled components.",
        params="Bound the number of rewrites, hops and candidates.",
        interview="Say which component is learned and which is deterministic.",
        mistake="Citing a HyDE hypothesis as evidence.",
        keywords=["rerank", "multi-query", "RAG-Fusion", "HyDE", "rewrite", "decomposition"],
        lesson="/advanced-rag/query",
    ),
    entry(
        id="advanced-retrieval-patterns",
        category="retrieval",
        title="Self-query, parent-child, compression, multi-hop, CRAG, adaptive and Self-RAG",
        when="Choose a retrieval policy instead of one fixed top-k search.",
        setup="Mostly assembled patterns. See the Advanced RAG chapters for runnable cores.",
        classification="Illustrative Excerpt",
        code='''# Classification: Illustrative Excerpt
# Self-query: parse a question into a search string plus metadata filters.
# Parent-child: retrieve children, return parents.
# Contextual compression: drop irrelevant sentences after retrieval.
# Multi-hop: second query depends on a fact found in the first hop.
# Corrective RAG: grade evidence and repair or abstain.
# Adaptive RAG: choose the cheapest adequate path.
# Self-RAG: critique relevance and answer support. Teaching versions are inspired, not paper reproductions.
print("policy-level retrieval patterns")
''',
        expected="Use this as a map back to chapters 4, 6, 11 and 16-18.",
        types="question + policy -> evidence list",
        params="Bound retries and keep authorization filters on every path.",
        interview="Name the failure each pattern repairs.",
        mistake="Calling a teaching loop a full Self-RAG reproduction.",
        keywords=["self-query", "CRAG", "adaptive", "Self-RAG", "compression", "multi-hop"],
        lesson="/advanced-rag/intelligent",
    ),
    entry(
        id="minimal-rag",
        category="rag",
        title="Minimal RAG in a single Python file",
        when="An interviewer asks you to implement RAG from scratch.",
        setup="Offline lexical version. Swap in embeddings for dense RAG.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

docs = [
    {"id": "hr-26", "text": "India employees receive 20 annual leave days in 2026."},
    {"id": "eng-e403", "text": "E403 means an access permission failure."},
]

def retrieve(question, k=1):
    scored = []
    q = set(question.lower().split())
    for doc in docs:
        score = len(q & set(doc["text"].lower().split()))
        scored.append((score, doc["id"], doc["text"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [item for item in scored[:k] if item[0] > 0]

def answer(question):
    hits = retrieve(question)
    if not hits:
        return "I do not know from the handbook."
    context = " ".join(f"[{doc_id}] {text}" for _, doc_id, text in hits)
    return f"From {context}"

print(answer("How many leave days in India 2026?"))
# Expected: a grounded sentence citing hr-26
''',
        expected="A grounded sentence citing hr-26.",
        types="question str -> answer str",
        params="Keep retrieve and generate separate so you can evaluate each.",
        interview="The cleanest interview RAG is retrieve, pack, generate, cite, abstain.",
        mistake="Sending the whole corpus to the model and calling it RAG.",
        keywords=["minimal RAG", "from scratch"],
        lesson="/rag",
    ),
    entry(
        id="rag-variants",
        category="rag",
        title="PDF, conversational, hybrid, citation, abstention, SQL and agentic RAG",
        when="Extend the minimal pipeline for a specific interview variant.",
        setup="See linked lessons. SQL must stay read-only and allowlisted.",
        classification="Illustrative Excerpt",
        code='''# Classification: Illustrative Excerpt
# PDF QA: load pages, chunk, retrieve, answer with page citations. PDF path is required.
# Conversation-aware RAG: rewrite the follow-up with history, then retrieve.
# Hybrid + rerank: BM25 + dense -> RRF -> cross-encoder -> pack.
# Metadata-filtered RAG: apply ACL/year filters before generation.
# Citation RAG: require answer sentences to name source IDs.
# Abstention: if no hit clears the threshold, say you do not know.
# Structured-output RAG: return {answer, citations, abstained}.
# Read-only SQL RAG: allowlist the metric function; never execute arbitrary SQL.
# Agentic / bounded corrective RAG: retrieve, grade, optionally retry once, then stop.
print("RAG interview variants")
''',
        expected="Pick the variant that matches the interview prompt.",
        types="Depends on the variant; keep citations and abstention explicit.",
        params="Bound agent loops. Keep SQL parameterized and read-only.",
        interview="Start from minimal RAG, then add the one constraint the interviewer named.",
        mistake="Letting a model emit arbitrary SQL.",
        keywords=["PDF RAG", "SQL RAG", "citation", "abstention", "agentic RAG"],
        lesson="/advanced-rag/production",
    ),
    entry(
        id="stategraph-basic",
        category="langgraph",
        title="StateGraph, TypedDict state, START, END, compile and invoke",
        when="Build a deterministic workflow without an API key.",
        setup="langgraph.",
        code='''# Classification: Standalone — Offline
# Install:
# python -m pip install langgraph

from typing import NotRequired, TypedDict
from langgraph.graph import END, START, StateGraph

class InvoiceState(TypedDict):
    unit_price: int
    quantity: int
    total: NotRequired[int]

def calculate(state: InvoiceState) -> dict:
    return {"total": state["unit_price"] * state["quantity"]}

builder = StateGraph(InvoiceState)
builder.add_node("calculate", calculate)
builder.add_edge(START, "calculate")
builder.add_edge("calculate", END)
app = builder.compile()
print(app.invoke({"unit_price": 50, "quantity": 3}))
# Expected: {'unit_price': 50, 'quantity': 3, 'total': 150}
''',
        expected="{'unit_price': 50, 'quantity': 3, 'total': 150}",
        types="state dict -> updated state dict",
        params="Nodes return partial updates. compile() produces the runnable app.",
        interview="START injects input. END stops scheduling. Edges are control flow; data lives in state.",
        mistake="Calling invoke on the builder before compile().",
        keywords=["StateGraph", "START", "END", "compile", "TypedDict"],
        lesson="/langgraph/foundations#ch-30",
    ),
    entry(
        id="langgraph-routing-reducers",
        category="langgraph",
        title="Conditional edges, reducers, messages and parallel updates",
        when="Route, accumulate lists, or keep chat history.",
        setup="langgraph.",
        code='''# Classification: Standalone — Offline
# Install:
# python -m pip install langgraph

import operator
from typing import Annotated, Literal, TypedDict
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage

class RouteState(TypedDict):
    text: str
    route: Literal["short", "long"]
    notes: Annotated[list[str], operator.add]

def choose(state: RouteState) -> dict:
    route = "short" if len(state["text"]) < 12 else "long"
    return {"route": route, "notes": [route]}

builder = StateGraph(RouteState)
builder.add_node("choose", choose)
builder.add_edge(START, "choose")
builder.add_edge("choose", END)
print(builder.compile().invoke({"text": "E403", "notes": []}))
print(add_messages([], [HumanMessage("hi")])[-1].content)
''',
        expected="route short with notes ['short'], then message content hi.",
        types="reducer(old, new) -> combined value",
        params="operator.add concatenates lists. add_messages merges chat messages.",
        interview="Without a reducer, a parallel update to the same key is a conflict.",
        mistake="Returning the whole state from every node when a partial update is enough.",
        keywords=["conditional edges", "reducer", "add_messages", "operator.add"],
        lesson="/langgraph/workflows",
    ),
    entry(
        id="langgraph-send-command",
        category="langgraph",
        title="Send, Command, checkpoints, interrupt and SQLite persistence",
        when="Fan out workers, jump with state updates, or resume a thread.",
        setup="langgraph and langgraph-checkpoint-sqlite for SQLite.",
        classification="Illustrative Excerpt",
        code='''# Classification: Illustrative Excerpt
# Install:
# python -m pip install langgraph langgraph-checkpoint-sqlite
#
# Send("worker", payload) schedules a dynamic worker.
# Command(goto="next", update={...}) navigates and writes state.
# checkpointer + thread_id stores snapshots. get_state_history lists them.
# interrupt() pauses for human approval; resume with Command(resume=value).
# SqliteSaver.from_conn_string("checkpoints.sqlite") persists locally.
# Use astream / ainvoke for async execution. Keep agent loops bounded.
print("See LangGraph chapters 37-46 for runnable labs.")
''',
        expected="Use the linked labs for executable Send/Command/interrupt examples.",
        types="Depends on the API. Checkpoints are keyed by thread_id.",
        params="Never reuse one thread_id for two users.",
        interview="Persistence is what makes interrupt/resume and time travel possible.",
        mistake="Approving a tool call in the prompt without an actual interrupt boundary.",
        keywords=["Send", "Command", "interrupt", "checkpointer", "thread_id", "SqliteSaver"],
        lesson="/langgraph/persistence",
    ),
    entry(
        id="langgraph-patterns",
        category="langgraph",
        title="Sequential, parallel, iterative, evaluator-optimizer, subgraphs and bounded agents",
        when="Pick a workflow shape before writing nodes.",
        setup="Deterministic nodes can be practiced without API keys.",
        classification="Illustrative Excerpt",
        code='''# Classification: Illustrative Excerpt
# Sequential: A -> B -> C
# Parallel: START fans out, a reducer joins
# Conditional: branch on state
# Iterative: edge back until a bound or success test
# Evaluator-optimizer: generate, score, revise, stop at max rounds
# Subgraph: compile a child graph and add it as a node
# Bounded agent: tool loop with max steps and an allowlist
print("workflow shapes")
''',
        expected="Name the shape, the stop condition, and the state keys.",
        types="graph invoke input -> final state",
        params="Always bound cycles.",
        interview="A loop without a stop condition is the usual agent failure.",
        mistake="Using an unbounded while-tool loop.",
        keywords=["workflow", "evaluator-optimizer", "subgraph", "bounded agent"],
        lesson="/langgraph/workflows",
    ),
    entry(
        id="tools-schema",
        category="agents",
        title="@tool, schemas, invocation and tool calls",
        when="Expose a safe Python function to a model.",
        setup="langchain-core.",
        code='''# Classification: Standalone — Offline
# Install:
# python -m pip install langchain-core pydantic

from langchain_core.tools import tool

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b

print(multiply.name)
print(multiply.invoke({"a": 6, "b": 7}))
# Expected: multiply
# 42
''',
        expected="multiply then 42",
        types="tool.invoke(dict) -> return value; model.bind_tools -> AIMessage with tool_calls",
        params="The docstring becomes the tool description. Type hints become the schema.",
        interview="The model proposes a tool call. Your runtime decides whether to execute it.",
        mistake="Executing every proposed tool call without an allowlist.",
        keywords=["@tool", "tool_calls", "ToolMessage", "bind_tools"],
        lesson="/tools",
    ),
    entry(
        id="tool-loop",
        category="agents",
        title="Processing tool results and trusted execution",
        when="Turn a model-proposed call into a ToolMessage.",
        setup="langchain-core.",
        code='''# Classification: Standalone — Offline
# Install:
# python -m pip install langchain-core

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b

proposal = AIMessage(content="", tool_calls=[{"name": "multiply", "args": {"a": 6, "b": 7}, "id": "call-1"}])
allowed = {"multiply": multiply}
call = proposal.tool_calls[0]
result = allowed[call["name"]].invoke(call["args"])
message = ToolMessage(content=str(result), tool_call_id=call["id"])
print(message.content)
# Expected: 42
''',
        expected="42",
        types="AIMessage.tool_calls -> ToolMessage",
        params="Match tool_call_id so the model can read the result.",
        interview="Distinguish proposal from execution. Log both.",
        mistake="Trusting a tool name that is not on the allowlist.",
        keywords=["ToolMessage", "allowlist", "trusted execution"],
        lesson="/tool-calling",
    ),
    entry(
        id="agent-patterns",
        category="agents",
        title="Modern agents, approval, allowlists, multi-agent, MCP mocks, retry and stop",
        when="Build a bounded tool-using assistant.",
        setup="Use mock tools. Do not add real-world side effects.",
        classification="Illustrative Excerpt",
        code='''# Classification: Illustrative Excerpt
# create_agent / LangGraph tool loops keep state and stop conditions explicit.
# Human approval: interrupt before a side-effecting tool.
# Allowlist: execute only named tools with validated arguments.
# Multi-agent: one planner, one retriever, one writer, with a supervisor bound.
# MCP: mock client/server that lists tools and returns synthetic results.
# Retry only idempotent reads. Stop at max steps or repeated identical calls.
print("agent control patterns")
''',
        expected="Describe proposal, approval, execution, observation, stop.",
        types="agent state includes messages and tool results",
        params="max steps, allowlist, timeout.",
        interview="A safe agent is a bounded loop with trusted execution.",
        mistake="Giving the model a shell tool in an interview demo.",
        keywords=["agent", "approval", "MCP", "allowlist", "termination"],
        lesson="/agents",
    ),
    entry(
        id="memory-threads",
        category="memory",
        title="In-memory and persistent conversation state",
        when="Keep follow-up questions attached to one thread.",
        setup="Python dict for the teaching version. LangGraph checkpointers for persistence.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

threads = {}

def append(thread_id, role, text):
    threads.setdefault(thread_id, []).append({"role": role, "text": text})

append("user-a", "user", "What is E403?")
append("user-b", "user", "Leave policy?")
print(threads["user-a"][0]["text"], len(threads["user-b"]))
# Expected: What is E403? 1
''',
        expected="What is E403? 1",
        types="thread_id -> list[messages]",
        params="Isolate threads. Never key memory only by a display name.",
        interview="Thread isolation is a security property, not just a UX feature.",
        mistake="Using one global chat history for every user.",
        keywords=["memory", "thread_id", "conversation"],
        lesson="/langgraph/persistence#ch-39",
    ),
    entry(
        id="trim-summarize-cache",
        category="memory",
        title="Trimming, summarization, long-term memory, cache, retry, timeout, idempotency",
        when="Keep context bounded and production calls safe.",
        setup="Offline teaching helpers.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

def trim(messages, max_messages=4):
    return messages[-max_messages:]

history = [f"m{i}" for i in range(6)]
print(trim(history))
cache = {}
def cached_lookup(key, loader):
    if key not in cache:
        cache[key] = loader()
    return cache[key]
print(cached_lookup("hr-26", lambda: "20 days"))
# Retries belong on transient read failures. Timeouts belong on every network call.
# Idempotency keys stop a retried write from applying twice.
''',
        expected="Last 4 messages, then cached handbook value.",
        types="list -> trimmed list; cache key -> value",
        params="Summarize older turns instead of dropping required constraints.",
        interview="Name what you trim, what you summarize, and what you persist.",
        mistake="Retrying a non-idempotent payment or email send.",
        keywords=["trim", "summarize", "cache", "retry", "timeout", "idempotency"],
        lesson="/langsmith/memory",
    ),
    entry(
        id="fastapi-logging-tests",
        category="memory",
        title="Structured logging, FastAPI serving, streaming, rate limits and tests",
        when="Expose a handbook endpoint without leaking secrets.",
        setup="fastapi and uvicorn for a live server. The snippet shows the handler shape.",
        classification="Illustrative Excerpt",
        code='''# Classification: Illustrative Excerpt
# Install:
# python -m pip install fastapi uvicorn
#
# Log event names and IDs, never raw secrets or private documents.
# POST /answer with a synthetic question; return {answer, citations}.
# Stream tokens with Server-Sent Events if the UI needs them.
# Rate-limit by authenticated user. Test retrieve() offline with fixtures.
print("serving checklist")
''',
        expected="A production answer API returns citations and hides internals.",
        types="HTTP JSON in -> JSON out",
        params="Timeouts, auth, request IDs.",
        interview="Serving is not just model.invoke in a route.",
        mistake="Returning stack traces or retrieved private text to the client.",
        keywords=["FastAPI", "logging", "streaming", "rate limit", "pytest"],
        lesson="/advanced-rag/production#ch-27",
    ),
    entry(
        id="langsmith-setup",
        category="langsmith",
        title="LangSmith environment, tracing and @traceable",
        when="Inspect a chain after it fails.",
        setup="langsmith. Tracing uploads stay opt-in.",
        classification="Standalone — API Required",
        code='''# Classification: Standalone — API Required
# Install:
# python -m pip install langsmith
# Opt-in only:
# LANGSMITH_TRACING=true
# LANGSMITH_API_KEY=...
# Default teaching mode keeps tracing off.

import os
print(os.getenv("LANGSMITH_TRACING", "false"))
# from langsmith import traceable
# @traceable(name="retrieve", tags=["handbook"], metadata={"stage": "retrieval"})
# def retrieve(question: str) -> list[str]:
#     return ["hr-26"]
''',
        expected="false unless you explicitly enable tracing.",
        types="decorator wraps a function and records a run when enabled",
        params="tags and metadata must be sanitized.",
        interview="A trace is a tree of runs: parent chain, child retriever, child model.",
        mistake="Uploading private prompts or credentials into a shared workspace.",
        keywords=["LangSmith", "traceable", "tags", "metadata"],
        lesson="/langsmith/foundations",
    ),
    entry(
        id="langsmith-eval-feedback",
        category="langsmith",
        title="Datasets, experiments, feedback, custom evaluators and monitoring",
        when="Turn traces into a regression set.",
        setup="LangSmith network calls are opt-in. Offline metrics live in examples/llm-evals.",
        classification="Illustrative Excerpt",
        code='''# Classification: Illustrative Excerpt
# Create a dataset of synthetic questions and gold IDs.
# Run an experiment against one application version.
# Attach feedback only after review.
# Custom evaluators return {key, score, comment}.
# Record latency and token counts. Sanitize online monitoring payloads.
print("observability stays opt-in")
''',
        expected="No remote dataset write is part of the default path.",
        types="example -> run -> evaluator score",
        params="Keep dataset versions immutable.",
        interview="Evaluation without a frozen dataset is just a demo.",
        mistake="Editing gold labels after seeing model outputs.",
        keywords=["dataset", "experiment", "feedback", "evaluator", "TTFT"],
        lesson="/langsmith/evaluation",
    ),
    entry(
        id="classification-metrics",
        category="evals",
        title="Accuracy, precision, recall and F1",
        when="Grade labels such as route choice or abstain/answer.",
        setup="Python 3.11+. No external packages.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

def classification_metrics(y_true, y_pred, positive=1):
    tp = sum(t == positive and p == positive for t, p in zip(y_true, y_pred))
    fp = sum(t != positive and p == positive for t, p in zip(y_true, y_pred))
    fn = sum(t == positive and p != positive for t, p in zip(y_true, y_pred))
    tn = sum(t != positive and p != positive for t, p in zip(y_true, y_pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / len(y_true)
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}

print(classification_metrics([1, 0, 1, 1], [1, 0, 0, 1]))
# Higher is better for all four values.
''',
        expected="accuracy 0.75, precision 1.0, recall 2/3, F1 0.8",
        types="lists of labels -> metric dict",
        params="Choose the positive class explicitly.",
        interview="Accuracy can hide a rare-class failure. Report precision and recall too.",
        mistake="Using accuracy alone on an imbalanced safety set.",
        keywords=["accuracy", "precision", "recall", "F1"],
        lesson="/llm-evals",
    ),
    entry(
        id="retrieval-metrics",
        category="evals",
        title="Hit@k, Precision@k, Recall@k, MRR, MAP and nDCG",
        when="Grade ranked retrieval before judging the answer.",
        setup="Python 3.11+. Local course helpers live in examples/llm-evals.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

def rank_metrics(gold, ranked, k):
    gold = set(gold)
    ranked = list(dict.fromkeys(ranked))[:k]
    hits = 0
    rr = 0.0
    ap = 0.0
    for rank, doc_id in enumerate(ranked, start=1):
        if doc_id in gold:
            hits += 1
            if rr == 0.0:
                rr = 1 / rank
            ap += hits / rank
    return {
        "hit": int(hits > 0),
        "precision": hits / k,
        "recall": hits / len(gold),
        "mrr": rr,
        "map": ap / min(len(gold), k),
    }

print(rank_metrics({"A", "C"}, ["B", "A", "D", "E", "C"], 3))
# Higher is better. Hit is 0/1. Precision@k uses denominator k.
''',
        expected="hit 1, precision 1/3, recall 0.5, mrr 0.5, map 0.25",
        types="gold set + ranked IDs + k -> metric dict",
        params="Deduplicate ranked IDs before scoring.",
        interview="Say the denominator. Precision@k and Recall@k answer different questions.",
        mistake="Computing precision with denominator = returned hits only, without saying so.",
        keywords=["Hit@k", "Precision@k", "Recall@k", "MRR", "MAP", "nDCG"],
        related=["local-eval-lab"],
        lesson="/llm-evals",
    ),
    entry(
        id="local-eval-lab",
        category="evals",
        title="Local course.retrieval_metrics lab",
        when="Run the repository's tested metric helpers.",
        setup="examples/llm-evals. course is a local package, not PyPI.",
        classification="Local Project Example",
        code='''# Classification: Local Project Example
# Setup:
# cd examples/llm-evals
# python -m pip install -r requirements-core.txt
# python -c "from course.retrieval_metrics import rank_metrics; print(rank_metrics({'A','C'}, ['B','A','D'], 3))"
#
# The course package lives at examples/llm-evals/course. It is not a PyPI distribution.

from course.retrieval_metrics import rank_metrics
print(rank_metrics({"A", "C"}, ["B", "A", "D"], 3))
''',
        expected="The same rank metric dict as the pure-Python version, using the lab conventions.",
        types="see course.retrieval_metrics.rank_metrics",
        params="Run from examples/llm-evals so the local package resolves.",
        interview="If you import course, say it is the local lab package.",
        mistake="pip install course",
        keywords=["course.retrieval_metrics", "local project", "llm-evals"],
        lesson="/llm-evals",
    ),
    entry(
        id="rag-triad-judge",
        category="evals",
        title="Faithfulness, contextual metrics, RAG Triad, judges and G-Eval",
        when="Grade whether the answer is supported by retrieved context.",
        setup="Pure-Python claim overlap is a teaching proxy. DeepEval/Ragas are optional.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

def faithfulness(answer_claims, context_claims):
    if not answer_claims:
        return 1.0
    supported = sum(claim in context_claims for claim in answer_claims)
    return supported / len(answer_claims)

print(faithfulness(["20 days", "contractors differ"], ["20 days", "contractors differ", "receipt"]))
# Higher is better. RAG Triad teaching view: context relevance, faithfulness, answer relevance.
# LLM-as-a-judge and G-Eval need a rubric, calibration cases, and usually a model.
# DeepEval and Ragas adapters in this repo are opt-in.
''',
        expected="1.0 for fully supported claims.",
        types="claim lists -> float in [0, 1]",
        params="A teaching overlap score is not semantic entailment.",
        interview="Faithfulness asks whether the answer is supported. Relevance asks whether the answer addresses the question.",
        mistake="Treating a fluent answer as faithful.",
        keywords=["faithfulness", "contextual precision", "contextual recall", "G-Eval", "DeepEval", "Ragas", "RAG Triad"],
        lesson="/llm-evals",
    ),
    entry(
        id="safety-latency-cost-gates",
        category="evals",
        title="Safety, citations, latency, TTFT, cost, regression and release gates",
        when="Decide whether a candidate version may ship.",
        setup="Offline teaching gate.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

def release_gate(baseline, candidate, max_latency_ms=800):
    if candidate["acl_failures"] > 0:
        return "BLOCK"
    if candidate["recall"] + 1e-9 < baseline["recall"]:
        return "BLOCK"
    if candidate["latency_ms"] > max_latency_ms:
        return "REVIEW"
    return "PROMOTE"

print(release_gate({"recall": 0.8}, {"recall": 0.82, "acl_failures": 0, "latency_ms": 120}))
# TTFT is time to first token. Lower latency and cost are better. Higher recall is better.
# Agent trajectory evals check tool order, allowlists and stop conditions.
''',
        expected="PROMOTE",
        types="metric dicts -> BLOCK | REVIEW | PROMOTE",
        params="Safety failures outrank quality gains.",
        interview="A release gate is a decision rule, not a single average score.",
        mistake="Promoting a version that improved BLEU and leaked a restricted document.",
        keywords=["release gate", "TTFT", "latency", "cost", "citation", "trajectory"],
        lesson="/llm-evals",
    ),
    entry(
        id="hyde-offline",
        category="retrieval",
        title="HyDE with an offline hypothetical passage",
        when="A short query needs a richer retrieval probe.",
        setup="Python 3.11+. No external packages.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

docs = {
    "eng-token": "Scoped tokens expire after 60 minutes.",
    "hr-26": "India employees receive 20 leave days in 2026.",
}

def retrieve(text):
    tokens = set(text.lower().replace(".", "").split())
    scored = []
    for doc_id, passage in docs.items():
        score = len(tokens & set(passage.lower().replace(".", "").split()))
        scored.append((score, doc_id))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [doc_id for score, doc_id in scored if score]

question = "Why do short-lived credentials help?"
hypothesis = "Scoped tokens expire after 60 minutes."
hits = retrieve(hypothesis)
print({"hypothesis": hypothesis, "hits": hits, "answer_from": docs[hits[0]]})
# Cite the real document. Never present the hypothesis as evidence.
''',
        expected="hits ['eng-token'] and an answer taken from the real handbook sentence.",
        types="question -> hypothesis -> real document IDs",
        params="Keep the hypothesis out of the citation list.",
        interview="HyDE embeds a fake passage to search, then answers from retrieved real documents.",
        mistake="Returning the hypothetical passage to the user as if it were retrieved evidence.",
        keywords=["HyDE", "hypothetical", "query expansion"],
        related=["rerank-multiquery-hyde"],
        lesson="/advanced-rag/query#ch-14",
    ),
    entry(
        id="sql-rag-readonly",
        category="rag",
        title="Read-only SQL RAG",
        when="The interviewer asks for structured-data question answering.",
        setup="Python sqlite3. Keep queries parameterized and allowlisted.",
        code='''# Classification: Standalone — Offline
# Install: No external packages required.

import sqlite3

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE trips(dept TEXT, amount INTEGER, approved INTEGER)")
db.executemany(
    "INSERT INTO trips VALUES (?, ?, ?)",
    [("engineering", 1200, 1), ("engineering", 800, 0), ("hr", 600, 1)],
)
ALLOWED = {"engineering", "hr", "finance"}

def approved_total(dept):
    if dept not in ALLOWED:
        raise ValueError("Unknown department")
    value = db.execute(
        "SELECT COALESCE(SUM(amount), 0) FROM trips WHERE dept=? AND approved=1",
        (dept,),
    ).fetchone()[0]
    return {"department": dept, "approved_total_inr": value, "source": "trips rollup"}

print(approved_total("engineering"))
print(approved_total("finance"))
''',
        expected="engineering 1200, then finance 0.",
        types="department str -> metric dict",
        params="Allowlist the metric. Bind values. Never execute arbitrary generated SQL.",
        interview="The clean approach is a named read-only function, not a free-form SQL agent.",
        mistake="Interpolating the user string into SQL.",
        keywords=["SQL RAG", "sqlite", "allowlist", "read-only"],
        related=["rag-variants"],
        lesson="/advanced-rag/beyond-text#ch-23",
    ),
]

CHALLENGES = [
    {
        "id": "challenge-cosine",
        "title": "Implement cosine similarity without a library",
        "prompt": "Write cosine(a, b) for two equal-length numeric lists. Return 0.0 if either vector has zero norm.",
        "io": "cosine([1, 0], [1, 0]) -> 1.0; cosine([1, 0], [0, 1]) -> 0.0",
        "hint": "Dot product divided by the product of L2 norms.",
        "solution": '''# Install: No external packages required.
from math import sqrt

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = sqrt(sum(x * x for x in a))
    nb = sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)

print(cosine([1, 0], [1, 0]), cosine([1, 0], [0, 1]))
# Expected: 1.0 0.0
''',
        "explanation": "Cosine ignores magnitude after normalization. Zero vectors need a defined fallback.",
        "complexity": "O(n) time, O(1) extra space.",
        "mistakes": "Forgetting the zero-norm guard; using zip without checking lengths.",
        "followups": "How does this change for batches of embeddings? When would you use cosine distance instead?",
        "related": ["numpy-similarity"],
        "lesson": "/advanced-rag/fundamentals#ch-2",
    },
    {
        "id": "challenge-semantic-chunk",
        "title": "Build semantic chunking",
        "prompt": "Group neighbouring sentences when cosine distance exceeds a threshold. Use the provided synthetic vectors.",
        "io": "Three sentences with vectors [3,4], [4,3], [0,1] and threshold 0.35 should split before the last sentence.",
        "hint": "Normalize, compare adjacent pairs, start a new group on a large distance.",
        "solution": '''# Install:
# python -m pip install numpy
import numpy as np

sentences = ["leave policy", "contractor terms", "token expiry"]
vectors = np.array([[3, 4], [4, 3], [0, 1]], dtype=float)
normalized = []
for row in vectors:
    length = float(np.linalg.norm(row))
    if length == 0.0:
        length = 1e-12
    normalized.append(row / length)
groups = [[sentences[0]]]
for index in range(1, len(sentences)):
    previous_vector = normalized[index - 1]
    current_vector = normalized[index]
    similarity = float(previous_vector @ current_vector)
    distance = 1.0 - similarity
    if distance > 0.35:
        groups.append([])
    groups[-1].append(sentences[index])
print([" ".join(group) for group in groups])
''',
        "explanation": "The first two teaching vectors are close; the third is not.",
        "complexity": "O(n d) for n sentences of dimension d.",
        "mistakes": "Comparing unnormalized vectors; using a global rather than adjacent threshold without saying so.",
        "followups": "How would a real embedding model change the threshold?",
        "related": ["semantic-window-parent-chunking"],
        "lesson": "/advanced-rag/indexing#ch-3",
    },
    {
        "id": "challenge-topk",
        "title": "Return the top-k relevant documents",
        "prompt": "Given scored (doc_id, score) pairs, return the top k IDs with a deterministic tie-break.",
        "io": "[('b', 0.5), ('a', 0.5), ('c', 0.9)], k=2 -> ['c', 'a']",
        "hint": "Sort by score descending, then ID ascending.",
        "solution": '''# Install: No external packages required.
def top_k(scored, k):
    ranked = sorted(scored, key=lambda item: (-item[1], item[0]))
    return [doc_id for doc_id, _ in ranked[:k]]

print(top_k([("b", 0.5), ("a", 0.5), ("c", 0.9)], 2))
# Expected: ['c', 'a']
''',
        "explanation": "The tie-break makes the result testable.",
        "complexity": "O(n log n) with a full sort; a heap can do O(n log k).",
        "mistakes": "Unstable ties; returning scores when the interviewer asked for IDs.",
        "followups": "How would you keep documents and scores together?",
        "related": ["python-sort-lambda"],
        "lesson": "/retrievers",
    },
    {
        "id": "challenge-bm25",
        "title": "Implement BM25 scoring",
        "prompt": "Score one query against a tiny tokenized corpus with a simplified BM25 or a library BM25Okapi.",
        "io": "Query e403 should rank the E403 sentence first.",
        "hint": "Use the same tokenizer at index and query time.",
        "solution": '''# Install:
# python -m pip install rank-bm25
import re
from rank_bm25 import BM25Okapi

docs = [
    "E403 means an access permission failure.",
    "E404 means the requested resource was not found.",
    "India employees receive 20 annual leave days in 2026.",
    "Scoped API tokens expire after sixty minutes.",
]

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

tokenized_corpus = []
for document in docs:
    tokenized_corpus.append(tokenize(document))
bm25 = BM25Okapi(tokenized_corpus)
scores = bm25.get_scores(tokenize("e403"))
best_index = 0
for index, score in enumerate(scores):
    if score > scores[best_index]:
        best_index = index
print(docs[best_index])
''',
        "explanation": "The rare token e403 dominates the lexical score.",
        "complexity": "Index build is linear in tokens; query scoring is linear in documents for this library path.",
        "mistakes": "Different tokenization; ignoring document length.",
        "followups": "Write the IDF formula and explain k1.",
        "related": ["bm25-sparse-retrieval"],
        "lesson": "/advanced-rag/retrieval#ch-8",
    },
    {
        "id": "challenge-rrf",
        "title": "Implement Reciprocal Rank Fusion",
        "prompt": "Fuse two ranked ID lists with k=60 and an alphabetical tie-break.",
        "io": "[['A','B','C'], ['B','D','A']] -> ['B','A','D','C']",
        "hint": "Add 1/(k+rank) and sort by score then ID.",
        "solution": '''# Install: No external packages required.
from collections import defaultdict

def rrf(rankings, k=60):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(dict.fromkeys(ranking), start=1):
            scores[doc_id] += 1 / (k + rank)
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))

print(rrf([["A", "B", "C"], ["B", "D", "A"]]))
# Expected: ['B', 'A', 'D', 'C']
''',
        "explanation": "B wins because it is rank 2 and rank 1. A is rank 1 and rank 3.",
        "complexity": "O(total ranked items + u log u) for u unique IDs.",
        "mistakes": "Using 0-based ranks; adding raw scores.",
        "followups": "How do weights change the formula?",
        "related": ["rrf-from-scratch"],
        "lesson": "/advanced-rag/retrieval#ch-9",
    },
    {
        "id": "challenge-merge-dedupe",
        "title": "Merge and deduplicate retrieved documents",
        "prompt": "Merge two hit lists, keep first-seen order, unique by ID.",
        "io": "['hr-26','eng-e403'] + ['hr-26','hr-us'] -> ['hr-26','eng-e403','hr-us']",
        "hint": "dict.fromkeys on the concatenated IDs.",
        "solution": '''# Install: No external packages required.
def merge_unique(*rankings):
    return list(dict.fromkeys(doc_id for ranking in rankings for doc_id in ranking))

print(merge_unique(["hr-26", "eng-e403"], ["hr-26", "hr-us"]))
''',
        "explanation": "First-seen order preserves the stronger list if you concatenate it first.",
        "complexity": "O(n)",
        "mistakes": "Using a set; deduping after generation.",
        "followups": "When is RRF better than union?",
        "related": ["python-dedupe"],
        "lesson": "/advanced-rag/retrieval#ch-9",
    },
    {
        "id": "challenge-minimal-rag",
        "title": "Build a minimal RAG pipeline",
        "prompt": "Retrieve, abstain if nothing matches, otherwise answer from the hit.",
        "io": "Question about India leave 2026 should cite hr-26.",
        "hint": "Keep retrieve and answer as separate functions.",
        "solution": ENTRIES[[e["id"] for e in ENTRIES].index("minimal-rag")]["code"],
        "explanation": "The interview version is small, inspectable and grounded.",
        "complexity": "Linear scan is fine for a tiny corpus.",
        "mistakes": "No abstention path; no source IDs.",
        "followups": "Where would you add a reranker?",
        "related": ["minimal-rag"],
        "lesson": "/rag",
    },
    {
        "id": "challenge-metadata-retriever",
        "title": "Implement a metadata-filtered retriever",
        "prompt": "Return only documents whose year is 2026 and whose text matches the query tokens.",
        "io": "Query leave with year 2026 should exclude hr-25.",
        "hint": "Filter first, then score.",
        "solution": '''# Install: No external packages required.
docs = [
    {"id": "hr-26", "year": 2026, "text": "india leave 2026"},
    {"id": "hr-25", "year": 2025, "text": "india leave 2025"},
]

def retrieve(query, year):
    tokens = set(query.lower().split())
    hits = [doc for doc in docs if doc["year"] == year and tokens & set(doc["text"].split())]
    return [doc["id"] for doc in hits]

print(retrieve("leave", 2026))
''',
        "explanation": "Authorization and version filters belong before ranking or at least before generation.",
        "complexity": "O(n)",
        "mistakes": "Filtering after the model has already seen private text.",
        "followups": "How do you test that a restricted ID never appears?",
        "related": ["vector-ops"],
        "lesson": "/advanced-rag/indexing#ch-6",
    },
    {
        "id": "challenge-rerank",
        "title": "Build a reranking pipeline",
        "prompt": "Take first-stage hits and reorder them with a pairwise teaching score.",
        "io": "The passage containing the exact error code should move to rank 1.",
        "hint": "Score (query, passage) and sort.",
        "solution": '''# Install: No external packages required.
candidates = [
    {"id": "eng-token", "text": "tokens expire"},
    {"id": "eng-e403", "text": "E403 permission failure"},
]

def rerank(query, docs):
    def score(doc):
        return sum(token in doc["text"].lower() for token in query.lower().split())
    return sorted(docs, key=lambda doc: (-score(doc), doc["id"]))

print([doc["id"] for doc in rerank("E403", candidates)])
''',
        "explanation": "A reranker reorders candidates. It cannot recover a document that first-stage retrieval missed.",
        "complexity": "O(c) scoring for c candidates, plus sort.",
        "mistakes": "Reranking the whole corpus on every query without a candidate cap.",
        "followups": "Why retrieve k=20 and rerank to n=4?",
        "related": ["rerank-multiquery-hyde"],
        "lesson": "/advanced-rag/retrieval#ch-10",
    },
    {
        "id": "challenge-conditional-graph",
        "title": "Create a conditional LangGraph workflow",
        "prompt": "Route short questions to a sparse node and longer questions to a dense node.",
        "io": "Input 'E403' should take the short path.",
        "hint": "Use add_conditional_edges or a node that writes a route key.",
        "solution": '''# Install:
# python -m pip install langgraph
from typing import TypedDict
from langgraph.graph import END, START, StateGraph

class State(TypedDict):
    question: str
    route: str
    evidence: str

def choose(state: State) -> str:
    if len(state["question"]) < 8:
        return "sparse"
    return "dense"

def sparse_node(state: State) -> dict:
    return {"route": "sparse", "evidence": "BM25 hit for " + state["question"]}

def dense_node(state: State) -> dict:
    return {"route": "dense", "evidence": "embedding hit for " + state["question"]}

builder = StateGraph(State)
builder.add_node("sparse", sparse_node)
builder.add_node("dense", dense_node)
builder.add_conditional_edges(START, choose, {"sparse": "sparse", "dense": "dense"})
builder.add_edge("sparse", END)
builder.add_edge("dense", END)
print(builder.compile().invoke({"question": "E403", "route": "", "evidence": ""}))
''',
        "explanation": "The route is state, so later nodes and tests can inspect it.",
        "complexity": "O(1) for this teaching router.",
        "mistakes": "Hiding the route in a local variable that never enters state.",
        "followups": "How would you add a SQL path?",
        "related": ["langgraph-routing-reducers"],
        "lesson": "/langgraph/workflows#ch-35",
    },
    {
        "id": "challenge-reducer",
        "title": "Implement a reducer",
        "prompt": "Show that two updates to a list key concatenate when the reducer is operator.add.",
        "io": "['a'] reduced with ['b'] -> ['a', 'b']",
        "hint": "A reducer is just a function (old, new) -> combined.",
        "solution": '''# Install: No external packages required.
import operator
print(operator.add(["a"], ["b"]))
# Expected: ['a', 'b']
''',
        "explanation": "LangGraph uses the reducer when multiple writes hit the same key.",
        "complexity": "O(n)",
        "mistakes": "Expecting the second write to overwrite a reduced list.",
        "followups": "When would you write a custom merge-by-id reducer?",
        "related": ["python-annotated-literal"],
        "lesson": "/langgraph/foundations#ch-32",
    },
    {
        "id": "challenge-tool-agent",
        "title": "Build a tool-calling agent",
        "prompt": "Execute an allowlisted multiply tool from a proposed tool call and return a ToolMessage.",
        "io": "6 * 7 -> 42",
        "hint": "Do not execute unknown tool names.",
        "solution": ENTRIES[[e["id"] for e in ENTRIES].index("tool-loop")]["code"],
        "explanation": "The model proposes; the runtime checks the allowlist and executes.",
        "complexity": "O(1) for one call.",
        "mistakes": "Executing arbitrary tool names.",
        "followups": "Where do you add human approval?",
        "related": ["tool-loop"],
        "lesson": "/tool-calling",
    },
    {
        "id": "challenge-approval",
        "title": "Add human approval",
        "prompt": "Pause before a side-effecting action and continue only if the reviewer approves.",
        "io": "approved=False -> blocked; approved=True -> executed",
        "hint": "Keep the pending action in state.",
        "solution": '''# Install: No external packages required.
def run(action, approved):
    if action == "send_email" and not approved:
        return "blocked pending approval"
    return f"executed {action}"

print(run("send_email", False))
print(run("send_email", True))
''',
        "explanation": "Approval is a control-flow boundary, not a polite prompt sentence.",
        "complexity": "O(1)",
        "mistakes": "Asking the model to self-approve.",
        "followups": "How does LangGraph interrupt/resume implement this?",
        "related": ["langgraph-send-command"],
        "lesson": "/langgraph/persistence#ch-41",
    },
    {
        "id": "challenge-metrics",
        "title": "Write retrieval evaluation metrics",
        "prompt": "Implement hit, precision, recall and reciprocal rank at k=3.",
        "io": "gold {A,C}, ranked [B,A,D] -> hit 1, precision 1/3, recall 1/2, rr 1/2",
        "hint": "Use 1-based ranks and denominator k for precision.",
        "solution": ENTRIES[[e["id"] for e in ENTRIES].index("retrieval-metrics")]["code"],
        "explanation": "State the denominators. They change the number.",
        "complexity": "O(k)",
        "mistakes": "0-based ranks; empty gold without a separate policy.",
        "followups": "How does nDCG use graded relevance?",
        "related": ["retrieval-metrics"],
        "lesson": "/llm-evals",
    },
    {
        "id": "challenge-harness",
        "title": "Build an LLM evaluation harness",
        "prompt": "Run a list of cases through a fake target and aggregate mean recall.",
        "io": "Two cases with recalls 1 and 0 -> mean 0.5",
        "hint": "Keep the target, metric and aggregator separate.",
        "solution": '''# Install: No external packages required.
cases = [
    {"gold": {"hr-26"}, "ranked": ["hr-26"]},
    {"gold": {"hr-26"}, "ranked": ["hr-us"]},
]

def recall(gold, ranked):
    return len(gold & set(ranked)) / len(gold)

scores = [recall(case["gold"], case["ranked"]) for case in cases]
print(sum(scores) / len(scores))
# Expected: 0.5
''',
        "explanation": "A harness is cases + target + metrics + aggregation.",
        "complexity": "O(number of cases)",
        "mistakes": "Changing gold labels after seeing outputs.",
        "followups": "How do you freeze a dataset version?",
        "related": ["classification-metrics"],
        "lesson": "/llm-evals",
    },
    {
        "id": "challenge-gate",
        "title": "Implement a regression release gate",
        "prompt": "Block on ACL failures or a recall drop; otherwise promote.",
        "io": "ACL failure -> BLOCK even if recall improved",
        "hint": "Order the checks. Safety first.",
        "solution": ENTRIES[[e["id"] for e in ENTRIES].index("safety-latency-cost-gates")]["code"],
        "explanation": "A gate is a decision procedure with precedence.",
        "complexity": "O(1)",
        "mistakes": "Averaging a safety failure into a quality score.",
        "followups": "When would you return REVIEW instead of BLOCK?",
        "related": ["safety-latency-cost-gates"],
        "lesson": "/llm-evals",
    },
]

REVISION = {
    "thirty": [
        "python-typeddict",
        "lcel-pipe",
        "bm25-sparse-retrieval",
        "stategraph-basic",
        "retrieval-metrics",
    ],
    "twoHour": [
        "challenge-minimal-rag",
        "challenge-conditional-graph",
        "challenge-tool-agent",
        "challenge-metrics",
    ],
    "mock": [
        "minimal-rag",
        "rag-variants",
        "safety-latency-cost-gates",
        "challenge-gate",
    ],
}


def main():
    from syntax_guide_dual import attach_all

    OUT.parent.mkdir(parents=True, exist_ok=True)
    ids = [item["id"] for item in ENTRIES] + [item["id"] for item in CHALLENGES]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate syntax-guide identifiers")
    attach_all(ENTRIES, CHALLENGES)
    payload = {
        "title": "Syntax Guide — AI Engineering Interview Handbook",
        "path": "/syntax-guide",
        "categories": CATEGORIES,
        "entries": ENTRIES,
        "challenges": CHALLENGES,
        "revision": REVISION,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {OUT} entries={len(ENTRIES)} challenges={len(CHALLENGES)}")


if __name__ == "__main__":
    main()
