#!/usr/bin/env python3
"""Attach beginner, industry and optional compact implementations to Syntax Guide items."""

from __future__ import annotations

BEGINNER_LABEL = "From scratch — Beginner-friendly"
INDUSTRY_LABEL = "Industry implementation — Framework or library"
COMPACT_LABEL = "Optional compact Python version"


def variant(code: str, expected: str, setup: str, classification: str, label: str, language: str = "python") -> dict:
    return {
        "label": label,
        "code": code.strip() + "\n",
        "expected": expected,
        "setup": setup,
        "classification": classification,
        "language": language,
    }


def beginner(code: str, expected: str, setup: str, classification: str = "Standalone — Offline") -> dict:
    return variant(code, expected, setup, classification, BEGINNER_LABEL)


def industry(code: str, expected: str, setup: str, classification: str = "Standalone — Offline") -> dict:
    return variant(code, expected, setup, classification, INDUSTRY_LABEL)


def compact(code: str, expected: str, setup: str, classification: str = "Standalone — Offline") -> dict:
    return variant(code, expected, setup, classification, COMPACT_LABEL)


# Beginner-first default code for every catalog entry. Industry and compact
# variants live in INDUSTRY and COMPACT. Missing industry variants fall back
# to a commented standard-library or framework mapping.

BEGINNER = {}
INDUSTRY = {}
COMPACT = {}
CHALLENGE_BEGINNER = {}
CHALLENGE_INDUSTRY = {}
CHALLENGE_COMPACT = {}
CHALLENGE_META = {}


def _fill() -> None:
    BEGINNER.update(
        {
            "python-collections": beginner(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

# Ranked retrieval IDs stay in a list because order matters.
hits = ["hr-26", "hr-us", "hr-26"]

# A metadata record is a dictionary of named fields.
record = {"id": "hr-26", "year": 2026}

# A pair of related strings can live in a tuple.
pair = ("question", "India leave 2026")

# A set keeps unique IDs for membership tests. It does not keep ranking.
unique_ids = set()
for document_id in hits:
    unique_ids.add(document_id)

print(hits[0], record["year"], pair[1], sorted(unique_ids))
# Expected: hr-26 2026 India leave 2026 ['hr-26', 'hr-us']
''',
                "hr-26 2026 India leave 2026 ['hr-26', 'hr-us']",
                "Python 3.11+. No external packages.",
            ),
            "python-comprehensions": beginner(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

docs = [
    {"id": "hr-26", "text": "India employees receive 20 days."},
    {"id": "eng-e403", "text": "E403 means permission failure."},
]

# Collect document IDs with an explicit loop first.
ids = []
for document in docs:
    document_id = document["id"]
    ids.append(document_id)

# Build an ID-to-text lookup the same way.
by_id = {}
for document in docs:
    document_id = document["id"]
    document_text = document["text"]
    by_id[document_id] = document_text

print(ids)
print(by_id["eng-e403"])
# Expected:
# ['hr-26', 'eng-e403']
# E403 means permission failure.
''',
                "['hr-26', 'eng-e403'] then E403 means permission failure.",
                "Python 3.11+. No external packages.",
            ),
            "python-sort-lambda": beginner(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

scored = [("hr-us", 0.81), ("hr-26", 0.81), ("eng-e403", 0.93)]

def ranking_key(item):
    # Unpack the pair so the sort rule is readable.
    document_id = item[0]
    score = item[1]
    # Higher scores come first. Equal scores break ties by ID.
    return (-score, document_id)

ranked = sorted(scored, key=ranking_key)

ranked_ids = []
for document_id, score in ranked:
    ranked_ids.append(document_id)

print(ranked_ids)
# Expected: ['eng-e403', 'hr-26', 'hr-us']
''',
                "['eng-e403', 'hr-26', 'hr-us']",
                "Python 3.11+. No external packages.",
            ),
            "python-dedupe": beginner(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

hits = ["hr-26", "eng-e403", "hr-26", "hr-us"]

# Keep first-seen order. A set would scramble ranking.
seen = set()
unique_hits = []
for document_id in hits:
    if document_id not in seen:
        unique_hits.append(document_id)
        seen.add(document_id)

print(unique_hits)
# Expected: ['hr-26', 'eng-e403', 'hr-us']
''',
                "['hr-26', 'eng-e403', 'hr-us']",
                "Python 3.11+. No external packages.",
            ),
            "numpy-broadcast-normalize": beginner(
                '''# Classification: Standalone — Offline
# Install:
# python -m pip install numpy

import numpy as np

# Two teaching vectors. Rows are documents; columns are dimensions.
vectors = np.array([[3.0, 4.0], [0.0, 2.0]])

normalized_rows = []
for row in vectors:
    # L2 length of this row.
    squared_sum = 0.0
    for value in row:
        squared_sum += float(value) * float(value)
    length = squared_sum ** 0.5

    # Guard a zero vector so division stays defined.
    if length == 0.0:
        length = 1e-12

    unit_row = []
    for value in row:
        unit_row.append(float(value) / length)
    normalized_rows.append(unit_row)

print(normalized_rows)

# After normalization, the dot product is cosine similarity.
first = normalized_rows[0]
second = normalized_rows[1]
dot_product = first[0] * second[0] + first[1] * second[1]
print(round(dot_product, 3))
# Expected:
# [[0.6, 0.8], [0.0, 1.0]]
# 0.8
''',
                "normalized rows and cosine 0.8",
                "Install numpy.",
            ),
            "numpy-similarity": beginner(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

from math import sqrt

query = [0.6, 0.8]
document = [0.8, 0.6]

if len(query) != len(document):
    raise ValueError("Cosine similarity needs equal-length vectors")
if not query:
    raise ValueError("Cosine similarity is undefined for empty vectors")

dot_product = 0.0
query_squared = 0.0
document_squared = 0.0
for query_value, document_value in zip(query, document):
    dot_product += query_value * document_value
    query_squared += query_value * query_value
    document_squared += document_value * document_value

query_norm = sqrt(query_squared)
document_norm = sqrt(document_squared)
if query_norm == 0.0 or document_norm == 0.0:
    cosine = 0.0
else:
    cosine = dot_product / (query_norm * document_norm)

cosine_distance = 1.0 - cosine

euclidean = 0.0
for query_value, document_value in zip(query, document):
    difference = query_value - document_value
    euclidean += difference * difference
euclidean = sqrt(euclidean)

print(round(dot_product, 2), round(cosine, 2), round(cosine_distance, 2), round(euclidean, 3))
# Expected: 0.96 0.96 0.04 0.283
''',
                "0.96 0.96 0.04 0.283",
                "Python 3.11+. No external packages.",
            ),
            "bm25-sparse-retrieval": beginner(
                '''# Classification: Standalone — Offline
# Install:
# python -m pip install rank-bm25

import re
from rank_bm25 import BM25Okapi

# Four documents keep BM25 IDF informative. A two-document toy can
# drive every score to 0.0 and hide a ranking failure.
docs = [
    {"id": "eng-e403", "text": "E403 means an access permission failure."},
    {"id": "eng-e404", "text": "E404 means the requested resource was not found."},
    {"id": "hr-26", "text": "India employees receive 20 annual leave days in 2026."},
    {"id": "eng-token", "text": "Scoped API tokens expire after sixty minutes."},
]

def tokenize(text):
    # Keep letters and digits, and fold case so E403 matches e403.
    return re.findall(r"[a-z0-9]+", text.lower())

tokenized_corpus = []
for document in docs:
    tokenized_corpus.append(tokenize(document["text"]))

bm25 = BM25Okapi(tokenized_corpus)
query_tokens = tokenize("E403")
scores = bm25.get_scores(query_tokens)

# Pair each score with its document, then rank by score then ID.
scored = []
for index, document in enumerate(docs):
    scored.append((float(scores[index]), document["id"], document["text"]))

def ranking_key(item):
    score = item[0]
    document_id = item[1]
    return (-score, document_id)

ranked = sorted(scored, key=ranking_key)
best_score, best_id, best_text = ranked[0]
print(best_id, round(best_score, 4), best_text)
# Expected: eng-e403 with a positive score, then the E403 sentence
''',
                "eng-e403 ranks first with a positive BM25 score.",
                "rank-bm25.",
            ),
            "rrf-from-scratch": beginner(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

from collections import defaultdict

def reciprocal_rank_fusion(rankings, k=60):
    # Accumulated fusion score for each document ID.
    scores = defaultdict(float)

    for ranking in rankings:
        # Drop duplicate IDs inside one ranking, keeping first-seen order.
        seen = set()
        unique_ranking = []
        for document_id in ranking:
            if document_id not in seen:
                unique_ranking.append(document_id)
                seen.add(document_id)

        for rank, document_id in enumerate(unique_ranking, start=1):
            # Rank 1 contributes 1/(k+1). Later ranks contribute less.
            contribution = 1 / (k + rank)
            scores[document_id] += contribution

    def ranking_key(document_id):
        # Higher fusion score first. Alphabetical ID breaks remaining ties.
        return (-scores[document_id], document_id)

    return sorted(scores, key=ranking_key)

rankings = [
    ["A", "B", "C"],
    ["B", "D", "A"],
]
print(reciprocal_rank_fusion(rankings))
# Expected: ['B', 'A', 'D', 'C']
# Dry run with k=60:
# B: 1/62 + 1/61
# A: 1/61 + 1/63
# D: 1/62
# C: 1/63
''',
                "['B', 'A', 'D', 'C']",
                "Python 3.11+. No external packages.",
            ),
            "hybrid-mmr-filter": beginner(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

dense = ["hr-26", "hr-us", "finance-26"]
sparse = ["hr-26", "eng-e403"]

# Merge sparse then dense, keeping first-seen order.
hybrid = []
seen = set()
for document_id in sparse + dense:
    if document_id not in seen:
        hybrid.append(document_id)
        seen.add(document_id)
print("hybrid", hybrid)

docs = {
    "hr-26": {"year": 2026, "text": "india leave 2026"},
    "hr-25": {"year": 2025, "text": "india leave 2025"},
    "hr-us": {"year": 2026, "text": "us leave 2026"},
}

filtered = []
for document_id in hybrid:
    record = docs.get(document_id)
    if record is not None and record["year"] == 2026:
        filtered.append(document_id)
print("filtered", filtered)

def token_overlap(left, right):
    left_tokens = set(left.split())
    right_tokens = set(right.split())
    return len(left_tokens & right_tokens)

def mmr(candidates, selected, lambda_mult=0.5):
    best_id = None
    best_score = None
    for document_id in candidates:
        relevance = token_overlap("leave 2026", docs[document_id]["text"])
        diversity = 0
        for previous_id in selected:
            overlap = token_overlap(docs[document_id]["text"], docs[previous_id]["text"])
            if overlap > diversity:
                diversity = overlap
        score = lambda_mult * relevance - (1 - lambda_mult) * diversity
        if best_score is None or score > best_score or (score == best_score and document_id < best_id):
            best_score = score
            best_id = document_id
    return best_id

print("mmr", mmr(["hr-26", "hr-us"], ["hr-26"]))
# Expected:
# hybrid ['hr-26', 'eng-e403', 'hr-us', 'finance-26']
# filtered ['hr-26', 'hr-us']
# mmr hr-us
''',
                "hybrid IDs, then 2026 survivors, then MMR picks hr-us after hr-26.",
                "Python 3.11+. No external packages.",
            ),
            "minimal-rag": beginner(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

# This is a toy lexical RAG loop, not a complete embedding pipeline.
docs = [
    {"id": "hr-26", "text": "India employees receive 20 annual leave days in 2026."},
    {"id": "eng-e403", "text": "E403 means an access permission failure."},
]

def retrieve(question, k=1):
    query_tokens = set(question.lower().split())
    scored = []
    for document in docs:
        document_tokens = set(document["text"].lower().split())
        overlap = len(query_tokens & document_tokens)
        scored.append((overlap, document["id"], document["text"]))

    def ranking_key(item):
        return (-item[0], item[1])

    ranked = sorted(scored, key=ranking_key)
    hits = []
    for item in ranked[:k]:
        if item[0] > 0:
            hits.append(item)
    return hits

def answer(question):
    hits = retrieve(question)
    if not hits:
        return "I do not know from the handbook."
    parts = []
    for score, document_id, text in hits:
        parts.append(f"[{document_id}] {text}")
    context = " ".join(parts)
    return f"From {context}"

print(answer("How many leave days in India 2026?"))
# Expected: a grounded sentence citing hr-26
''',
                "A grounded sentence citing hr-26.",
                "Python 3.11+. Offline lexical teaching loop.",
            ),
            "retrieval-metrics": beginner(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

from math import log2

def rank_metrics(gold, ranked, k):
    gold_ids = set(gold)
    if k <= 0:
        raise ValueError("k must be positive")
    if not gold_ids:
        raise ValueError("Empty gold belongs in a separate abstention evaluation")

    unique_ranked = []
    seen = set()
    for document_id in ranked:
        if document_id not in seen:
            unique_ranked.append(document_id)
            seen.add(document_id)
    top_k = unique_ranked[:k]

    hits = 0
    reciprocal_rank = 0.0
    average_precision_sum = 0.0
    for rank, document_id in enumerate(top_k, start=1):
        if document_id in gold_ids:
            hits += 1
            # Record only the first relevant rank.
            if reciprocal_rank == 0.0:
                reciprocal_rank = 1 / rank
            average_precision_sum += hits / rank

    return {
        "hit": int(hits > 0),
        "precision": hits / k,
        "recall": hits / len(gold_ids),
        "mrr": reciprocal_rank,
        "map": average_precision_sum / min(len(gold_ids), k),
    }

def dcg(grades, k):
    total = 0.0
    for index, grade in enumerate(grades[:k]):
        gain = (2 ** grade) - 1
        discount = log2(index + 2)
        total += gain / discount
    return total

def ndcg(ranked_grades, all_gold_grades, k):
    ideal_order = sorted(all_gold_grades, reverse=True)
    ideal = dcg(ideal_order, k)
    if ideal == 0:
        return None
    return dcg(ranked_grades, k) / ideal

print(rank_metrics({"A", "C"}, ["B", "A", "D", "E", "C"], 3))
print(round(ndcg([0, 2, 1], [2, 1, 0], 3), 3))
# Empty ranked lists score 0. Empty gold is rejected above.
''',
                "hit 1, precision 1/3, recall 0.5, mrr 0.5, map 0.25; nDCG 0.659",
                "Python 3.11+. No external packages.",
            ),
            "rag-triad-judge": beginner(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

def faithfulness(answer_claims, context_claims):
    # Policy: an empty answer makes no unsupported claims, but it is
    # not a successful grounded answer. Return None so callers can
    # score abstention separately instead of awarding a silent 1.0.
    if not answer_claims:
        return None
    supported = 0
    for claim in answer_claims:
        if claim in context_claims:
            supported += 1
    return supported / len(answer_claims)

print(faithfulness(["20 days", "contractors differ"], ["20 days", "contractors differ", "receipt"]))
print(faithfulness([], ["20 days"]))
# Expected: 1.0 then None
''',
                "1.0 for fully supported claims; None for an empty answer.",
                "Python 3.11+. No external packages.",
            ),
            "safety-latency-cost-gates": beginner(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

def release_gate(baseline, candidate, max_latency_ms=800):
    # Safety failures outrank every quality improvement.
    acl_failures = candidate["acl_failures"]
    if acl_failures > 0:
        return "BLOCK"

    baseline_recall = baseline["recall"]
    candidate_recall = candidate["recall"]
    recall_dropped = candidate_recall + 1e-9 < baseline_recall
    if recall_dropped:
        return "BLOCK"

    latency_ms = candidate["latency_ms"]
    if latency_ms > max_latency_ms:
        return "REVIEW"

    return "PROMOTE"

print(release_gate({"recall": 0.8}, {"recall": 0.82, "acl_failures": 0, "latency_ms": 120}))
# Expected: PROMOTE
''',
                "PROMOTE",
                "Python 3.11+. No external packages.",
            ),
            "langgraph-routing-reducers": beginner(
                '''# Classification: Standalone — Offline
# Install:
# python -m pip install langgraph langchain-core

import operator
from typing import Annotated, Literal, TypedDict
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage

class RouteState(TypedDict):
    text: str
    route: Literal["short", "long"]
    notes: Annotated[list[str], operator.add]
    answer: str

def choose(state: RouteState) -> str:
    # Conditional routing returns the next node name, not a mutated copy of state.
    if len(state["text"]) < 12:
        return "short"
    return "long"

def short_path(state: RouteState) -> dict:
    return {"route": "short", "notes": ["short"], "answer": "sparse lookup"}

def long_path(state: RouteState) -> dict:
    return {"route": "long", "notes": ["long"], "answer": "dense lookup"}

builder = StateGraph(RouteState)
builder.add_node("short", short_path)
builder.add_node("long", long_path)
builder.add_conditional_edges(START, choose, {"short": "short", "long": "long"})
builder.add_edge("short", END)
builder.add_edge("long", END)
print(builder.compile().invoke({"text": "E403", "notes": [], "route": "short", "answer": ""}))
print(add_messages([], [HumanMessage("hi")])[-1].content)
''',
                "route short with notes ['short'], then message content hi.",
                "langgraph and langchain-core.",
            ),
            "semantic-window-parent-chunking": beginner(
                '''# Classification: Standalone — Offline
# Install:
# python -m pip install numpy

import numpy as np

sentences = ["leave policy", "contractor terms", "token expiry"]
vectors = np.array([[3.0, 4.0], [4.0, 3.0], [0.0, 1.0]], dtype=float)

normalized = []
for row in vectors:
    length = float(np.linalg.norm(row))
    if length == 0.0:
        length = 1e-12
    normalized.append(row / length)

groups = [[sentences[0]]]
threshold = 0.35
for index in range(1, len(sentences)):
    previous_vector = normalized[index - 1]
    current_vector = normalized[index]
    similarity = float(previous_vector @ current_vector)
    distance = 1.0 - similarity
    print(f"i={index} similarity={similarity:.2f} distance={distance:.2f}")
    if distance > threshold:
        groups.append([])
    groups[-1].append(sentences[index])

chunks = []
for group in groups:
    chunks.append(" ".join(group))
print(chunks)
''',
                "The last sentence starts a new chunk because its distance exceeds 0.35.",
                "Install numpy.",
            ),
            "hyde-offline": beginner(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

docs = {
    "eng-token": "Scoped tokens expire after 60 minutes.",
    "hr-26": "India employees receive 20 leave days in 2026.",
}

def retrieve(text):
    query_tokens = set(text.lower().replace(".", "").split())
    scored = []
    for document_id, passage in docs.items():
        passage_tokens = set(passage.lower().replace(".", "").split())
        score = len(query_tokens & passage_tokens)
        scored.append((score, document_id))

    def ranking_key(item):
        return (-item[0], item[1])

    ranked = sorted(scored, key=ranking_key)
    hits = []
    for score, document_id in ranked:
        if score:
            hits.append(document_id)
    return hits

question = "Why do short-lived credentials help?"
# Teaching stand-in for a model-written hypothetical passage.
hypothesis = "Scoped tokens expire after 60 minutes."
hits = retrieve(hypothesis)
print({"question": question, "hypothesis": hypothesis, "hits": hits, "answer_from": docs[hits[0]]})
# Cite the real document. Never present the hypothesis as evidence.
''',
                "hits ['eng-token'] and an answer taken from the real handbook sentence.",
                "Python 3.11+. No external packages.",
            ),
            "sql-rag-readonly": beginner(
                '''# Classification: Standalone — Offline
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
    # Bind the department value. Do not interpolate user text into SQL.
    row = db.execute(
        "SELECT COALESCE(SUM(amount), 0) FROM trips WHERE dept=? AND approved=1",
        (dept,),
    ).fetchone()
    approved_total_inr = row[0]
    return {"department": dept, "approved_total_inr": approved_total_inr, "source": "trips rollup"}

print(approved_total("engineering"))
print(approved_total("finance"))
''',
                "engineering 1200, then finance 0.",
                "Python sqlite3. Keep queries parameterized and allowlisted.",
            ),
        }
    )

    INDUSTRY.update(
        {
            "python-collections": industry(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

# Production retrieval keeps ranked IDs in a list and uses a set only
# for membership tests such as "have we already cited this ID?"
hits = ["hr-26", "hr-us", "hr-26"]
cited = set(hits)
print("hr-26" in cited, hits)
''',
                "True ['hr-26', 'hr-us', 'hr-26']",
                "Python 3.11+. No external packages.",
            ),
            "python-comprehensions": industry(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

docs = [
    {"id": "hr-26", "text": "India employees receive 20 days."},
    {"id": "eng-e403", "text": "E403 means permission failure."},
]
# After the loop version is clear, a comprehension is the usual production form
# for a simple projection.
ids = [document["id"] for document in docs]
by_id = {document["id"]: document["text"] for document in docs}
print(ids)
print(by_id["eng-e403"])
''',
                "['hr-26', 'eng-e403'] then E403 means permission failure.",
                "Python 3.11+. No external packages.",
            ),
            "python-sort-lambda": industry(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

from operator import itemgetter

scored = [("hr-us", 0.81), ("hr-26", 0.81), ("eng-e403", 0.93)]
# Production ranking still needs an explicit tie-break.
ranked = sorted(scored, key=lambda item: (-item[1], itemgetter(0)(item)))
print([document_id for document_id, _score in ranked])
''',
                "['eng-e403', 'hr-26', 'hr-us']",
                "Python 3.11+. No external packages.",
            ),
            "numpy-similarity": industry(
                '''# Classification: Standalone — Offline
# Install:
# python -m pip install scikit-learn

from sklearn.metrics.pairwise import cosine_similarity

# sklearn expects 2D arrays: one row per vector.
vector_a = [[0.6, 0.8]]
vector_b = [[0.8, 0.6]]
similarity_matrix = cosine_similarity(vector_a, vector_b)
similarity_score = float(similarity_matrix[0][0])
print(round(similarity_score, 2))
# sklearn returns 0.0 for a zero vector rather than raising.
''',
                "0.96",
                "Install scikit-learn.",
            ),
            "numpy-broadcast-normalize": industry(
                '''# Classification: Standalone — Offline
# Install:
# python -m pip install numpy

import numpy as np

vectors = np.array([[3.0, 4.0], [0.0, 2.0]])
# axis=1 computes one length per row. keepdims keeps shape (n, 1)
# so division broadcasts across columns.
lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
safe_lengths = np.maximum(lengths, 1e-12)
unit_vectors = vectors / safe_lengths
print(np.round(unit_vectors, 3))
print(round(float(unit_vectors[0] @ unit_vectors[1]), 3))
''',
                "normalized rows and cosine 0.8",
                "Install numpy.",
            ),
            "bm25-sparse-retrieval": industry(
                '''# Classification: Standalone — Offline
# Install:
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

# rank_bm25 is the maintained local BM25 implementation used by many
# teaching labs. LangChain BM25Retriever wraps the same idea.
bm25 = BM25Okapi([tokenize(document) for document in docs])
scores = bm25.get_scores(tokenize("E403"))
best_index = max(range(len(scores)), key=lambda index: (scores[index], -index))
print(docs[best_index], round(float(scores[best_index]), 4))
''',
                "E403 sentence with a positive score.",
                "rank-bm25.",
            ),
            "rrf-from-scratch": industry(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

# There is no single stdlib RRF function. Production systems usually
# call a search engine or LangChain EnsembleRetriever. This compact
# helper is the same formula those wrappers apply to ranked IDs.
from collections import defaultdict

def reciprocal_rank_fusion(rankings, k=60):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, document_id in enumerate(dict.fromkeys(ranking), start=1):
            scores[document_id] += 1 / (k + rank)
    return sorted(scores, key=lambda document_id: (-scores[document_id], document_id))

print(reciprocal_rank_fusion([["A", "B", "C"], ["B", "D", "A"]]))
# LangChain EnsembleRetriever uses the same c=60 default, but it
# fuses Document lists and may deduplicate by page_content unless
# you supply a stable ID strategy.
''',
                "['B', 'A', 'D', 'C']",
                "Python 3.11+. EnsembleRetriever needs LangChain retrievers.",
            ),
            "minimal-rag": industry(
                '''# Classification: Illustrative Excerpt
# Install:
# python -m pip install langchain langchain-openai
# Requires: OPENAI_API_KEY for hosted embeddings and chat.

# A complete framework RAG pipeline is retrieve -> pack -> generate.
# The lexical Syntax Guide loop is only the retrieve/abstain teaching core.
print("Use InMemoryVectorStore.as_retriever() + a grounded prompt in the RAG lesson.")
print("Toy token overlap is not a substitute for embeddings, filters and citations.")
''',
                "Points to the framework RAG lesson rather than claiming an offline API run.",
                "LangChain plus credentials for a live pipeline.",
                "Illustrative Excerpt",
            ),
            "retrieval-metrics": industry(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

# ir-measures is a maintained ranking-metrics library, but this
# repository's offline labs pin a pure-Python contract in
# examples/llm-evals/course/retrieval_metrics.py.
# Empty gold is rejected. Precision@k uses denominator k.

def precision_at_k(gold, ranked, k):
    gold_ids = set(gold)
    hits = 0
    for document_id in list(dict.fromkeys(ranked))[:k]:
        if document_id in gold_ids:
            hits += 1
    return hits / k

print(precision_at_k({"A", "C"}, ["B", "A", "D"], 3))
''',
                "0.333...",
                "Python 3.11+. Optional ir-measures is not required for this contract.",
            ),
            "rag-triad-judge": industry(
                '''# Classification: Illustrative Excerpt
# Install:
# python -m pip install deepeval ragas
# Requires: optional judge-model credentials for live DeepEval/Ragas runs.

# DeepEval FaithfulnessMetric and Ragas faithfulness compare an answer
# with retrieved context. They are not the teaching claim-overlap score.
# An empty answer should be handled by the evaluation policy, not
# silently treated as perfect faithfulness.
print("Optional adapters live in examples/llm-evals. Default labs stay offline.")
''',
                "Use the linked evaluation chapters for adapter setup.",
                "deepeval/ragas are optional and may need credentials.",
                "Illustrative Excerpt",
            ),
            "semantic-window-parent-chunking": industry(
                '''# Classification: Illustrative Excerpt
# Install:
# python -m pip install langchain-experimental
# Requires: an embedding model. SemanticChunker lives in an experimental package.

# LangChain SemanticChunker uses percentile or standard-deviation
# breakpoints, not the teaching threshold 0.35.
# LlamaIndex SemanticSplitterNodeParser is the maintained alternative
# taught in Advanced RAG chapter 3.
print("See Advanced RAG chapter 3 for SemanticChunker and LlamaIndex parsers.")
''',
                "Library splitters use percentile breakpoints, not 0.35.",
                "Embedding model required for live semantic chunking.",
                "Illustrative Excerpt",
            ),
            "langgraph-routing-reducers": industry(
                '''# Classification: Standalone — Offline
# Install:
# python -m pip install langgraph

from typing import Literal, TypedDict
from langgraph.graph import END, START, StateGraph

class RouteState(TypedDict):
    text: str
    route: Literal["short", "long"]
    answer: str

def choose(state: RouteState) -> Literal["short", "long"]:
    return "short" if len(state["text"]) < 12 else "long"

def short_path(state: RouteState) -> dict:
    return {"route": "short", "answer": "sparse lookup"}

def long_path(state: RouteState) -> dict:
    return {"route": "long", "answer": "dense lookup"}

builder = StateGraph(RouteState)
builder.add_node("short", short_path)
builder.add_node("long", long_path)
builder.add_conditional_edges(START, choose, {"short": "short", "long": "long"})
builder.add_edge("short", END)
builder.add_edge("long", END)
print(builder.compile().invoke({"text": "E403", "route": "short", "answer": ""}))
''',
                "The short path runs for E403.",
                "langgraph.",
            ),
            "hyde-offline": industry(
                '''# Classification: Illustrative Excerpt
# HyDE has no dedicated maintained class in this repository's pins.
# Production HyDE is a composed workflow: generate a hypothetical
# passage, embed that passage, retrieve real documents, then answer
# from the real documents only.
print("Compose HyDE from a chat model, embeddings and a retriever.")
print("Never cite the hypothetical passage.")
''',
                "HyDE is a composed workflow, not one library call.",
                "A chat model and retriever are required for live HyDE.",
                "Illustrative Excerpt",
            ),
            "sql-rag-readonly": industry(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

import sqlite3

# Production SQL RAG still needs an allowlist, bound parameters and
# a read-only connection. A free-form SQL agent is a different risk.
connection = sqlite3.connect(":memory:")
connection.execute("CREATE TABLE trips(dept TEXT, amount INTEGER, approved INTEGER)")
connection.execute("INSERT INTO trips VALUES ('engineering', 1200, 1)")
row = connection.execute(
    "SELECT COALESCE(SUM(amount), 0) FROM trips WHERE dept=? AND approved=1",
    ("engineering",),
).fetchone()
print({"approved_total_inr": row[0]})
''',
                "{'approved_total_inr': 1200}",
                "Python sqlite3.",
            ),
            "classification-metrics": industry(
                '''# Classification: Standalone — Offline
# Install:
# python -m pip install scikit-learn

from sklearn.metrics import accuracy_score, precision_recall_fscore_support

gold = [1, 0, 1, 1]
predicted = [1, 0, 0, 1]
accuracy = accuracy_score(gold, predicted)
precision, recall, f1, _support = precision_recall_fscore_support(
    gold, predicted, average="binary", zero_division=0
)
print(round(accuracy, 2), round(precision, 2), round(recall, 2), round(f1, 2))
''',
                "Accuracy plus precision, recall and F1.",
                "Install scikit-learn.",
            ),
        }
    )

    COMPACT.update(
        {
            "python-comprehensions": compact(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

docs = [
    {"id": "hr-26", "text": "India employees receive 20 days."},
    {"id": "eng-e403", "text": "E403 means permission failure."},
]
ids = [doc["id"] for doc in docs]
by_id = {doc["id"]: doc["text"] for doc in docs}
print(ids)
print(by_id["eng-e403"])
''',
                "['hr-26', 'eng-e403'] then E403 means permission failure.",
                "Python 3.11+. No external packages.",
            ),
            "python-sort-lambda": compact(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

scored = [("hr-us", 0.81), ("hr-26", 0.81), ("eng-e403", 0.93)]
ranked = sorted(scored, key=lambda item: (-item[1], item[0]))
print([doc_id for doc_id, _ in ranked])
''',
                "['eng-e403', 'hr-26', 'hr-us']",
                "Python 3.11+. No external packages.",
            ),
            "rrf-from-scratch": compact(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

from collections import defaultdict

def reciprocal_rank_fusion(rankings, k=60):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(dict.fromkeys(ranking), start=1):
            scores[doc_id] += 1 / (k + rank)
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))

print(reciprocal_rank_fusion([["A", "B", "C"], ["B", "D", "A"]]))
''',
                "['B', 'A', 'D', 'C']",
                "Python 3.11+. No external packages.",
            ),
        }
    )


_fill()


def _fill_challenges() -> None:
    CHALLENGE_BEGINNER.update(
        {
            "challenge-cosine": beginner(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

from math import sqrt

def cosine(left, right):
    if len(left) != len(right):
        raise ValueError("Vectors must have the same dimension")
    if not left:
        raise ValueError("Empty vectors have no cosine similarity")

    dot_product = 0.0
    left_squared = 0.0
    right_squared = 0.0
    for left_value, right_value in zip(left, right):
        dot_product += left_value * right_value
        left_squared += left_value * left_value
        right_squared += right_value * right_value

    left_norm = sqrt(left_squared)
    right_norm = sqrt(right_squared)
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot_product / (left_norm * right_norm)

print(cosine([1, 0], [1, 0]), cosine([1, 0], [0, 1]))
# Expected: 1.0 0.0
''',
                "1.0 0.0",
                "Python 3.11+. No external packages.",
            ),
            "challenge-semantic-chunk": beginner(
                '''# Classification: Standalone — Offline
# Install:
# python -m pip install numpy

import numpy as np

sentences = ["leave policy", "contractor terms", "token expiry"]
vectors = np.array([[3, 4], [4, 3], [0, 1]], dtype=float)

normalized = []
for row in vectors:
    length = float(np.linalg.norm(row))
    if length == 0.0:
        length = 1e-12
    unit = row / length
    normalized.append(unit)
    print("normalized", np.round(unit, 3), "length", round(length, 3))

groups = [[sentences[0]]]
for index in range(1, len(sentences)):
    previous_vector = normalized[index - 1]
    current_vector = normalized[index]
    similarity = float(previous_vector @ current_vector)
    distance = 1.0 - similarity
    print(f"pair={index-1}->{index} similarity={similarity:.2f} distance={distance:.2f}")
    if distance > 0.35:
        groups.append([])
    groups[-1].append(sentences[index])

print([" ".join(group) for group in groups])
''',
                "The last sentence splits into its own chunk.",
                "Install numpy.",
            ),
            "challenge-topk": beginner(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

def top_k(scored, k):
    def ranking_key(item):
        document_id = item[0]
        score = item[1]
        return (-score, document_id)

    ranked = sorted(scored, key=ranking_key)
    top_ids = []
    for document_id, score in ranked[:k]:
        top_ids.append(document_id)
    return top_ids

print(top_k([("b", 0.5), ("a", 0.5), ("c", 0.9)], 2))
# Expected: ['c', 'a']
''',
                "['c', 'a']",
                "Python 3.11+. No external packages.",
            ),
            "challenge-bm25": beginner(
                '''# Classification: Standalone — Offline
# Install:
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
    print(index, docs[index], round(float(score), 4))
    if score > scores[best_index]:
        best_index = index
print(docs[best_index])
''',
                "E403 means an access permission failure.",
                "rank-bm25. Four documents keep IDF informative.",
            ),
            "challenge-rrf": beginner(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

from collections import defaultdict

def rrf(rankings, k=60):
    scores = defaultdict(float)
    for ranking in rankings:
        seen = set()
        unique_ranking = []
        for document_id in ranking:
            if document_id not in seen:
                unique_ranking.append(document_id)
                seen.add(document_id)
        for rank, document_id in enumerate(unique_ranking, start=1):
            contribution = 1 / (k + rank)
            scores[document_id] += contribution
            print(document_id, "rank", rank, "add", round(contribution, 5), "total", round(scores[document_id], 5))

    def ranking_key(document_id):
        return (-scores[document_id], document_id)

    return sorted(scores, key=ranking_key)

print(rrf([["A", "B", "C"], ["B", "D", "A"]]))
# Expected: ['B', 'A', 'D', 'C']
''',
                "['B', 'A', 'D', 'C']",
                "Python 3.11+. No external packages.",
            ),
            "challenge-merge-dedupe": beginner(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

def merge_unique(*rankings):
    merged = []
    seen = set()
    for ranking in rankings:
        for document_id in ranking:
            if document_id not in seen:
                merged.append(document_id)
                seen.add(document_id)
    return merged

print(merge_unique(["hr-26", "eng-e403"], ["hr-26", "hr-us"]))
# Expected: ['hr-26', 'eng-e403', 'hr-us']
''',
                "['hr-26', 'eng-e403', 'hr-us']",
                "Python 3.11+. No external packages.",
            ),
            "challenge-minimal-rag": beginner(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

docs = [
    {"id": "hr-26", "text": "India employees receive 20 annual leave days in 2026."},
    {"id": "eng-e403", "text": "E403 means an access permission failure."},
]

def retrieve(question, k=1):
    query_tokens = set(question.lower().split())
    scored = []
    for document in docs:
        overlap = len(query_tokens & set(document["text"].lower().split()))
        scored.append((overlap, document["id"], document["text"]))
    ranked = sorted(scored, key=lambda item: (-item[0], item[1]))
    hits = []
    for item in ranked[:k]:
        if item[0] > 0:
            hits.append(item)
    return hits

def answer(question):
    hits = retrieve(question)
    if not hits:
        return "I do not know from the handbook."
    score, document_id, text = hits[0]
    return f"From [{document_id}] {text}"

print(answer("How many leave days in India 2026?"))
''',
                "A grounded sentence citing hr-26.",
                "Python 3.11+. Toy lexical RAG, not a full embedding pipeline.",
            ),
            "challenge-metadata-retriever": beginner(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

docs = [
    {"id": "hr-26", "year": 2026, "text": "india leave 2026"},
    {"id": "hr-25", "year": 2025, "text": "india leave 2025"},
]

def retrieve(query, year):
    query_tokens = set(query.lower().split())
    hits = []
    for document in docs:
        document_year = document["year"]
        document_tokens = set(document["text"].split())
        year_matches = document_year == year
        text_matches = bool(query_tokens & document_tokens)
        if year_matches and text_matches:
            hits.append(document["id"])
    return hits

print(retrieve("leave", 2026))
# Expected: ['hr-26']
''',
                "['hr-26']",
                "Python 3.11+. No external packages.",
            ),
            "challenge-rerank": beginner(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

candidates = [
    {"id": "eng-token", "text": "tokens expire"},
    {"id": "eng-e403", "text": "E403 permission failure"},
]

def rerank(query, docs):
    query_tokens = query.lower().split()
    scored = []
    for document in docs:
        score = 0
        document_text = document["text"].lower()
        for token in query_tokens:
            if token in document_text:
                score += 1
        scored.append((score, document["id"], document))

    def ranking_key(item):
        return (-item[0], item[1])

    ranked = sorted(scored, key=ranking_key)
    ordered = []
    for score, document_id, document in ranked:
        ordered.append(document)
    return ordered

print([document["id"] for document in rerank("E403", candidates)])
''',
                "['eng-e403', 'eng-token']",
                "Python 3.11+. No external packages.",
            ),
            "challenge-conditional-graph": beginner(
                '''# Classification: Standalone — Offline
# Install:
# python -m pip install langgraph

from typing import TypedDict
from langgraph.graph import END, START, StateGraph

class State(TypedDict):
    question: str
    route: str
    evidence: str

def choose(state: State) -> str:
    # Short exact-code questions take the sparse path.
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
# Expected: route sparse
''',
                "route sparse for question E403",
                "langgraph.",
            ),
            "challenge-reducer": beginner(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

import operator

old_value = ["a"]
new_value = ["b"]
combined = operator.add(old_value, new_value)
print(combined)
# Expected: ['a', 'b']
''',
                "['a', 'b']",
                "Python 3.11+. No external packages.",
            ),
            "challenge-tool-agent": beginner(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

ALLOWED = {"multiply"}

def run_tool(name, arguments):
    if name not in ALLOWED:
        return {"error": "tool not allowed"}
    product = arguments["a"] * arguments["b"]
    return {"name": name, "content": str(product)}

print(run_tool("multiply", {"a": 6, "b": 7}))
# Expected: content 42
''',
                "42",
                "Python 3.11+. No external packages.",
            ),
            "challenge-approval": beginner(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

def run(action, approved):
    side_effecting = action == "send_email"
    if side_effecting and not approved:
        return "blocked pending approval"
    return f"executed {action}"

print(run("send_email", False))
print(run("send_email", True))
''',
                "blocked pending approval, then executed send_email",
                "Python 3.11+. No external packages.",
            ),
            "challenge-metrics": beginner(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

def rank_metrics(gold, ranked, k):
    gold_ids = set(gold)
    if not gold_ids:
        raise ValueError("Empty gold needs a separate abstention metric")
    unique_ranked = []
    seen = set()
    for document_id in ranked:
        if document_id not in seen:
            unique_ranked.append(document_id)
            seen.add(document_id)
    top_k = unique_ranked[:k]
    hits = 0
    reciprocal_rank = 0.0
    for rank, document_id in enumerate(top_k, start=1):
        if document_id in gold_ids:
            hits += 1
            if reciprocal_rank == 0.0:
                reciprocal_rank = 1 / rank
    return {
        "hit": int(hits > 0),
        "precision": hits / k,
        "recall": hits / len(gold_ids),
        "mrr": reciprocal_rank,
    }

print(rank_metrics({"A", "C"}, ["B", "A", "D", "E", "C"], 3))
''',
                "hit 1, precision 1/3, recall 1/2, rr 1/2",
                "Python 3.11+. No external packages.",
            ),
            "challenge-harness": beginner(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

cases = [
    {"gold": {"hr-26"}, "ranked": ["hr-26"]},
    {"gold": {"hr-26"}, "ranked": ["hr-us"]},
]

def recall(gold, ranked):
    gold_ids = set(gold)
    if not gold_ids:
        raise ValueError("Empty gold needs a separate abstention metric")
    hits = 0
    ranked_ids = set(ranked)
    for document_id in gold_ids:
        if document_id in ranked_ids:
            hits += 1
    return hits / len(gold_ids)

scores = []
for case in cases:
    scores.append(recall(case["gold"], case["ranked"]))
print(sum(scores) / len(scores))
# Expected: 0.5
''',
                "0.5",
                "Python 3.11+. No external packages.",
            ),
            "challenge-gate": beginner(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

def release_gate(baseline, candidate, max_latency_ms=800):
    if candidate["acl_failures"] > 0:
        return "BLOCK"
    recall_dropped = candidate["recall"] + 1e-9 < baseline["recall"]
    if recall_dropped:
        return "BLOCK"
    if candidate["latency_ms"] > max_latency_ms:
        return "REVIEW"
    return "PROMOTE"

print(release_gate({"recall": 0.8}, {"recall": 0.82, "acl_failures": 1, "latency_ms": 120}))
# Expected: BLOCK
''',
                "BLOCK",
                "Python 3.11+. No external packages.",
            ),
        }
    )

    CHALLENGE_INDUSTRY.update(
        {
            "challenge-cosine": industry(
                '''# Classification: Standalone — Offline
# Install:
# python -m pip install scikit-learn

from sklearn.metrics.pairwise import cosine_similarity

def cosine(left, right):
    if len(left) != len(right):
        raise ValueError("Vectors must have the same dimension")
    if not left:
        raise ValueError("Empty vectors have no cosine similarity")
    return float(cosine_similarity([left], [right])[0][0])

print(cosine([1, 0], [1, 0]), cosine([1, 0], [0, 1]))
''',
                "1.0 0.0",
                "Install scikit-learn.",
            ),
            "challenge-semantic-chunk": industry(
                '''# Classification: Illustrative Excerpt
# Install:
# python -m pip install numpy
# Live SemanticChunker also needs an embedding model.

# Industry splitters use percentile breakpoints, not a fixed 0.35 cut.
print("See SemanticChunker and LlamaIndex SemanticSplitterNodeParser in chapter 3.")
''',
                "Library splitters differ from the teaching threshold.",
                "Embedding model required for live semantic chunking.",
                "Illustrative Excerpt",
            ),
            "challenge-bm25": industry(
                '''# Classification: Standalone — Offline
# Install:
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
print(docs[int(scores.argmax())], round(float(scores.max()), 4))
''',
                "E403 means an access permission failure.",
                "rank-bm25.",
            ),
            "challenge-conditional-graph": industry(
                '''# Classification: Standalone — Offline
# Install:
# python -m pip install langgraph

from typing import Literal, TypedDict
from langgraph.graph import END, START, StateGraph

class State(TypedDict):
    question: str
    route: str
    evidence: str

def choose(state: State) -> Literal["sparse", "dense"]:
    if len(state["question"]) < 8:
        return "sparse"
    return "dense"

def sparse_node(state: State) -> dict:
    return {"route": "sparse", "evidence": "BM25"}

def dense_node(state: State) -> dict:
    return {"route": "dense", "evidence": "vectors"}

builder = StateGraph(State)
builder.add_node("sparse", sparse_node)
builder.add_node("dense", dense_node)
builder.add_conditional_edges(START, choose, {"sparse": "sparse", "dense": "dense"})
builder.add_edge("sparse", END)
builder.add_edge("dense", END)
print(builder.compile().invoke({"question": "E403", "route": "", "evidence": ""}))
''',
                "route sparse",
                "langgraph.",
            ),
            "challenge-rerank": industry(
                '''# Classification: Illustrative Excerpt
# Install:
# python -m pip install sentence-transformers
# The first CrossEncoder load may download model weights.

# Production rerankers score (question, passage) pairs with a
# cross-encoder, then sort by that score. The teaching overlap
# reranker is only a stand-in for that second stage.
print("Use sentence_transformers.CrossEncoder for local pairwise rerank.")
''',
                "CrossEncoder is the local industry reranker.",
                "sentence-transformers; first run may download weights.",
                "Illustrative Excerpt",
            ),
            "challenge-metrics": industry(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

gold = {"A", "C"}
ranked = ["B", "A", "D"]
k = 3
top = list(dict.fromkeys(ranked))[:k]
hits = []
for document_id in top:
    if document_id in gold:
        hits.append(document_id)
print({"hit": int(bool(hits)), "precision": len(hits) / k, "recall": len(hits) / len(gold)})
''',
                "hit 1, precision 1/3, recall 1/2",
                "Python 3.11+.",
            ),
            "challenge-topk": industry(
                '''# Classification: Standalone — Offline
# Install:
# python -m pip install numpy

import numpy as np

scored = [("b", 0.5), ("a", 0.5), ("c", 0.9)]
document_ids = np.array([item[0] for item in scored])
scores = np.array([item[1] for item in scored], dtype=float)

# lexsort uses the last key as primary. Sort IDs ascending, then scores descending.
order = np.lexsort((document_ids, -scores))
top_ids = [str(document_ids[index]) for index in order[:2]]
print(top_ids)
''',
                "['c', 'a']",
                "Install numpy.",
            ),
            "challenge-rrf": industry(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

from collections import defaultdict

def reciprocal_rank_fusion(rankings, k=60):
    scores = defaultdict(float)
    for ranking in rankings:
        seen = set()
        rank = 0
        for document_id in ranking:
            if document_id in seen:
                continue
            seen.add(document_id)
            rank += 1
            scores[document_id] += 1 / (k + rank)

    def ranking_key(document_id):
        return (-scores[document_id], document_id)

    return sorted(scores, key=ranking_key)

print(reciprocal_rank_fusion([["A", "B", "C"], ["B", "D", "A"]]))
# Search engines often fuse BM25 and dense ranks with this same formula.
''',
                "['B', 'A', 'D', 'C']",
                "Python 3.11+. Production search engines use the same RRF formula.",
            ),
            "challenge-merge-dedupe": industry(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

def merge_unique(*rankings):
    merged = []
    for ranking in rankings:
        merged.extend(ranking)
    # dict.fromkeys keeps first-seen order. A set would scramble ranking.
    return list(dict.fromkeys(merged))

print(merge_unique(["hr-26", "eng-e403"], ["hr-26", "hr-us"]))
''',
                "['hr-26', 'eng-e403', 'hr-us']",
                "Python 3.11+. No external packages.",
            ),
            "challenge-minimal-rag": industry(
                '''# Classification: Illustrative Excerpt
# Install:
# python -m pip install langchain langchain-openai langchain-chroma
# Requires: OPENAI_API_KEY for a live embedding and chat pipeline.

# A production RAG pipeline is retrieve -> pack evidence -> prompt -> model.
# The toy lexical loop on the beginner tab teaches the stages.
# This excerpt shows the maintained chain shape, not a live API call.
print("chain = prompt | model | parser")
print("retriever.invoke(question) returns list[Document]")
''',
                "Framework pipeline shape; live run needs credentials.",
                "LangChain plus a model API key for a live pipeline.",
                "Illustrative Excerpt",
            ),
            "challenge-metadata-retriever": industry(
                '''# Classification: Illustrative Excerpt
# Install:
# python -m pip install langchain-chroma
# Requires: an embedding model when using a live vector store.

# Production stores apply metadata filters before or during search.
# Example Chroma filter: {"year": 2026}
print("retriever = store.as_retriever(search_kwargs={'k': 4, 'filter': {'year': 2026}})")
''',
                "Year filter belongs in retrieval, not after generation.",
                "Vector store with metadata filters.",
                "Illustrative Excerpt",
            ),
            "challenge-reducer": industry(
                '''# Classification: Standalone — Offline
# Install:
# python -m pip install langgraph

import operator
from typing import Annotated, TypedDict
from langgraph.graph import END, START, StateGraph

class State(TypedDict):
    notes: Annotated[list[str], operator.add]

def first(state: State) -> dict:
    return {"notes": ["a"]}

def second(state: State) -> dict:
    return {"notes": ["b"]}

builder = StateGraph(State)
builder.add_node("first", first)
builder.add_node("second", second)
builder.add_edge(START, "first")
builder.add_edge("first", "second")
builder.add_edge("second", END)
print(builder.compile().invoke({"notes": []})["notes"])
''',
                "['a', 'b']",
                "Install langgraph.",
            ),
            "challenge-tool-agent": industry(
                '''# Classification: Standalone — Offline
# Install:
# python -m pip install langchain-core

from langchain_core.messages import ToolMessage
from langchain_core.tools import tool

@tool
def multiply(left: int, right: int) -> int:
    """Multiply two integers."""
    return left * right

ALLOWED = {"multiply": multiply}

def execute(tool_call):
    name = tool_call["name"]
    if name not in ALLOWED:
        raise ValueError("Unknown tool")
    result = ALLOWED[name].invoke(tool_call["args"])
    return ToolMessage(content=str(result), tool_call_id=tool_call["id"])

message = execute({"name": "multiply", "args": {"left": 6, "right": 7}, "id": "call-1"})
print(message.content)
''',
                "42",
                "Install langchain-core.",
            ),
            "challenge-approval": industry(
                '''# Classification: Standalone — Offline
# Install:
# python -m pip install langgraph

from typing import TypedDict
from langgraph.graph import END, START, StateGraph

class State(TypedDict):
    action: str
    approved: bool
    result: str

def review(state: State) -> dict:
    if state["action"] == "send_email" and not state["approved"]:
        return {"result": "blocked pending approval"}
    return {"result": "executed " + state["action"]}

builder = StateGraph(State)
builder.add_node("review", review)
builder.add_edge(START, "review")
builder.add_edge("review", END)
graph = builder.compile()
print(graph.invoke({"action": "send_email", "approved": False, "result": ""})["result"])
print(graph.invoke({"action": "send_email", "approved": True, "result": ""})["result"])
# Production LangGraph apps often pause with interrupt() and resume after a human decision.
''',
                "blocked pending approval then executed send_email",
                "Install langgraph.",
            ),
            "challenge-harness": industry(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

cases = [
    {"gold": {"hr-26"}, "ranked": ["hr-26"]},
    {"gold": {"hr-26"}, "ranked": ["hr-us"]},
]

def recall(gold, ranked):
    gold_ids = set(gold)
    if not gold_ids:
        raise ValueError("Empty gold needs a separate abstention metric")
    hits = 0
    ranked_ids = set(ranked)
    for document_id in gold_ids:
        if document_id in ranked_ids:
            hits += 1
    return hits / len(gold_ids)

scores = []
for case in cases:
    scores.append(recall(case["gold"], case["ranked"]))
print(sum(scores) / len(scores))
# A CI harness freezes cases, metrics and aggregation the same way pytest does.
''',
                "0.5",
                "Python 3.11+. Pytest is the usual CI runner.",
            ),
            "challenge-gate": industry(
                '''# Classification: Standalone — Offline
# Install: No external packages required.

def release_gate(baseline, candidate, max_latency_ms=800):
    # Safety failures block even when quality improved.
    if candidate["acl_failures"] > 0:
        return "BLOCK"
    if candidate["recall"] + 1e-9 < baseline["recall"]:
        return "BLOCK"
    if candidate["latency_ms"] > max_latency_ms:
        return "REVIEW"
    return "PROMOTE"

print(release_gate({"recall": 0.8}, {"recall": 0.82, "acl_failures": 1, "latency_ms": 120}))
# CI should fail the job on BLOCK. Custom authorization policy stays in application code.
''',
                "BLOCK",
                "Python 3.11+. Run the same gate in CI.",
            ),
        }
    )

    CHALLENGE_META.update(
        {
            "challenge-cosine": {
                "interviewContrast": "Implement cosine similarity from scratch tests the math, zero-norm policy and dimension checks. How would you calculate cosine similarity in production tests whether you would call a vectorized library, keep the same edge-case policy, and avoid rewriting BLAS-backed math.",
                "whenToUse": "Write the loop in an interview when asked to implement it. Use NumPy or scikit-learn in a service that scores many embedding pairs.",
            },
            "challenge-bm25": {
                "interviewContrast": "Implementing BM25 from scratch tests IDF, term frequency and length normalization. A production question asks whether you would use rank-bm25, Lucene/Elasticsearch, or a database BM25 index.",
                "whenToUse": "Use the teaching corpus with at least four documents. Use a search engine when the corpus, analyzers and filters outgrow an in-memory lab.",
            },
            "challenge-conditional-graph": {
                "interviewContrast": "A from-scratch router writes a route key. A LangGraph interview expects add_conditional_edges so different nodes actually run.",
                "whenToUse": "Use an explicit route key in tests. Use conditional edges when later nodes must differ.",
            },
            "challenge-minimal-rag": {
                "interviewContrast": "A toy lexical loop proves retrieve, cite and abstain. A production RAG pipeline uses embeddings or hybrid search, metadata filters, a prompt and a model.",
                "whenToUse": "Use the toy loop to explain the stages. Use a framework pipeline when answering real handbook questions.",
            },
            "challenge-metrics": {
                "interviewContrast": "Writing Hit@k by hand tests denominators and 1-based ranks. Production evaluation asks which library and which empty-gold policy you froze.",
                "whenToUse": "Write the metric in an interview. Use a tested helper in CI so every candidate is scored the same way.",
            },
        }
    )


_fill_challenges()


def _ensure_install_comment(code: str) -> str:
    if "# Install" in code:
        return code
    return "# Install: No external packages required.\n\n" + code


def attach_entry(entry: dict) -> dict:
    entry_id = entry["id"]
    if entry.get("language", "python") != "python":
        table = variant(
            entry["code"],
            entry["expected"],
            entry.get("setup", "Reference only."),
            entry.get("classification", "Illustrative Excerpt"),
            BEGINNER_LABEL,
            entry.get("language", "text"),
        )
        industry_table = variant(
            entry["code"],
            entry["expected"],
            entry.get("setup", "Reference only."),
            entry.get("classification", "Illustrative Excerpt"),
            INDUSTRY_LABEL,
            entry.get("language", "text"),
        )
        entry["implementations"] = {"beginner": table, "industry": industry_table}
        return entry
    beginner_impl = BEGINNER.get(entry_id)
    if beginner_impl is None:
        beginner_impl = beginner(
            _ensure_install_comment(entry["code"]),
            entry["expected"],
            entry.get("setup", "Python 3.11+."),
            entry.get("classification", "Standalone — Offline"),
        )
        # Keep the original snippet, but make the default the commented copy.
        if "# " not in beginner_impl["code"].split("\n", 3)[-1]:
            beginner_impl["code"] = (
                beginner_impl["code"].rstrip()
                + "\n# Read the lesson if a later line uses a framework object from an earlier chapter.\n"
            )

    industry_impl = INDUSTRY.get(entry_id)
    if industry_impl is None:
        original = _ensure_install_comment(entry["code"])
        mapped = (
            original.rstrip()
            + "\n# Industry note: keep this maintained API or standard-library form in application code.\n"
            + "# Explain the from-scratch steps from the beginner tab before relying on the library.\n"
        )
        industry_impl = industry(
            mapped,
            entry["expected"],
            entry.get("setup", "See the matching lesson for the maintained library path."),
            entry.get("classification", "Standalone — Offline"),
        )

    implementations = {"beginner": beginner_impl, "industry": industry_impl}
    if entry_id in COMPACT:
        implementations["compact"] = COMPACT[entry_id]

    entry["implementations"] = implementations
    entry["code"] = beginner_impl["code"]
    entry["expected"] = beginner_impl["expected"]
    entry["setup"] = beginner_impl["setup"]
    entry["classification"] = beginner_impl["classification"]
    return entry


def attach_challenge(challenge: dict) -> dict:
    challenge_id = challenge["id"]
    beginner_impl = CHALLENGE_BEGINNER.get(challenge_id)
    if beginner_impl is None:
        beginner_impl = beginner(
            _ensure_install_comment(challenge["solution"]),
            "See the printed expected output in the solution.",
            "Python 3.11+.",
        )
    industry_impl = CHALLENGE_INDUSTRY.get(challenge_id)
    if industry_impl is None:
        industry_impl = industry(
            _ensure_install_comment(challenge["solution"]),
            "See the printed expected output in the solution.",
            "Use the maintained library named in the related lesson.",
        )
    implementations = {"beginner": beginner_impl, "industry": industry_impl}
    if challenge_id in CHALLENGE_COMPACT:
        implementations["compact"] = CHALLENGE_COMPACT[challenge_id]
    challenge["implementations"] = implementations
    challenge["solution"] = beginner_impl["code"]
    meta = CHALLENGE_META.get(challenge_id, {})
    challenge.setdefault(
        "interviewContrast",
        "A from-scratch interview question asks you to implement the algorithm. A production question asks which maintained library or service you would call, and which edge-case policy you would keep.",
    )
    challenge.setdefault(
        "whenToUse",
        "Use the beginner solution when an interviewer asks you to implement the idea. Use the industry solution when the same idea must run in a maintained application stack.",
    )
    challenge.update(meta)
    return challenge


def attach_all(entries: list[dict], challenges: list[dict]) -> None:
    for entry in entries:
        attach_entry(entry)
    for challenge in challenges:
        attach_challenge(challenge)
