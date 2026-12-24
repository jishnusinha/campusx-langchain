"""Offline validation for Advanced RAG teaching algorithms.

This script does not call embedding or chat APIs. It syntax-checks fenced
Python blocks and executes deterministic algorithms with synthetic inputs.
"""

from __future__ import annotations

import ast
import math
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "advanced-rag-engineering.md"


def extract_python_blocks(markdown: str) -> list[str]:
    blocks: list[str] = []
    lines = markdown.splitlines()
    i = 0
    while i < len(lines):
        opening = lines[i].strip()
        if opening == "```python" or opening.startswith("```python "):
            i += 1
            body: list[str] = []
            while i < len(lines) and lines[i].strip() != "```":
                body.append(lines[i])
                i += 1
            blocks.append("\n".join(body))
        i += 1
    return blocks


def syntax_check(blocks: list[str]) -> tuple[int, list[str]]:
    failures: list[str] = []
    checked = 0
    for index, block in enumerate(blocks, start=1):
        source = block.strip()
        if not source or source.startswith("# pip ") or "NotImplementedError" in source:
            continue
        checked += 1
        try:
            ast.parse(source)
        except SyntaxError as exc:
            failures.append(f"block {index}: {exc}")
    return checked, failures


def sentence_window(sentences, index, radius=1):
    return " ".join(sentences[max(0, index - radius) : index + radius + 1])


def semantic_groups_from_vectors(sentences, vectors, threshold=0.35):
    import numpy as np

    if not sentences:
        return []
    vec = np.array(vectors, dtype=float)
    vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-12)
    groups = [[sentences[0]]]
    for i in range(1, len(sentences)):
        distance = 1 - float(vec[i - 1] @ vec[i])
        if distance > threshold:
            groups.append([])
        groups[-1].append(sentences[i])
    return [" ".join(g) for g in groups]


class DummyDoc:
    def __init__(self, doc_id: str):
        self.metadata = {"id": doc_id}


def unique(items):
    seen, out = set(), []
    for d in items:
        key = d.metadata["id"]
        if key not in seen:
            out.append(d)
            seen.add(key)
    return out


def rrf(rankings, c=60, weights=None):
    weights = [1.0] * len(rankings) if weights is None else weights
    if len(weights) != len(rankings) or c < 0 or any(w < 0 for w in weights):
        raise ValueError("Invalid RRF configuration")
    scores, by_id = defaultdict(float), {}
    for weight, ranked in zip(weights, rankings):
        for rank, d in enumerate(unique(ranked), start=1):
            key = d.metadata["id"]
            scores[key] += weight / (c + rank)
            by_id[key] = d
    order = sorted(scores, key=lambda key: (-scores[key], key))
    return [by_id[key] for key in order]


def ann_recall(exact_ids, approx_ids):
    return len(set(exact_ids) & set(approx_ids)) / max(1, len(set(exact_ids)))


def retrieval_metrics(ranked_ids, gold_ids, k=3):
    if k <= 0:
        raise ValueError("k must be positive")
    ranked = list(dict.fromkeys(ranked_ids))[:k]
    gold = set(gold_ids)
    if not gold:
        raise ValueError("Use answerability metrics for queries without gold evidence")
    hits = [int(x in gold) for x in ranked]
    first = next((i for i, hit in enumerate(hits, 1) if hit), None)
    dcg = sum(hit / math.log2(i + 2) for i, hit in enumerate(hits))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(gold))))
    return {
        "precision_at_k": sum(hits) / k,
        "recall_at_k": sum(hits) / len(gold),
        "hit_at_k": float(any(hits)),
        "reciprocal_rank": 1 / first if first else 0.0,
        "ndcg_at_k": dcg / ideal,
    }


def maxsim(query_tokens, passage_tokens):
    similarities = query_tokens @ passage_tokens.T
    return float(similarities.max(axis=1).sum())


def approved_total():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE trips(dept TEXT, amount INTEGER, approved INTEGER)")
    db.executemany(
        "INSERT INTO trips VALUES (?, ?, ?)",
        [("engineering", 1200, 1), ("engineering", 800, 0), ("hr", 600, 1)],
    )
    db.commit()
    db.execute("PRAGMA query_only = ON")
    return db.execute(
        "SELECT COALESCE(SUM(amount), 0) FROM trips WHERE dept=? AND approved=1",
        ("engineering",),
    ).fetchone()[0]


def run_deterministic_checks() -> list[str]:
    failures: list[str] = []

    sentences = [
        "The company has a 2026 leave policy.",
        "India employees receive 20 days.",
        "Contractors follow their signed contracts.",
        "Requests require manager approval.",
    ]
    expected_window = (
        "The company has a 2026 leave policy. India employees receive 20 days. "
        "Contractors follow their signed contracts."
    )
    if sentence_window(sentences, 1) != expected_window:
        failures.append("sentence_window output mismatch")
    if sentence_window([], 0) != "":
        failures.append("empty sentence_window should be empty")

    grouped = semantic_groups_from_vectors(
        ["A", "B", "C", "D"],
        [[1.0, 0.0], [0.8, 0.6], [0.0, 1.0], [0.2, 0.98]],
        threshold=0.35,
    )
    if grouped != ["A B", "C D"]:
        failures.append(f"semantic grouping mismatch: {grouped}")
    if semantic_groups_from_vectors([], [], threshold=0.35) != []:
        failures.append("empty semantic_groups should return []")

    # 1e-12 prevents division by zero. Two zero vectors stay zero, so their
    # dot product is 0 and cosine distance is 1, which starts a new group.
    zero_safe = semantic_groups_from_vectors(
        ["Z1", "Z2"],
        [[0.0, 0.0], [0.0, 0.0]],
        threshold=0.35,
    )
    if zero_safe != ["Z1", "Z2"]:
        failures.append(f"zero-vector grouping failed: {zero_safe}")

    ranking_a = [DummyDoc("A"), DummyDoc("B"), DummyDoc("C")]
    ranking_b = [DummyDoc("B"), DummyDoc("C"), DummyDoc("A")]
    fused = [doc.metadata["id"] for doc in rrf([ranking_a, ranking_b], c=10)]
    if fused[0] != "B":
        failures.append(f"RRF expected B first, got {fused}")

    if abs(ann_recall(["a", "b", "c", "d"], ["a", "c", "e", "d"]) - 0.75) > 1e-12:
        failures.append("ann_recall mismatch")

    metrics = retrieval_metrics(["A", "B", "D"], {"A", "C"}, k=3)
    if abs(metrics["precision_at_k"] - 1 / 3) > 1e-12:
        failures.append("precision_at_k mismatch")
    if abs(metrics["recall_at_k"] - 0.5) > 1e-12:
        failures.append("recall_at_k mismatch")

    try:
        import numpy as np

        score = maxsim(
            np.array([[1.0, 0.0], [0.0, 1.0]]),
            np.array([[1.0, 0.0], [0.2, 0.8]]),
        )
        if abs(score - 1.8) > 1e-12:
            failures.append(f"maxsim mismatch: {score}")
    except ImportError:
        print("numpy not installed; skipped maxsim and semantic vector checks that need numpy")

    if approved_total() != 1200:
        failures.append("SQL approved total mismatch")

    return failures


def main() -> None:
    markdown = DOC.read_text(encoding="utf-8")
    blocks = extract_python_blocks(markdown)
    checked, syntax_failures = syntax_check(blocks)
    runtime_failures = run_deterministic_checks()

    print(f"Extracted Python blocks: {len(blocks)}")
    print(f"Syntax-checked blocks: {checked}")
    if syntax_failures:
        print("Syntax failures:")
        for item in syntax_failures:
            print(" -", item)
    if runtime_failures:
        print("Runtime failures:")
        for item in runtime_failures:
            print(" -", item)
    if syntax_failures or runtime_failures:
        raise SystemExit(1)
    print("Offline Advanced RAG validation passed.")
    print("API-dependent examples were not executed.")


if __name__ == "__main__":
    main()
