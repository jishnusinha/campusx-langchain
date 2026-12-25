"""Offline retrieval capstone. Ranking unit is a chunk. Evaluation unit is a parent document."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TOKEN = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class Chunk:
    parent_id: str
    chunk_id: str
    text: str


def load_records(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            raw = line.strip()
            if raw:
                records.append(json.loads(raw))
    return records


def chunk_records(records: list[dict], size: int = 12) -> list[Chunk]:
    chunks: list[Chunk] = []
    for record in records:
        words = record["text"].split()
        if not words:
            chunks.append(Chunk(record["id"], f"{record['id']}#0", ""))
            continue
        for index in range(0, len(words), size):
            piece = " ".join(words[index : index + size])
            chunks.append(Chunk(record["id"], f"{record['id']}#{index // size}", piece))
    return chunks


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def build_vocab(chunks: list[Chunk]) -> list[str]:
    vocab = sorted({token for chunk in chunks for token in tokenize(chunk.text)})
    return vocab


def count_matrix(chunks: list[Chunk], vocab: list[str]) -> np.ndarray:
    index = {token: i for i, token in enumerate(vocab)}
    matrix = np.zeros((len(chunks), len(vocab)), dtype=float)
    for row, chunk in enumerate(chunks):
        for token in tokenize(chunk.text):
            if token in index:
                matrix[row, index[token]] += 1
    return matrix


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return matrix
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms != 0)


def score_query(query: str, vocab: list[str], matrix: np.ndarray) -> np.ndarray:
    vector = np.zeros(len(vocab), dtype=float)
    index = {token: i for i, token in enumerate(vocab)}
    for token in tokenize(query):
        if token in index:
            vector[index[token]] += 1
    norm = np.linalg.norm(vector)
    if norm == 0 or matrix.size == 0:
        return np.zeros(matrix.shape[0], dtype=float)
    return normalize_rows(matrix) @ (vector / norm)


def top_k_positive(
    chunks: list[Chunk],
    scores: np.ndarray,
    k: int,
) -> list[tuple[Chunk, float]]:
    if k <= 0:
        return []
    def ranking_key(index: int) -> tuple[float, str]:
        score = float(scores[index])
        chunk_id = chunks[index].chunk_id
        return (-score, chunk_id)

    ranked = sorted(range(len(chunks)), key=ranking_key)
    chosen: list[tuple[Chunk, float]] = []
    for i in ranked:
        if scores[i] <= 0:
            continue
        chosen.append((chunks[i], float(scores[i])))
        if len(chosen) == k:
            break
    return chosen


def build_prompt(query: str, hits: list[tuple[Chunk, float]]) -> str:
    if not hits:
        return "ABSTAIN: no lexical overlap with the corpus."
    lines = [f"Question: {query}", "Sources:"]
    for chunk, score in hits:
        lines.append(f"[{chunk.chunk_id} | {chunk.parent_id} | {score:.3f}] {chunk.text}")
    return "\n".join(lines)


def recall_at_k(relevant: list[str], hits: list[tuple[Chunk, float]], k: int) -> float:
    if not relevant:
        raise ValueError("Recall@k is undefined when a query has no relevant labels")
    parents: list[str] = []
    for chunk, _score in hits[:k]:
        if chunk.parent_id not in parents:
            parents.append(chunk.parent_id)
    found = sum(1 for parent in parents if parent in set(relevant))
    return found / len(set(relevant))


def run_query(corpus_path: Path, query: str, k: int = 3) -> dict:
    chunks = chunk_records(load_records(corpus_path))
    vocab = build_vocab(chunks)
    matrix = count_matrix(chunks, vocab)
    scores = score_query(query, vocab, matrix)
    hits = top_k_positive(chunks, scores, k)
    return {
        "vocab": vocab,
        "hits": [(chunk.chunk_id, chunk.parent_id, score) for chunk, score in hits],
        "prompt": build_prompt(query, hits),
    }
