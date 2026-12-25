"""Canonical solutions for A01–A12."""

from __future__ import annotations

import asyncio
import heapq
import json
from collections import defaultdict, deque
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, Field, ValidationError


def a01_filter_transcripts(segments: list[str]) -> list[tuple[int, str]]:
    kept: list[tuple[int, str]] = []
    for segment in segments:
        text = segment.strip()
        if text:
            kept.append((len(kept) + 1, text))
    return kept


def a02_build_prompt(chunks: list[tuple[str, str]]) -> str:
    if not chunks:
        return "No sources available."
    lines = ["Use only the sources below."]
    for source_id, text in chunks:
        lines.append(f"[{source_id}] {text}")
    return "\n".join(lines)


def a03_filter_docs(docs: list[dict], field: str, expected: object) -> list[dict]:
    kept: list[dict] = []
    for document in docs:
        metadata = document.get("metadata", {})
        field_value = metadata.get(field)
        if field_value == expected:
            kept.append(document)
    return kept


def a04_group_chunks(chunks: list[dict]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for chunk in chunks:
        source = chunk["source"]
        grouped.setdefault(source, []).append(chunk["text"])
    return grouped


class FakeDocument:
    def __init__(self, page_content: str) -> None:
        self.page_content = page_content


def a05_format_docs(retrieved_docs: list[FakeDocument]) -> str:
    blocks: list[str] = []
    for document in retrieved_docs:
        blocks.append(document.page_content)
    return "\n\n".join(blocks)


def a06_rank_pairs(pairs: list[tuple[str, float]], k: int) -> list[tuple[str, float]]:
    if k <= 0:
        return []

    def ranking_key(item: tuple[str, float]) -> tuple[float, str]:
        document_id = item[0]
        score = item[1]
        return (-score, document_id)

    ordered = sorted(pairs, key=ranking_key)
    return ordered[:k]


class TinyRunnable:
    def __init__(self, fn) -> None:
        self.fn = fn

    def invoke(self, value: str) -> str:
        return self.fn(value)

    def __call__(self, value: str) -> str:
        return self.invoke(value)

    def __or__(self, other: TinyRunnable) -> TinyRunnable:
        def piped(value: str) -> str:
            return other.invoke(self.invoke(value))

        return TinyRunnable(piped)


def a07_uppercase_then_exclaim(text: str) -> str:
    uppercase = TinyRunnable(lambda value: value.upper())
    exclaim = TinyRunnable(lambda value: value + "!")
    return (uppercase | exclaim).invoke(text)


class Review(BaseModel):
    title: str
    rating: Annotated[int, Field(ge=1, le=5)]
    sentiment: Literal["pos", "neg"]


def a08_validate_review(payload: dict) -> dict:
    review = Review.model_validate(payload)
    return review.model_dump()


def a08_reject_out_of_range() -> str:
    try:
        Review.model_validate({"title": "late", "rating": 9, "sentiment": "pos"})
    except ValidationError as exc:
        return type(exc).__name__
    raise AssertionError("expected validation failure")


def a09_stream_jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                yield json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"malformed JSON on line {line_number}") from exc


async def a09_stream_jsonl_async(path: Path) -> list[dict]:
    records: list[dict] = []
    for record in a09_stream_jsonl(path):
        await asyncio.sleep(0)
        records.append(record)
    return records


def a10_rank_vectors(
    query: np.ndarray,
    matrix: np.ndarray,
    ids: list[str],
    k: int,
) -> list[tuple[str, float]]:
    if k <= 0 or matrix.size == 0 or len(ids) == 0:
        return []
    query = np.asarray(query, dtype=float)
    matrix = np.asarray(matrix, dtype=float)
    query_norm = np.linalg.norm(query)
    row_norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_rows = np.divide(matrix, row_norms, out=np.zeros_like(matrix), where=row_norms != 0)
    safe_query = query / query_norm if query_norm != 0 else np.zeros_like(query)
    scores = safe_rows @ safe_query
    scored_indexes: list[tuple[float, str, int]] = []
    for index, document_id in enumerate(ids):
        scored_indexes.append((-float(scores[index]), document_id, index))
    scored_indexes.sort()
    limit = min(k, len(ids))
    ranked: list[tuple[str, float]] = []
    for _neg_score, document_id, index in scored_indexes[:limit]:
        ranked.append((document_id, float(scores[index])))
    return ranked


class _HeapItem:
    def __init__(self, score: float, chunk_id: str, payload: str) -> None:
        self.score = score
        self.chunk_id = chunk_id
        self.payload = payload

    def __lt__(self, other: _HeapItem) -> bool:
        if self.score != other.score:
            return self.score < other.score
        return self.chunk_id > other.chunk_id


def a11_top_k_chunks(
    chunks: list[tuple[str, float, str]],
    k: int,
) -> list[tuple[str, float, str]]:
    if k <= 0:
        return []
    heap: list[_HeapItem] = []
    for chunk_id, score, payload in chunks:
        item = _HeapItem(score, chunk_id, payload)
        if len(heap) < k:
            heapq.heappush(heap, item)
        elif heap[0] < item:
            heapq.heapreplace(heap, item)
    def ranking_key(item: _HeapItem) -> tuple[float, str]:
        return (-item.score, item.chunk_id)

    ranked = sorted(heap, key=ranking_key)
    result: list[tuple[str, float, str]] = []
    for item in ranked:
        result.append((item.chunk_id, item.score, item.payload))
    return result


def a12_bfs_workflow(graph: dict[str, list[str]], start: str) -> list[str]:
    order: list[str] = []
    seen = {start}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        order.append(node)
        for neighbor in graph.get(node, []):
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append(neighbor)
    return order
