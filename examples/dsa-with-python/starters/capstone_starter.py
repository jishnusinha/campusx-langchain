"""A14 starter. Implement the marked functions. Do not edit the harness."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Chunk:
    parent_id: str
    chunk_id: str
    text: str


def load_records(path: Path) -> list[dict]:
    raise NotImplementedError("provided later by the harness in the full lab; start from fixtures")


def chunk_records(records: list[dict], size: int = 12) -> list[Chunk]:
    # TODO: keep parent_id and chunk_id. Empty text still yields one chunk.
    raise NotImplementedError


def tokenize(text: str) -> list[str]:
    # TODO: lowercase alphanumeric tokens.
    raise NotImplementedError


def build_vocab(chunks: list[Chunk]) -> list[str]:
    # TODO: deterministic sorted vocabulary.
    raise NotImplementedError


def count_matrix(chunks: list[Chunk], vocab: list[str]) -> np.ndarray:
    # TODO: bag-of-words counts. Unseen terms are ignored at query time.
    raise NotImplementedError


def score_query(query: str, vocab: list[str], matrix: np.ndarray) -> np.ndarray:
    # TODO: safe row normalization and cosine scores. Zero vectors score 0.
    raise NotImplementedError


def top_k_positive(chunks: list[Chunk], scores: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
    # TODO: positive scores only, tie-break by chunk_id, honor k=0.
    raise NotImplementedError


def build_prompt(query: str, hits: list[tuple[Chunk, float]]) -> str:
    # TODO: source-labelled prompt or ABSTAIN.
    raise NotImplementedError


def recall_at_k(relevant: list[str], hits: list[tuple[Chunk, float]], k: int) -> float:
    # TODO: document-level recall after parent-id deduplication.
    raise NotImplementedError
