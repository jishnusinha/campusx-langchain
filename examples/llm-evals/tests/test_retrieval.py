"""Deterministic retrieval ranking and semantic RAG metric tests (Ch. 96–100)."""

import pytest

from course.retrieval_metrics import aggregate_retrieval_suite, ndcg, rank_metrics
from course.semantic_metrics import (
    claim_faithfulness,
    context_relevancy,
    contextual_recall,
    geval_weighted_score,
    rank_aware_context_precision,
    triad_diagnose,
)


def test_rank_metrics_exact_chapter_dry_run():
    gold = {"A", "C"}
    ranked = ["B", "A", "D", "E", "C"]
    m3 = rank_metrics(gold, ranked, k=3)
    assert m3["hit"] == 1
    assert abs(m3["precision"] - 1 / 3) < 1e-12
    assert m3["recall"] == 0.5
    assert m3["rr"] == 0.5
    assert m3["ap_at_k"] == 0.25

    m5 = rank_metrics(gold, ranked, k=5)
    assert m5["recall"] == 1.0
    assert abs(m5["precision"] - 0.4) < 1e-12
    assert abs(m5["ap_at_k"] - 0.45) < 1e-12


def test_rank_metrics_dedupe_short_list_and_errors():
    # Duplicates removed preserving first occurrence
    m = rank_metrics({"A"}, ["A", "A", "B"], k=3)
    assert m["hit"] == 1 and abs(m["precision"] - 1 / 3) < 1e-12
    # Empty predictions return zeros
    empty = rank_metrics({"A"}, [], k=3)
    assert empty == {"hit": 0, "precision": 0.0, "recall": 0.0, "rr": 0.0, "ap_at_k": 0.0}
    with pytest.raises(ValueError):
        rank_metrics(set(), ["A"], k=3)
    with pytest.raises(ValueError):
        rank_metrics({"A"}, ["A"], k=0)


def test_ndcg_graded_and_zero_idcg():
    assert 0 < ndcg([0, 2, 1], [2, 1, 0], 3) < 1
    assert ndcg([2, 1, 0], [2, 1, 0], 3) == 1.0
    assert ndcg([0, 0], [0, 0], 2) is None
    with pytest.raises(ValueError):
        ndcg([-1], [1], 1)


def test_semantic_metrics_and_geval():
    assert abs(rank_aware_context_precision([1, 0, 1]) - 5 / 6) < 1e-10
    assert rank_aware_context_precision([1, 1, 0]) == 1.0
    assert rank_aware_context_precision([0, 0]) == 0.0
    assert contextual_recall([True, False]) == 0.5
    assert contextual_recall([]) is None
    assert abs(claim_faithfulness(["supported", "supported", "insufficient"]) - 2 / 3) < 1e-12
    assert claim_faithfulness([]) is None
    assert context_relevancy([True, False, False, False]) == 0.25

    g = geval_weighted_score([1, 2, 3, 4, 5], [0.0, 0.0, 0.1, 0.3, 0.6])
    assert abs(g["weighted_score"] - 4.5) < 1e-12
    assert abs(g["normalized_0_1"] - 0.875) < 1e-12

    assert "noise" in triad_diagnose(0.25, 0.95, 0.90).lower()
    agg = aggregate_retrieval_suite([({"A"}, ["A", "B"]), ({"C"}, ["B", "C"])], k=2)
    assert agg["mrr"] == 0.75
