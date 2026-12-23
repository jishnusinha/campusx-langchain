"""Replay the ticket fixture and inspect the errors behind one accuracy number."""

import json
from collections import Counter

from .fixtures import DATASETS_DIR, load_jsonl

LABELS = ("billing", "technical", "general")


def ticket_report(rows, *, prediction_field="v1_pred"):
    """Return a true-label by predicted-label matrix and one-vs-rest scores."""
    if not rows:
        raise ValueError("No ticket cases to score")
    pairs = [(row["expected"], row[prediction_field]) for row in rows]
    if any(expected not in LABELS or predicted not in LABELS for expected, predicted in pairs):
        raise ValueError("Unexpected ticket label")
    counts = Counter(pairs)
    per_class = {}
    for label in LABELS:
        tp = counts[label, label]
        fp = sum(counts[other, label] for other in LABELS if other != label)
        fn = sum(counts[label, other] for other in LABELS if other != label)
        per_class[label] = {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        }
    return {
        "n": len(rows),
        "accuracy": sum(expected == predicted for expected, predicted in pairs) / len(rows),
        "confusion": {gold: {pred: counts[gold, pred] for pred in LABELS} for gold in LABELS},
        "per_class": per_class,
        "failures": [row["case_id"] for row, (gold, pred) in zip(rows, pairs, strict=True) if gold != pred],
    }


if __name__ == "__main__":
    cases = load_jsonl(DATASETS_DIR / "tickets.jsonl")
    print(json.dumps({field: ticket_report(cases, prediction_field=field) for field in ("v1_pred", "v2_pred")}, indent=2))
