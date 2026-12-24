import json
import unittest
from pathlib import Path

from dsa_lab.capstone import (
    Chunk,
    build_vocab,
    chunk_records,
    count_matrix,
    load_records,
    recall_at_k,
    run_query,
    score_query,
    tokenize,
    top_k_positive,
)

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "fixtures" / "corpus.jsonl"


class CapstoneTests(unittest.TestCase):
    def test_end_to_end(self):
        queries = json.loads((ROOT / "fixtures" / "queries.json").read_text(encoding="utf-8"))
        copper = run_query(CORPUS, queries["queries"][0]["text"], k=3)
        self.assertTrue(copper["hits"])
        self.assertIn("lab-", copper["prompt"])
        none = run_query(CORPUS, queries["queries"][2]["text"], k=3)
        self.assertEqual(none["hits"], [])
        self.assertTrue(none["prompt"].startswith("ABSTAIN"))

    def test_empty_unseen_zero_k_ties_parents(self):
        records = load_records(CORPUS)
        chunks = chunk_records(records)
        self.assertTrue(any(chunk.text == "" for chunk in chunks))
        vocab = build_vocab(chunks)
        matrix = count_matrix(chunks, vocab)
        unseen = score_query("zzzz-not-present", vocab, matrix)
        self.assertTrue((unseen == 0).all())
        self.assertEqual(top_k_positive(chunks, unseen, 3), [])
        scores = score_query("copper coil", vocab, matrix)
        self.assertEqual(top_k_positive(chunks, scores, 0), [])
        many = top_k_positive(chunks, scores, 50)
        self.assertLessEqual(len(many), len(chunks))
        tied = [
            Chunk("p2", "b#0", "same"),
            Chunk("p1", "a#0", "same"),
        ]
        ranked = top_k_positive(tied, [0.5, 0.5], 2)
        self.assertEqual([chunk.chunk_id for chunk, _ in ranked], ["a#0", "b#0"])
        hits = [(Chunk("lab-1", "lab-1#0", "x"), 0.9), (Chunk("lab-1", "lab-1#1", "y"), 0.8)]
        self.assertEqual(recall_at_k(["lab-1", "lab-2"], hits, 2), 0.5)
        with self.assertRaises(ValueError):
            recall_at_k([], hits, 2)
        self.assertEqual(tokenize("Copper, coil!"), ["copper", "coil"])


if __name__ == "__main__":
    unittest.main()
