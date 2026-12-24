import asyncio
import unittest
from pathlib import Path

import numpy as np

from dsa_lab.ai import (
    FakeDocument,
    a01_filter_transcripts,
    a02_build_prompt,
    a03_filter_docs,
    a04_group_chunks,
    a05_format_docs,
    a06_rank_pairs,
    a07_uppercase_then_exclaim,
    a08_reject_out_of_range,
    a08_validate_review,
    a09_stream_jsonl,
    a09_stream_jsonl_async,
    a10_rank_vectors,
    a11_top_k_chunks,
    a12_bfs_workflow,
)
from dsa_lab.a13 import decode_a13, recall_at_k

ROOT = Path(__file__).resolve().parents[1]


class AiTests(unittest.TestCase):
    def test_a01(self):
        self.assertEqual(
            a01_filter_transcripts(["  hello ", "", "  ", "world"]),
            [(1, "hello"), (2, "world")],
        )
        self.assertEqual(a01_filter_transcripts([]), [])
        self.assertEqual(a01_filter_transcripts(["x"]), [(1, "x")])

    def test_a02(self):
        self.assertEqual(a02_build_prompt([]), "No sources available.")
        prompt = a02_build_prompt([("s1", "alpha"), ("s2", "beta")])
        self.assertIn("[s1] alpha", prompt)
        self.assertIn("[s2] beta", prompt)

    def test_a03(self):
        docs = [
            {"id": "1", "metadata": {"lang": "en"}},
            {"id": "2", "metadata": {}},
            {"id": "3"},
            {"id": "4", "metadata": {"lang": "bn"}},
        ]
        kept = a03_filter_docs(docs, "lang", "en")
        self.assertEqual([doc["id"] for doc in kept], ["1"])

    def test_a04(self):
        grouped = a04_group_chunks(
            [
                {"source": "a", "text": "one"},
                {"source": "b", "text": "two"},
                {"source": "a", "text": "three"},
            ]
        )
        self.assertEqual(grouped["a"], ["one", "three"])
        self.assertEqual(grouped["b"], ["two"])

    def test_a05(self):
        docs = [FakeDocument("alpha"), FakeDocument("beta")]
        self.assertEqual(a05_format_docs(docs), "alpha\n\nbeta")
        self.assertEqual(a05_format_docs([]), "")
        with self.assertRaises(AttributeError):
            a05_format_docs([{"page_content": "nope"}])  # type: ignore[list-item]

    def test_a06(self):
        pairs = [("b", 0.4), ("a", 0.9), ("c", 0.9)]
        self.assertEqual(a06_rank_pairs(pairs, 2), [("a", 0.9), ("c", 0.9)])
        self.assertEqual(a06_rank_pairs(pairs, 0), [])
        self.assertEqual(pairs[0], ("b", 0.4))

    def test_a07(self):
        self.assertEqual(a07_uppercase_then_exclaim("hello"), "HELLO!")
        self.assertEqual(a07_uppercase_then_exclaim(""), "!")

    def test_a08(self):
        self.assertEqual(
            a08_validate_review({"title": "ok", "rating": 4, "sentiment": "pos"}),
            {"title": "ok", "rating": 4, "sentiment": "pos"},
        )
        self.assertEqual(a08_reject_out_of_range(), "ValidationError")

    def test_a09(self):
        records = list(a09_stream_jsonl(ROOT / "fixtures" / "ok.jsonl"))
        self.assertEqual([record["id"] for record in records], ["a", "b"])
        with self.assertRaises(ValueError) as ctx:
            list(a09_stream_jsonl(ROOT / "fixtures" / "malformed.jsonl"))
        self.assertIn("line 2", str(ctx.exception))
        async_records = asyncio.run(a09_stream_jsonl_async(ROOT / "fixtures" / "ok.jsonl"))
        self.assertEqual(len(async_records), 2)

    def test_a10(self):
        matrix = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
        ranked = a10_rank_vectors(np.array([1.0, 0.0]), matrix, ["b", "c", "a", "z"], 3)
        self.assertEqual([item[0] for item in ranked[:2]], ["b", "a"])
        self.assertEqual(a10_rank_vectors(np.array([1.0, 0.0]), matrix, ["b", "c", "a", "z"], 0), [])
        zero = a10_rank_vectors(np.array([0.0, 0.0]), matrix, ["b", "c", "a", "z"], 2)
        self.assertEqual(len(zero), 2)

    def test_a11(self):
        chunks = [("c", 0.5, "p"), ("a", 0.9, "q"), ("b", 0.9, "r"), ("d", 0.1, "s")]
        top = a11_top_k_chunks(chunks, 2)
        self.assertEqual([(item[0], item[1]) for item in top], [("a", 0.9), ("b", 0.9)])
        self.assertEqual(a11_top_k_chunks(chunks, 0), [])
        full = sorted(chunks, key=lambda item: (-item[1], item[0]))[:3]
        self.assertEqual([item[0] for item in a11_top_k_chunks(chunks, 3)], [item[0] for item in full])

    def test_a12(self):
        graph = {"plan": ["search", "search"], "search": ["rank"], "rank": ["plan"], "idle": []}
        self.assertEqual(a12_bfs_workflow(graph, "plan"), ["plan", "search", "rank"])

    def test_a13(self):
        decoded = decode_a13()
        self.assertEqual(decoded["reducer_output"], ["A", "B"])
        self.assertEqual(decoded["tool_product"], 30)
        self.assertEqual(decoded["parallel_keys"], ["context", "question"])
        self.assertEqual(decoded["recall"], 0.5)
        self.assertEqual(decoded["duplicate_recall"], 0.5)
        with self.assertRaises(ValueError):
            recall_at_k([], ["A"], 1)


if __name__ == "__main__":
    unittest.main()
