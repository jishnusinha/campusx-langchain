import unittest

from dsa_lab.snippets import (
    aliasing_demo,
    and_or_values,
    day3_scores,
    day3_scores_loop,
    floor_div_mod,
    max_score_per_id,
)


class SnippetTests(unittest.TestCase):
    def test_day3_model(self):
        results = [("doc1", 0.9), ("doc2", 0.7), ("doc1", 0.6)]
        self.assertEqual(day3_scores(results), {"doc1": 0.9, "doc2": 0.7})
        self.assertEqual(day3_scores_loop(results), {"doc1": 0.9, "doc2": 0.7})
        self.assertEqual(day3_scores(results, threshold=0.0), {"doc1": 0.6, "doc2": 0.7})
        self.assertEqual(
            max_score_per_id([("doc1", -0.4), ("doc2", -0.1), ("doc1", -0.2)]),
            {"doc1": -0.2, "doc2": -0.1},
        )

    def test_day1_semantics(self):
        self.assertEqual(and_or_values(), ("fallback", 0))
        self.assertEqual(floor_div_mod(), (-3, 2))
        original, copy = aliasing_demo()
        self.assertEqual(original, [1, 2, 3])
        self.assertEqual(copy, [1, 2, 3, 4])

    def test_expected_failures(self):
        with self.assertRaises(TypeError):
            {["a"]: 1}  # type: ignore[dict-item]
        with self.assertRaises(ZeroDivisionError):
            1 / 0


if __name__ == "__main__":
    unittest.main()
