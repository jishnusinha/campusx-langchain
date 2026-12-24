import unittest

from dsa_lab.templates import (
    UnionFind,
    backtrack_subsets,
    bfs_order,
    binary_search_left,
    dfs_order,
    dijkstra,
    frequency_map,
    heap_top_k,
    memo_fib,
    monotonic_next_greater,
    prefix_sums,
    sliding_window_max_sum,
    tabulate_fib,
    topological_sort,
    tree_inorder,
    two_pointers_pair,
)


class TemplateTests(unittest.TestCase):
    def test_all_templates(self):
        self.assertEqual(two_pointers_pair([1, 2, 4, 7], 6), (1, 2))
        self.assertEqual(sliding_window_max_sum([1, 2, 3, 4], 2), 7)
        self.assertEqual(prefix_sums([1, 2, 3]), [0, 1, 3, 6])
        self.assertEqual(frequency_map(["a", "b", "a"]), {"a": 2, "b": 1})
        self.assertEqual(binary_search_left([1, 3, 3, 5], 3), 1)
        self.assertEqual(monotonic_next_greater([2, 1, 3]), [3, 3, -1])
        self.assertEqual(heap_top_k([4, 1, 7, 3], 2), [7, 4])
        graph = {"a": ["b", "c"], "b": ["d"], "c": ["d"], "d": []}
        self.assertEqual(bfs_order(graph, "a"), ["a", "b", "c", "d"])
        self.assertEqual(dfs_order(graph, "a")[0], "a")
        tree = {"val": 2, "left": {"val": 1}, "right": {"val": 3}}
        self.assertEqual(tree_inorder(tree), [1, 2, 3])
        self.assertEqual(len(backtrack_subsets([1, 2])), 4)
        self.assertEqual(memo_fib(7), 13)
        self.assertEqual(tabulate_fib(7), 13)
        uf = UnionFind(3)
        self.assertTrue(uf.union(0, 1))
        self.assertFalse(uf.union(0, 1))
        self.assertEqual(topological_sort({"a": ["b"], "b": ["c"], "c": []}), ["a", "b", "c"])
        dist = dijkstra({"a": [("b", 2), ("c", 5)], "b": [("c", 1)], "c": []}, "a")
        self.assertEqual(dist["c"], 3)


if __name__ == "__main__":
    unittest.main()
