import unittest

from dsa_lab.dsa import (
    Trie,
    p01_fizz_buzz,
    p02_is_palindrome,
    p03_max_profit,
    p04_reverse_string,
    p05_contains_duplicate,
    p06_two_sum,
    p07_group_anagrams,
    p08_is_anagram,
    p09_binary_search,
    p10_merge_intervals,
    p11_product_except_self,
    p12_subsets,
    p13_reverse_list,
    p14_merge_two_lists,
    p15_has_cycle,
    p17_pivot_index,
    p18_find_max_average,
    p19_length_of_longest_substring,
    p20_subarray_sum,
    p21_is_valid_parentheses,
    p22_top_k_frequent,
    p23_level_order,
    p24_num_islands,
    p25_two_sum_sorted,
    p26_daily_temperatures,
    p27_max_depth,
    p28_climb_stairs,
)
from dsa_lab.nodes import build_cycle, build_list, build_tree, list_values


def freeze_groups(groups):
    return sorted(tuple(sorted(group)) for group in groups)


class DsaTests(unittest.TestCase):
    def test_p01(self):
        self.assertEqual(p01_fizz_buzz(1), ["1"])
        self.assertEqual(p01_fizz_buzz(5), ["1", "2", "Fizz", "4", "Buzz"])
        self.assertEqual(p01_fizz_buzz(15)[-1], "FizzBuzz")

    def test_p02(self):
        self.assertTrue(p02_is_palindrome("A man, a plan, a canal: Panama"))
        self.assertFalse(p02_is_palindrome("race a car"))
        self.assertTrue(p02_is_palindrome(" "))
        self.assertFalse(p02_is_palindrome("0P"))
        self.assertTrue(p02_is_palindrome(".,"))

    def test_p03(self):
        self.assertEqual(p03_max_profit([7, 1, 5, 3, 6, 4]), 5)
        self.assertEqual(p03_max_profit([7, 6, 4, 3, 1]), 0)
        self.assertEqual(p03_max_profit([]), 0)
        self.assertEqual(p03_max_profit([2, 4, 1]), 2)

    def test_p04(self):
        chars = ["h", "e", "l", "l", "o"]
        p04_reverse_string(chars)
        self.assertEqual(chars, ["o", "l", "l", "e", "h"])
        one = ["a"]
        p04_reverse_string(one)
        self.assertEqual(one, ["a"])
        empty: list[str] = []
        p04_reverse_string(empty)
        self.assertEqual(empty, [])

    def test_p05(self):
        self.assertTrue(p05_contains_duplicate([1, 2, 3, 1]))
        self.assertFalse(p05_contains_duplicate([1, 2, 3, 4]))
        self.assertFalse(p05_contains_duplicate([]))

    def test_p06(self):
        self.assertEqual(p06_two_sum([2, 7, 11, 15], 9), [0, 1])
        self.assertEqual(p06_two_sum([3, 3], 6), [0, 1])
        self.assertEqual(p06_two_sum([3, 2, 4], 6), [1, 2])

    def test_p07(self):
        got = freeze_groups(p07_group_anagrams(["eat", "tea", "tan", "ate", "nat", "bat"]))
        self.assertEqual(got, [("ate", "eat", "tea"), ("bat",), ("nat", "tan")])
        self.assertEqual(freeze_groups(p07_group_anagrams([""])), [("",)])
        self.assertEqual(freeze_groups(p07_group_anagrams(["a"])), [("a",)])

    def test_p08(self):
        self.assertTrue(p08_is_anagram("anagram", "nagaram"))
        self.assertFalse(p08_is_anagram("rat", "car"))
        self.assertTrue(p08_is_anagram("", ""))

    def test_p09(self):
        self.assertEqual(p09_binary_search([-1, 0, 3, 5, 9, 12], 9), 4)
        self.assertEqual(p09_binary_search([-1, 0, 3, 5, 9, 12], 2), -1)
        self.assertEqual(p09_binary_search([5], 5), 0)
        self.assertEqual(p09_binary_search([], 1), -1)

    def test_p10(self):
        self.assertEqual(p10_merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]), [[1, 6], [8, 10], [15, 18]])
        self.assertEqual(p10_merge_intervals([[1, 4], [4, 5]]), [[1, 5]])
        self.assertEqual(p10_merge_intervals([]), [])

    def test_p11(self):
        self.assertEqual(p11_product_except_self([1, 2, 3, 4]), [24, 12, 8, 6])
        self.assertEqual(p11_product_except_self([-1, 1, 0, -3, 3]), [0, 0, 9, 0, 0])
        self.assertEqual(p11_product_except_self([2, 3]), [3, 2])

    def test_p12(self):
        got = {tuple(item) for item in p12_subsets([1, 2])}
        self.assertEqual(got, {(), (1,), (2,), (1, 2)})
        self.assertEqual(p12_subsets([]), [[]])
        self.assertEqual(len(p12_subsets([1, 2, 3])), 8)

    def test_p13(self):
        self.assertEqual(list_values(p13_reverse_list(build_list([1, 2, 3]))), [3, 2, 1])
        self.assertIsNone(p13_reverse_list(None))
        self.assertEqual(list_values(p13_reverse_list(build_list([1]))), [1])

    def test_p14(self):
        merged = p14_merge_two_lists(build_list([1, 2, 4]), build_list([1, 3, 4]))
        self.assertEqual(list_values(merged), [1, 1, 2, 3, 4, 4])
        self.assertEqual(list_values(p14_merge_two_lists(None, build_list([0]))), [0])
        self.assertIsNone(p14_merge_two_lists(None, None))

    def test_p15(self):
        self.assertTrue(p15_has_cycle(build_cycle([3, 2, 0, -4], 1)))
        self.assertFalse(p15_has_cycle(build_list([1, 2])))
        self.assertFalse(p15_has_cycle(None))

    def test_p16(self):
        trie = Trie()
        trie.insert("apple")
        self.assertTrue(trie.search("apple"))
        self.assertFalse(trie.search("app"))
        self.assertTrue(trie.startsWith("app"))
        trie.insert("app")
        self.assertTrue(trie.search("app"))
        self.assertFalse(trie.startsWith("b"))

    def test_p17(self):
        self.assertEqual(p17_pivot_index([1, 7, 3, 6, 5, 6]), 3)
        self.assertEqual(p17_pivot_index([1, 2, 3]), -1)
        self.assertEqual(p17_pivot_index([2, 1, -1]), 0)

    def test_p18(self):
        self.assertAlmostEqual(p18_find_max_average([1, 12, -5, -6, 50, 3], 4), 12.75)
        self.assertAlmostEqual(p18_find_max_average([5], 1), 5.0)
        self.assertAlmostEqual(p18_find_max_average([0, 4, 0, 3, 2], 1), 4.0)

    def test_p19(self):
        self.assertEqual(p19_length_of_longest_substring("abcabcbb"), 3)
        self.assertEqual(p19_length_of_longest_substring("bbbbb"), 1)
        self.assertEqual(p19_length_of_longest_substring("pwwkew"), 3)
        self.assertEqual(p19_length_of_longest_substring(""), 0)

    def test_p20(self):
        self.assertEqual(p20_subarray_sum([1, 1, 1], 2), 2)
        self.assertEqual(p20_subarray_sum([1, 2, 3], 3), 2)
        self.assertEqual(p20_subarray_sum([1, -1, 0], 0), 3)

    def test_p21(self):
        self.assertTrue(p21_is_valid_parentheses("()[]{}"))
        self.assertFalse(p21_is_valid_parentheses("(]"))
        self.assertFalse(p21_is_valid_parentheses("([)]"))
        self.assertTrue(p21_is_valid_parentheses(""))

    def test_p22(self):
        self.assertEqual(p22_top_k_frequent([1, 1, 1, 2, 2, 3], 2), [1, 2])
        self.assertEqual(p22_top_k_frequent([1], 1), [1])
        self.assertEqual(p22_top_k_frequent([4, 4, 5, 5, 6], 2), [4, 5])

    def test_p23(self):
        self.assertEqual(p23_level_order(build_tree([3, 9, 20, None, None, 15, 7])), [[3], [9, 20], [15, 7]])
        self.assertEqual(p23_level_order(None), [])
        self.assertEqual(p23_level_order(build_tree([1])), [[1]])

    def test_p24(self):
        grid = [
            ["1", "1", "0", "0", "0"],
            ["1", "1", "0", "0", "0"],
            ["0", "0", "1", "0", "0"],
            ["0", "0", "0", "1", "1"],
        ]
        self.assertEqual(p24_num_islands(grid), 3)
        self.assertEqual(p24_num_islands([["1"]]), 1)
        self.assertEqual(p24_num_islands([]), 0)

    def test_p25(self):
        self.assertEqual(p25_two_sum_sorted([2, 7, 11, 15], 9), [1, 2])
        self.assertEqual(p25_two_sum_sorted([2, 3, 4], 6), [1, 3])
        self.assertEqual(p25_two_sum_sorted([-1, 0], -1), [1, 2])

    def test_p26(self):
        self.assertEqual(p26_daily_temperatures([73, 74, 75, 71, 69, 72, 76, 73]), [1, 1, 4, 2, 1, 1, 0, 0])
        self.assertEqual(p26_daily_temperatures([30, 40, 50, 60]), [1, 1, 1, 0])
        self.assertEqual(p26_daily_temperatures([30, 60, 90]), [1, 1, 0])

    def test_p27(self):
        self.assertEqual(p27_max_depth(build_tree([3, 9, 20, None, None, 15, 7])), 3)
        self.assertEqual(p27_max_depth(None), 0)
        self.assertEqual(p27_max_depth(build_tree([1, None, 2])), 2)

    def test_p28(self):
        self.assertEqual(p28_climb_stairs(2), 2)
        self.assertEqual(p28_climb_stairs(3), 3)
        self.assertEqual(p28_climb_stairs(1), 1)
        self.assertEqual(p28_climb_stairs(5), 8)


if __name__ == "__main__":
    unittest.main()
