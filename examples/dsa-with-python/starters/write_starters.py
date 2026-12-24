from pathlib import Path

ROOT = Path(__file__).resolve().parent

STUBS = {
    "a01.py": "def filter_transcripts(segments):\n    raise NotImplementedError\n",
    "a02.py": "def build_prompt(chunks):\n    raise NotImplementedError\n",
    "a03.py": "def filter_docs(docs, field, expected):\n    raise NotImplementedError\n",
    "a04.py": "def group_chunks(chunks):\n    raise NotImplementedError\n",
    "a05.py": "def format_docs(retrieved_docs):\n    raise NotImplementedError\n",
    "a06.py": "def rank_pairs(pairs, k):\n    raise NotImplementedError\n",
    "a07.py": "class TinyRunnable:\n    def invoke(self, value):\n        raise NotImplementedError\n",
    "a08.py": "def validate_review(payload):\n    raise NotImplementedError\n",
    "a09.py": "def stream_jsonl(path):\n    raise NotImplementedError\n",
    "a10.py": "def rank_vectors(query, matrix, ids, k):\n    raise NotImplementedError\n",
    "a11.py": "def top_k_chunks(chunks, k):\n    raise NotImplementedError\n",
    "a12.py": "def bfs_workflow(graph, start):\n    raise NotImplementedError\n",
    "a13.py": "# Write the four decoder answers in comments after you attempt them.\n",
    "p01.py": "def fizz_buzz(n):\n    raise NotImplementedError\n",
    "p02.py": "def is_palindrome(s):\n    raise NotImplementedError\n",
    "p03.py": "def max_profit(prices):\n    raise NotImplementedError\n",
    "p04.py": "def reverse_string(chars):\n    raise NotImplementedError\n",
    "p05.py": "def contains_duplicate(nums):\n    raise NotImplementedError\n",
    "p06.py": "def two_sum(nums, target):\n    raise NotImplementedError\n",
    "p07.py": "def group_anagrams(words):\n    raise NotImplementedError\n",
    "p08.py": "def is_anagram(s, t):\n    raise NotImplementedError\n",
    "p09.py": "def binary_search(nums, target):\n    raise NotImplementedError\n",
    "p10.py": "def merge_intervals(intervals):\n    raise NotImplementedError\n",
    "p11.py": "def product_except_self(nums):\n    raise NotImplementedError\n",
    "p12.py": "def subsets(nums):\n    raise NotImplementedError\n",
    "p13.py": "def reverse_list(head):\n    raise NotImplementedError\n",
    "p14.py": "def merge_two_lists(a, b):\n    raise NotImplementedError\n",
    "p15.py": "def has_cycle(head):\n    raise NotImplementedError\n",
    "p16.py": "class Trie:\n    def insert(self, word):\n        raise NotImplementedError\n    def search(self, word):\n        raise NotImplementedError\n    def startsWith(self, prefix):\n        raise NotImplementedError\n",
    "p17.py": "def pivot_index(nums):\n    raise NotImplementedError\n",
    "p18.py": "def find_max_average(nums, k):\n    raise NotImplementedError\n",
    "p19.py": "def length_of_longest_substring(s):\n    raise NotImplementedError\n",
    "p20.py": "def subarray_sum(nums, k):\n    raise NotImplementedError\n",
    "p21.py": "def is_valid_parentheses(s):\n    raise NotImplementedError\n",
    "p22.py": "def top_k_frequent(nums, k):\n    raise NotImplementedError\n",
    "p23.py": "def level_order(root):\n    raise NotImplementedError\n",
    "p24.py": "def num_islands(grid):\n    raise NotImplementedError\n",
}

for name, body in STUBS.items():
    (ROOT / name).write_text(body, encoding="utf-8")
print(f"wrote {len(STUBS)} starters")
