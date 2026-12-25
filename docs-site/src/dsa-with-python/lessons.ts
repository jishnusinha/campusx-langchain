export type DayLesson = {
  day: number
  title: string
  subtitle: string
  recall: string
  core: { id: string; title: string; paragraphs: string[]; code?: { title: string; language?: string; classification?: string; code: string }[] }[]
  compare: { js: string; py: string; note: string }
  trace: { caption: string; headers: string[]; rows: string[][] }
  predict: { question: string; answer: string }
  debug: { prompt: string; answer: string }
  rewrite: { js: string; task: string; answer: string }
  exit: { prompt: string; answer: string }
  reference: string[]
}

export const dayLessons: DayLesson[] = [
  {
    day: 1,
    title: 'Day 1 — Think in Python',
    subtitle: 'Verify the interpreter, then practise binding, truthiness, slicing and two pointers.',
    recall: 'Write, without running it, the JavaScript you would use to trim strings and drop blanks. Then predict what Python does with the same list.',
    core: [
      {
        id: 'setup',
        title: 'Setup inside Day 1',
        paragraphs: [
          'This module was tested with Python 3.12.9. Confirm the interpreter, create a virtual environment, and run a script. No framework install is required today.',
          'On Windows PowerShell use python -m venv .venv then .\\.venv\\Scripts\\Activate.ps1. On macOS or Linux use source .venv/bin/activate. Install with python -m pip, not a bare pip that may point at another interpreter.',
        ],
        code: [
          {
            title: 'Verify and run',
            language: 'bash',
            classification: 'Standalone — Offline',
            code: 'python --version\npython -m venv .venv\npython -m pip install -r examples/dsa-with-python/requirements.txt\npython examples/dsa-with-python/run_capstone.py',
          },
        ],
      },
      {
        id: 'binding',
        title: 'Binding, None, truthiness and short circuit',
        paragraphs: [
          'A name binds to an object. Rebinding a name does not mutate the old object. None is a singleton, so identity checks use is None.',
          '[] is falsy in Python. In JavaScript, [] is truthy. and and or return one of the operands, not necessarily True or False. [] or "fallback" is "fallback". "ready" and 0 is 0.',
          'Negative floor division rounds toward minus infinity: -7 // 3 is -3, and -7 % 3 is 2. JavaScript remainder keeps the sign of the dividend.',
        ],
        code: [
          {
            title: 'Short circuit and floor division',
            code: 'print([] or "fallback")\nprint("ready" and 0)\nprint(-7 // 3, -7 % 3)',
          },
        ],
      },
      {
        id: 'aliasing',
        title: 'Aliasing, equality and loop names',
        paragraphs: [
          '== compares values. is compares identity. Two lists with the same items are equal and usually not the same object. JavaScript === is closer to a combined type-and-value check; it is not Python is.',
          'alias = original makes two names for one list. original[:] copies the outer list. After a for loop, the loop variable still exists in Python. In modern JavaScript, let is block-scoped.',
        ],
      },
      {
        id: 'two-pointers',
        title: 'Two pointers and a running minimum',
        paragraphs: [
          'A two-pointer walk keeps left and right indices and moves the side that cannot improve the answer. Reverse String swaps ends. Valid Palindrome skips junk.',
          'Best Time to Buy and Sell Stock keeps the cheapest price so far and the best later sale. That running minimum is the Day 1 preview of one-pass state.',
        ],
      },
    ],
    compare: {
      js: 'const kept = segments.map(s => s.trim()).filter(Boolean)\nconsole.log(Boolean([])) // true',
      py: 'kept = []\nfor segment in segments:\n    text = segment.strip()\n    if text:\n        kept.append(text)\nprint(bool([]))  # False\n# Compact equivalent after the loop is clear:\n# kept = [segment.strip() for segment in segments if segment.strip()]',
      note: 'JavaScript treats an empty array as truthy. Python does not. Filter after trim in both languages, but do not copy the Boolean([]) habit. Learn the loop first, then the comprehension.',
    },
    trace: {
      caption: 'Two-pointer reverse of ["h","e","l","l","o"]',
      headers: ['left', 'right', 'list'],
      rows: [
        ['0', '4', 'swap h/o → o,e,l,l,h'],
        ['1', '3', 'swap e/l → o,l,l,e,h'],
        ['2', '2', 'stop'],
      ],
    },
    predict: {
      question: 'What does print([] or "fallback", "ready" and 0) show?',
      answer: 'fallback 0. or returns the first truthy operand. and returns 0 because "ready" is truthy.',
    },
    debug: {
      prompt: 'A reverse function does chars = chars[::-1] and returns chars. The caller still sees the old list. Repair it.',
      answer: 'Mutate in place with swaps or chars.reverse(). A slice creates a new list and rebinds the local name.',
    },
    rewrite: {
      js: 'function minPrice(prices) {\n  let lowest = prices[0]\n  let best = 0\n  for (const price of prices) {\n    best = Math.max(best, price - lowest)\n    lowest = Math.min(lowest, price)\n  }\n  return best\n}',
      task: 'Rewrite the running-minimum profit scan in Python without Math.max.',
      answer: 'Use max and min, and return 0 for an empty list before reading prices[0].',
    },
    exit: {
      prompt: 'Write a two-pointer loop that reverses a list without slicing. State the auxiliary space.',
      answer: 'left, right = 0, len(chars) - 1; swap while left < right. Auxiliary space is O(1). The list itself is the output storage.',
    },
    reference: [
      'range stop values are exclusive. range(1, n+1) is the inclusive 1..n walk.',
      'Slicing copies. Negative indices count from the end.',
      'See /dsa-with-python/js-to-python for truthiness and equality traps.',
    ],
  },
  {
    day: 2,
    title: 'Day 2 — Collections and hashing',
    subtitle: 'Lists, dicts, sets, hashability and the lookup-before-insert habit.',
    recall: 'From memory, write a Python dict lookup that returns a default when a metadata key is missing.',
    core: [
      {
        id: 'collections',
        title: 'Lists, tuples, dicts and sets',
        paragraphs: [
          'A list is a mutable sequence. A tuple is a fixed sequence and can be a dict key only when every item is hashable. A dict maps hashable keys to values and remembers insertion order. A set tests membership; do not rely on a set for ranked order.',
          'JavaScript Map allows object keys by identity. Python requires hashability. A list cannot be a dict key. A tuple of lists still cannot, because the inner lists are unhashable.',
          'dict.get(key) returns None or a default. Direct indexing raises KeyError. That difference matters when metadata fields are optional.',
        ],
      },
      {
        id: 'shared-rows',
        title: 'Aliasing and independent matrix rows',
        paragraphs: [
          '[[0] * 3] * 3 repeats one inner list three times. Changing grid[0][0] changes every row. Build rows with [[0] * 3 for _ in range(3)].',
          'Unpacking and nested lists appear constantly in retrieval records: source, text = pair, then grouped.setdefault(source, []).append(text).',
        ],
      },
      {
        id: 'hashing',
        title: 'Frequency maps and Two Sum order',
        paragraphs: [
          'Contains Duplicate is a set walk. Two Sum stores value → index. Look up target - value before inserting the current index so a value cannot pair with itself.',
          'Group Anagrams needs a canonical key. A 26-count tuple is hashable. A list of counts is not.',
        ],
      },
    ],
    compare: {
      js: 'const seen = new Set(nums)\nconst map = new Map()\nmap.set(nums[i], i)',
      py: 'seen = set(nums)\nindex_of = {}\nindex_of[nums[i]] = i',
      note: 'A Python set drops duplicates and is the membership tool. A dict is the index map. Object key order is not the tool for Two Sum.',
    },
    trace: {
      caption: 'Two Sum on [3, 3] with target 6',
      headers: ['i', 'value', 'need', 'map before insert', 'action'],
      rows: [
        ['0', '3', '3', '{}', 'miss, store 3 → 0'],
        ['1', '3', '3', '{3: 0}', 'hit, return [0, 1]'],
      ],
    },
    predict: {
      question: 'grid = [[0] * 2] * 2; grid[0][0] = 9. What is grid?',
      answer: '[[9, 0], [9, 0]]. Both rows are the same list.',
    },
    debug: {
      prompt: 'A Two Sum loop inserts nums[i] first, then looks up the complement, and returns [1, 1] for [3, 2, 4], 6. Repair the order.',
      answer: 'Look up first. Insert only after the miss. Index 1 should pair with index 2, not with itself.',
    },
    rewrite: {
      js: 'const groups = {}\nfor (const word of words) {\n  const key = [...word].sort().join("")\n  ;(groups[key] ||= []).push(word)\n}',
      task: 'Rewrite grouping with a Python dict and a hashable key.',
      answer: 'Use a count tuple or "".join(sorted(word)) as the key and setdefault.',
    },
    exit: {
      prompt: 'Justify lookup-before-insert in Two Sum and repair a shared-row matrix.',
      answer: 'Lookup first so an element cannot use its own index. Build each matrix row with a comprehension so rows are independent lists.',
    },
    reference: [
      'setdefault, | merge, frozenset and copy.deepcopy live on the reference pages.',
      'Counter and defaultdict are Day 2 tools; plain dict.get is enough for the first pass.',
      'See /syntax-guide/python#python-defaultdict-counter and /syntax-guide/python#python-dict-get-setdefault.',
    ],
  },
  {
    day: 3,
    title: 'Day 3 — Functions, transformations and algorithm patterns',
    subtitle: 'Arguments, sorting keys, comprehensions, binary search, intervals and recursion.',
    recall: 'Predict the dict built from [("doc1", 0.9), ("doc2", 0.7), ("doc1", 0.6)] with score >= 0.7.',
    core: [
      {
        id: 'functions',
        title: 'Parameters, returns and mutable defaults',
        paragraphs: [
          'A function returns None unless you return a value. Positional and keyword arguments bind by name. A default list is created once, so def add(item, bucket=[]) leaks state. Use None and allocate inside.',
          'sorted returns a new list. list.sort sorts in place and returns None. JavaScript numeric sort needs a comparator; Python uses key=.',
        ],
      },
      {
        id: 'model-lesson',
        title: 'Model lesson: score dict from retrieval rows',
        paragraphs: [
          'results = [("doc1", 0.9), ("doc2", 0.7), ("doc1", 0.6)]. The explicit loop unpacks each tuple, tests the score, and assigns. The last row is skipped, so doc1 stays 0.9.',
          'JavaScript can filter then Object.fromEntries for these string keys. After the loop is clear, the compact equivalent is {doc_id: score for doc_id, score in results if score >= 0.7}.',
          'If you remove the condition, doc1 becomes 0.6 and keeps its original insertion position. Maximum score per ID cannot initialize unseen keys to 0 when scores may be negative.',
          'Average time is O(n). Extra space is O(u) for u retained unique keys. Retrieval deduplication and hash-map interview questions use the same move.',
        ],
        code: [
          {
            title: 'Threshold dict and max per ID',
            code: 'results = [("doc1", 0.9), ("doc2", 0.7), ("doc1", 0.6)]\nscores = {}\nfor doc_id, score in results:\n    if score >= 0.7:\n        scores[doc_id] = score\nprint(scores)\n# Compact equivalent after the loop is clear:\n# scores = {doc_id: score for doc_id, score in results if score >= 0.7}',
          },
        ],
      },
      {
        id: 'patterns',
        title: 'Binary search, intervals, products and subsets',
        paragraphs: [
          'Binary search keeps a closed interval and discards half after each comparison. Merge Intervals sorts by start; touching endpoints merge in this course.',
          'Product of Array Except Self writes prefix products, then multiplies suffix products. Subsets use choose, recurse, undo, and copy the path.',
        ],
      },
    ],
    compare: {
      js: 'const scores = Object.fromEntries(results.filter(([, score]) => score >= 0.7))\nnums.sort((a, b) => a - b)',
      py: 'scores = {doc_id: score for doc_id, score in results if score >= 0.7}\nordered = sorted(nums)',
      note: 'Python sorted uses natural order or a key. JavaScript sort without a comparator converts values to strings.',
    },
    trace: {
      caption: 'Score comprehension, including the skipped last row',
      headers: ['row', 'kept?', 'dict after row'],
      rows: [
        ['("doc1", 0.9)', 'yes', '{doc1: 0.9}'],
        ['("doc2", 0.7)', 'yes', '{doc1: 0.9, doc2: 0.7}'],
        ['("doc1", 0.6)', 'no', '{doc1: 0.9, doc2: 0.7}'],
      ],
    },
    predict: {
      question: 'What dict remains after the threshold comprehension?',
      answer: '{"doc1": 0.9, "doc2": 0.7}. The last row is skipped.',
    },
    debug: {
      prompt: 'A ranking helper calls pairs.sort(...) and returns pairs[:k]. The caller later sees a mutated list. Repair it.',
      answer: 'Use sorted(pairs, key=...) and slice the new list. Do not mutate the input.',
    },
    rewrite: {
      js: 'docs.filter(d => d.score >= 0.7).map(d => d.id)',
      task: 'Rewrite the filter-map as a Python comprehension.',
      answer: '[doc["id"] for doc in docs if doc["score"] >= 0.7]',
    },
    exit: {
      prompt: 'Write a ranking function that does not mutate the input, then trace one recursive subsets call.',
      answer: 'Return sorted(pairs, key=lambda item: (-item[1], item[0]))[:k]. A subsets call either skips the current number or appends it, recurses, then pops.',
    },
    reference: [
      '*args, **kwargs, map/filter/reduce, itertools and closure late binding are optional reading.',
      'See /syntax-guide/python#python-sort-lambda and /syntax-guide/python#python-comprehensions.',
    ],
  },
  {
    day: 4,
    title: 'Day 4 — Classes, typing and framework syntax',
    subtitle: 'List nodes, identity, decorators, TypedDict, Pydantic and a tiny pipe.',
    recall: 'Explain the difference between two ListNode objects that both store val=1.',
    core: [
      {
        id: 'classes',
        title: 'ListNode, self and identity',
        paragraphs: [
          '__init__ stores instance attributes on self. Two nodes with the same val are equal only if you define equality; identity is still distinct.',
          'Reverse Linked List rewires next pointers. A pointer diagram should show prev, current and next before each assignment.',
        ],
      },
      {
        id: 'typing',
        title: 'Hints, TypedDict, Annotated and Pydantic',
        paragraphs: [
          'A type hint does not validate input. TypedDict describes a dict shape for checkers. Pydantic BaseModel validates at runtime. Field constraints reject an out-of-range rating.',
          'This lab tests Pydantic 2.x. Frameworks such as LangChain read annotations as metadata. Python itself does not run that policy.',
        ],
      },
      {
        id: 'decorators-pipe',
        title: 'Decorators and a tiny pipe',
        paragraphs: [
          '@decorator is shorthand for func = decorator(func). A callable object implements __call__.',
          'A tiny Runnable with invoke and __or__ can make uppercase | exclaim turn "hello" into "HELLO!". Real LCEL also handles batching, async and richer types. The toy only shows evaluation order: left, then right.',
        ],
      },
    ],
    compare: {
      js: 'class Node {\n  constructor(val) { this.val = val; this.next = null }\n}\nconst pipe = (f, g) => x => g(f(x))',
      py: 'class ListNode:\n    def __init__(self, val=0, next=None):\n        self.val = val\n        self.next = next\n\nchain = uppercase | exclaim',
      note: 'JavaScript constructors use this. Python methods receive self. The pipe is a Python __or__ overload, not a language built-in for functions.',
    },
    trace: {
      caption: 'Reverse 1 → 2 → 3',
      headers: ['current', 'next saved', 'rewire', 'prev after'],
      rows: [
        ['1', '2', '1.next = None', '1'],
        ['2', '3', '2.next = 1', '2'],
        ['3', 'None', '3.next = 2', '3'],
      ],
    },
    predict: {
      question: 'node_a = ListNode(1); node_b = ListNode(1). What is node_a is node_b, and node_a.val == node_b.val?',
      answer: 'False, then True. Identity differs. The stored integers compare equal.',
    },
    debug: {
      prompt: 'A reverse loop does current.next = prev before saving current.next. The tail is lost. Repair the order.',
      answer: 'Save nxt = current.next first, then rewire, then advance prev and current.',
    },
    rewrite: {
      js: 'const review = { title: "ok", rating: 4 }\nif (review.rating < 1 || review.rating > 5) throw new Error("rating")',
      task: 'Rewrite the check as a Pydantic model.',
      answer: 'Use BaseModel and Field(ge=1, le=5). Instantiating with rating 9 raises ValidationError.',
    },
    exit: {
      prompt: 'Explain instance identity, a decorator and a pipe expression without importing LangChain.',
      answer: 'Identity is the object, not the field values. A decorator replaces a function with the wrapper result. A | B builds a new runnable that invokes A, then B.',
    },
    reference: [
      'Inheritance, super, property, generics and __ror__ are optional.',
      'See /syntax-guide/python#python-classes, /syntax-guide/python#python-pydantic and /syntax-guide/lcel#lcel-pipe.',
    ],
  },
  {
    day: 5,
    title: 'Day 5 — Practical Python, NumPy and sliding windows',
    subtitle: 'Files, generators, cosine similarity, prefix sums and windows.',
    recall: 'Write a generator that yields JSON objects from a local JSONL file.',
    core: [
      {
        id: 'practical',
        title: 'Imports, paths, context managers and JSONL',
        paragraphs: [
          'pathlib.Path joins paths without hand-written separators. with open(...) closes the file even when parsing fails. JSONL is one JSON value per line.',
          'A generator yields one record at a time. A malformed line should raise with its 1-based line number. The async variation in the lab is deterministic and local.',
        ],
      },
      {
        id: 'numpy',
        title: 'Shapes, broadcasting and cosine similarity',
        paragraphs: [
          'A matrix of n rows and d columns has shape (n, d). Row norms with keepdims=True have shape (n, 1) and divide each row. Cosine is the dot product of unit vectors. argsort ranks scores; this course breaks remaining ties by ID.',
          'A zero vector has norm 0. Define its normalized form as zeros so the score is 0. Test floating values with a tolerance.',
        ],
      },
      {
        id: 'windows',
        title: 'Prefix sums and windows',
        paragraphs: [
          'A prefix array turns a range sum into prefix[r] - prefix[l]. A fixed window of length k updates by adding the incoming value and subtracting the outgoing value.',
          'A variable window grows on the right and shrinks on the left when a constraint breaks. Subarray Sum Equals K uses prefix frequencies. Seed {0: 1} so a prefix that already equals k is counted. Negative numbers break a simple grow-only window.',
        ],
      },
    ],
    compare: {
      js: 'const norms = matrix.map(row => Math.hypot(...row))\nconst unit = matrix.map((row, i) => row.map(x => x / (norms[i] || 1)))',
      py: 'norms = np.linalg.norm(matrix, axis=1, keepdims=True)\nunit = np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms != 0)',
      note: 'NumPy broadcasting replaces the inner JavaScript loops. keepdims keeps the divisor aligned with rows.',
    },
    trace: {
      caption: 'Prefix counts for [1, -1, 0], k = 0',
      headers: ['value', 'prefix', 'need prefix-k', 'count added', 'map after'],
      rows: [
        ['start', '0', '', '', '{0: 1}'],
        ['1', '1', '1', '0', '{0: 1, 1: 1}'],
        ['-1', '0', '0', '1', '{0: 2, 1: 1}'],
        ['0', '0', '0', '2', '{0: 3, 1: 1}'],
      ],
    },
    predict: {
      question: 'Why does a norm of shape (n, 1) work for row normalization?',
      answer: 'Each row is length d. A column of n norms broadcasts across the d columns of that row.',
    },
    debug: {
      prompt: 'A subarray-sum counter starts with an empty map and misses the prefix that equals k at the first index. Repair the seed.',
      answer: 'Start with {0: 1}. That represents the empty prefix before any value.',
    },
    rewrite: {
      js: 'let best = 0, start = 0, last = new Map()\nfor (let i = 0; i < s.length; i++) { /* shrink when s[i] repeats */ }',
      task: 'Rewrite the unique-substring window in Python.',
      answer: 'Keep a dict of last indices. If the repeat is inside the window, move start to last[char] + 1.',
    },
    exit: {
      prompt: 'Explain why norms of shape (n, 1) work and why prefix counts start with {0: 1}.',
      answer: '(n, 1) broadcasts across columns. {0: 1} counts subarrays that start at index 0 and already sum to k.',
    },
    reference: [
      'Packages, logging, yield from, asyncio.gather and Euclidean distance are optional.',
      'See /syntax-guide/python#python-files-jsonl, /syntax-guide/numpy#numpy-broadcast-normalize and /syntax-guide/numpy#numpy-similarity.',
    ],
  },
  {
    day: 6,
    title: 'Day 6 — Interview toolkit',
    subtitle: 'Stacks, queues, heaps, BFS, DFS and bounded top-k.',
    recall: 'Name the structure you would use for matching brackets, level-order tree walk, and best k scores.',
    core: [
      {
        id: 'structures',
        title: 'Stack, deque and heapq',
        paragraphs: [
          'A list is a stack: append and pop from the right. collections.deque pops from the left in O(1). list.pop(0) shifts every remaining item.',
          'heapq is a min-heap. For top-k scores, keep a heap of size k and evict the current worst item. Wrap unorderable payloads so the heap never compares them.',
        ],
      },
      {
        id: 'search',
        title: 'BFS and DFS',
        paragraphs: [
          'BFS uses a queue and marks a node when it is enqueued. That visit-on-enqueue rule stops a cycle from exploding the queue.',
          'DFS uses a stack or recursion. Number of Islands marks a cell when entered, then walks four directions. Recursion depth can fail on a huge grid; an explicit stack is the repair.',
        ],
      },
      {
        id: 'previews',
        title: 'Monotonic stack and climbing stairs',
        paragraphs: [
          'Daily Temperatures keeps unresolved indices on a decreasing stack. Climbing Stairs uses ways(n) = ways(n-1) + ways(n-2). Both appear in tomorrow\'s mock without pattern labels.',
        ],
      },
    ],
    compare: {
      js: 'const queue = [start]\nwhile (queue.length) {\n  const node = queue.shift()\n}',
      py: 'from collections import deque\nqueue = deque([start])\nnode = queue.popleft()',
      note: 'JavaScript shift is the slow analogue of list.pop(0). Use deque.popleft in Python.',
    },
    trace: {
      caption: 'BFS from plan with a cycle back to plan',
      headers: ['queue', 'visit', 'enqueued'],
      rows: [
        ['[plan]', 'plan', 'search'],
        ['[search]', 'search', 'rank'],
        ['[rank]', 'rank', 'plan already seen'],
      ],
    },
    predict: {
      question: 'What visit order does A12 produce for plan → search → rank → plan?',
      answer: 'plan, search, rank. The cycle does not enqueue plan again.',
    },
    debug: {
      prompt: 'A BFS marks nodes only when they are dequeued. A cycle enqueues the start node many times. Repair the mark.',
      answer: 'Add the neighbor to seen when you enqueue it.',
    },
    rewrite: {
      js: 'const stack = []\nfor (const ch of s) {\n  if ("([{".includes(ch)) stack.push(ch)\n  else if (stack.pop() !== pair[ch]) return false\n}',
      task: 'Rewrite Valid Parentheses in Python.',
      answer: 'Use a list as the stack and a dict of closers to openers. The stack must be empty at the end.',
    },
    exit: {
      prompt: 'Choose a stack, queue or heap for brackets, level order, and best k scores. Justify time and space.',
      answer: 'Stack for brackets, O(n) time and space. Queue for level order, O(n). Size-k heap for scores, O(n log k) time and O(k) extra space.',
    },
    reference: [
      'The full template collection, including union-find and Dijkstra, lives on /dsa-with-python/templates.',
      'Python integers do not overflow. Recursion depth and slicing cost still matter.',
    ],
  },
  {
    day: 7,
    title: 'Day 7 — Read, build and interview',
    subtitle: 'Decode site snippets, finish the offline capstone, then sit a mock interview.',
    recall: 'Without opening yesterday\'s notes, name the visit-on-enqueue rule and the Two Sum lookup order.',
    core: [
      {
        id: 'decoder',
        title: 'A13 closed-book decoder',
        paragraphs: [
          'Spend 35 minutes on four verified excerpts. For each, name the input, output, intermediate values and a failure case.',
          'Annotated[list[str], operator.add] is metadata. The type checker sees list[str]. LangGraph uses operator.add as the reducer. Source: /langgraph/foundations#ch-32. The printed sorted result is [\'A\', \'B\'].',
          '@tool turns multiply into a tool. The typed arguments become a schema. A bare function has no schema. Source: /tool-calling#binding. multiply.invoke({"a": 3, "b": 10}) is 30.',
          'RunnableParallel builds context and question. RunnablePassthrough keeps the original question. Source: /rag-project#lcel. This course marks the excerpt as an adaptation of that chain.',
          'Recall@k = relevant retrieved / total known relevant. Gold {A, C} and results [A, B, D] give 1/2. Duplicate IDs count once. Zero relevant documents make the ratio undefined. Source: /advanced-rag/production#ch-25.',
        ],
      },
      {
        id: 'capstone-brief',
        title: 'A14 capstone brief',
        paragraphs: [
          'Build an offline retrieval pipeline with the starter in examples/dsa-with-python/starters/capstone_starter.py. Ranking unit is a chunk. Evaluation unit is a parent document after deduplication.',
          'The corpus uses fictional dock and lab facts, plus one no-match query. The endpoint is a grounded prompt or ABSTAIN. This pipeline does not generate an LLM answer. Lexical overlap misses synonyms.',
        ],
      },
    ],
    compare: {
      js: 'function recallAtK(gold, retrieved, k) {\n  const hits = new Set(retrieved.slice(0, k).filter(id => gold.has(id)))\n  return hits.size / gold.size\n}',
      py: 'def recall_at_k(gold, retrieved, k):\n    unique = []\n    for item in retrieved[:k]:\n        if item not in unique:\n            unique.append(item)\n    gold_ids = set(gold)\n    if not gold_ids:\n        raise ValueError("empty gold")\n    hits = 0\n    for item in unique:\n        if item in gold_ids:\n            hits += 1\n    return hits / len(gold_ids)',
      note: 'Both versions must define the empty-gold case. This course raises ValueError rather than dividing by zero.',
    },
    trace: {
      caption: 'Capstone query "copper coil sample tray"',
      headers: ['chunk', 'parent', 'score'],
      rows: [
        ['lab-1#0', 'lab-1', '0.577'],
        ['lab-2#0', 'lab-2', '0.577'],
      ],
    },
    predict: {
      question: 'What does the no-match query "orbital mango treaty" return?',
      answer: 'No positive hits and a prompt that starts with ABSTAIN.',
    },
    debug: {
      prompt: 'A recall helper counts lab-1 twice because two chunks share that parent. Repair the unit of evaluation.',
      answer: 'Deduplicate parent IDs before intersecting with the gold set.',
    },
    rewrite: {
      js: 'const prompt = hits.map(hit => `[${hit.id}] ${hit.text}`).join("\\n")',
      task: 'Rewrite the source-labelled prompt, including the abstain branch.',
      answer: 'If hits is empty, return the ABSTAIN sentence. Otherwise join labelled chunk lines.',
    },
    exit: {
      prompt: 'Score the attempt, list weak topics, and open the matching earlier anchors.',
      answer: 'Use the 100-point rubric on this page. A high total still needs remediation links for any weak skill area.',
    },
    reference: [
      'Mock questions hide pattern names until you mark an attempt.',
      'Optional retries after the timer do not change the required 225-minute budget.',
    ],
  },
]
