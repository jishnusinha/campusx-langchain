import { writeFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const lab = (file) => `examples/dsa-with-python/${file}`

function item(row) {
  const [id, day, kind, format, minutes, title, pattern, statement, sample, expected, hint, extra = {}] = row
  return {
    id,
    day,
    kind,
    format,
    minutes,
    title,
    pattern,
    hidePatternInMock: day === 7 && kind === 'dsa',
    statement,
    contract: extra.contract ?? 'See the starter signature. Keep input and output types identical to the tests.',
    constraints: extra.constraints ?? 'Use the sample sizes from the day page. Prefer a linear or linearithmic solution when the statement allows it.',
    sample,
    expected,
    reasoning: extra.reasoning ?? 'Name the state you carry, the stop condition, and the value you return.',
    simpleApproach: extra.simple ?? 'Start with the direct scan or nested check, then keep only the state the nested check recomputes.',
    simpleCost: extra.simpleCost ?? 'The naive version is usually quadratic or allocates an extra copy.',
    improvedApproach: extra.improved ?? 'Use the pattern named on the day page after you have traced the sample by hand.',
    invariant: extra.invariant ?? 'After each step, the kept state is sufficient to finish the remaining input.',
    trace: extra.trace ?? `Trace the sample ${sample} until you reach ${expected}.`,
    complexity: extra.complexity ?? 'State time and auxiliary space with the input variables named.',
    edges: extra.edges ?? 'Empty input, a single item, and a tie or duplicate where the contract mentions one.',
    debugTip: extra.debugTip ?? 'Print the intermediate state for the sample before changing the algorithm.',
    spoken: extra.spoken ?? `I would restate the contract, walk the sample, then code ${title} and test the edge cases.`,
    hint,
    starterFile: lab(extra.starter ?? `starters/${id.toLowerCase()}.py`),
    solutionFile: lab(kind === 'dsa' ? 'dsa_lab/dsa.py' : id === 'A13' ? 'dsa_lab/a13.py' : id === 'A14' ? 'dsa_lab/capstone.py' : 'dsa_lab/ai.py'),
    testsFile: lab(kind === 'dsa' ? 'tests/test_dsa.py' : id === 'A14' ? 'tests/test_capstone.py' : 'tests/test_ai.py'),
    lessonLink: `/dsa-with-python/day-${day}#${id.toLowerCase()}`,
    related: extra.related ?? ['/dsa-with-python/practice'],
  }
}

const rows = [
  ['A01', 1, 'ai', 'independent', 15, 'Filter empty transcript segments', 'linear scan', 'Keep segments that remain after trimming and number them from 1.', '["  hello ", "", "  ", "world"]', '[(1, "hello"), (2, "world")]', 'Increment the counter only when you keep a row.'],
  ['A02', 1, 'ai', 'independent', 20, 'Build a multiline context prompt', 'join', 'Join source IDs and text. Return an explicit sentence when the list is empty.', '[("s1", "alpha")]', 'A header plus [s1] alpha', 'Handle the empty list before join.'],
  ['P01', 1, 'dsa', 'independent', 20, 'Fizz Buzz', 'linear scan', 'Label 1..n with Fizz, Buzz or FizzBuzz.', 'n = 15', 'The last label is FizzBuzz', 'Test divisibility by 15 first.'],
  ['P02', 1, 'dsa', 'independent', 20, 'Valid Palindrome', 'two pointers', 'Ignore non-alphanumeric characters and case. Digits count.', '"A man, a plan, a canal: Panama"', 'true', 'Skip junk from both ends.'],
  ['P03', 1, 'dsa', 'guided-trace', 10, 'Best Time to Buy and Sell Stock', 'running minimum', 'Buy once and sell later. Return the best profit or 0.', '[7, 1, 5, 3, 6, 4]', '5', 'Keep the cheapest price so far.'],
  ['P04', 1, 'dsa', 'completion', 10, 'Reverse String in place', 'two pointers', 'Reverse a character list in place.', '["h","e","l","l","o"]', '["o","l","l","e","h"]', 'Swap ends; do not rebind the name to a slice.'],
  ['A03', 2, 'ai', 'independent', 20, 'Filter documents by metadata', 'dict lookup', 'Keep documents whose metadata field equals the expected value. Missing metadata is a miss.', 'lang == en with a missing field', 'Only the matching document', 'Use dict.get on metadata, then on the field.'],
  ['A04', 2, 'ai', 'independent', 20, 'Group chunks by source', 'hash map', 'Group chunk texts by source and preserve each source\'s input order.', 'a, b, a', '{a: [first, third], b: [second]}', 'Append to a list stored under the source key.'],
  ['P05', 2, 'dsa', 'independent', 20, 'Contains Duplicate', 'hash set', 'Return true if any value appears at least twice.', '[1, 2, 3, 1]', 'true', 'A set membership test is enough.'],
  ['P06', 2, 'dsa', 'independent', 20, 'Two Sum', 'hash map', 'Return two distinct indices whose values add to target. Duplicate values are allowed.', '[3, 3], 6', '[0, 1]', 'Look up the complement before inserting the current value.'],
  ['P07', 2, 'dsa', 'guided-trace', 10, 'Group Anagrams', 'canonical key', 'Group words that share the same letter counts.', '["eat","tea","tan","ate","nat","bat"]', 'Three groups', 'Use a 26-count tuple as the key.'],
  ['P08', 2, 'dsa', 'completion', 10, 'Valid Anagram', 'frequency counts', 'Return true when two strings have the same character counts.', '"anagram", "nagaram"', 'true', 'Compare Counter objects or a 26-slot array.'],
  ['A05', 3, 'ai', 'independent', 20, 'Reconstruct format_docs', 'attribute access', 'Join page_content from mock Document objects. Plain dictionaries must fail.', 'two mock documents', '"alpha\\n\\nbeta"', 'Read doc.page_content, not doc["page_content"].', { related: ['/rag-project#lcel'] }],
  ['A06', 3, 'ai', 'independent', 20, 'Rank score pairs', 'stable sort key', 'Sort by descending score, then ascending ID. k = 0 returns []. Do not mutate the input.', '[("b", 0.4), ("a", 0.9), ("c", 0.9)], k=2', '[("a", 0.9), ("c", 0.9)]', 'sorted(..., key=lambda item: (-score, id)).'],
  ['P09', 3, 'dsa', 'independent', 20, 'Binary Search', 'binary search', 'Return the index of target in a sorted list, or -1.', '[-1,0,3,5,9,12], 9', '4', 'Keep the search interval closed: lo <= hi.'],
  ['P10', 3, 'dsa', 'independent', 20, 'Merge Intervals', 'sort and sweep', 'Merge overlapping intervals. Touching endpoints merge.', '[[1,4],[4,5]]', '[[1,5]]', 'Sort by start, then extend the last end when start <= last end.'],
  ['P11', 3, 'dsa', 'guided-trace', 10, 'Product of Array Except Self', 'prefix suffix', 'Return products of all other values without division.', '[1,2,3,4]', '[24,12,8,6]', 'Write prefix products, then multiply suffix products from the right.'],
  ['P12', 3, 'dsa', 'completion', 10, 'Subsets', 'backtracking', 'Return every subset. Copy the path when you record it.', '[1,2]', '[[],[1],[2],[1,2]] in any order', 'Choose, recurse, undo, and append path[:].'],
  ['A07', 4, 'ai', 'independent', 20, 'Tiny Runnable pipe', 'dunder methods', 'Implement invoke, __call__ and __or__ so uppercase | exclaim maps hello to HELLO!.', '"hello"', '"HELLO!"', '__or__ should return a new runnable that calls left then right.'],
  ['A08', 4, 'ai', 'independent', 20, 'Validate a review with Pydantic', 'runtime validation', 'Validate title, rating 1..5 and sentiment. Reject rating 9. Contrast TypedDict.', '{"title":"ok","rating":4,"sentiment":"pos"}', 'The same dict after model_dump', 'A type hint alone does not reject rating 9.'],
  ['P13', 4, 'dsa', 'independent', 20, 'Reverse Linked List', 'pointer rewrite', 'Reverse a singly linked list and return the new head.', '1 -> 2 -> 3', '3 -> 2 -> 1', 'Save next, point current.next at prev, then advance.'],
  ['P14', 4, 'dsa', 'independent', 20, 'Merge Two Sorted Lists', 'dummy head', 'Merge two sorted lists by splicing nodes.', '[1,2,4] and [1,3,4]', '[1,1,2,3,4,4]', 'A dummy head avoids a special first insert.'],
  ['P15', 4, 'dsa', 'guided-trace', 10, 'Linked List Cycle', 'slow and fast', 'Return true if the list has a cycle.', 'cycle at index 1', 'true', 'Move slow by one and fast by two.'],
  ['P16', 4, 'dsa', 'completion', 10, 'Implement Trie', 'tree of maps', 'Support insert, search and startsWith.', 'insert apple', 'search apple true, search app false, startsWith app true', 'Mark end only after the last character.'],
  ['A09', 5, 'ai', 'independent', 20, 'Stream JSONL records', 'generator', 'Yield parsed objects. Raise with the 1-based line number of a malformed line. Include a deterministic async variation.', 'ok.jsonl and malformed.jsonl', 'Two records, or ValueError mentioning line 2', 'Enumerate from 1 and wrap json.loads.'],
  ['A10', 5, 'ai', 'independent', 20, 'Rank vectors by cosine similarity', 'numpy', 'Normalize safely, score, and rank by descending score then ascending ID. Handle k bounds, empty input and zero vectors.', 'query [1, 0] against four rows', 'IDs ordered by cosine, ties by ID', 'Use keepdims=True so norms have shape (n, 1).'],
  ['P17', 5, 'dsa', 'independent', 20, 'Find Pivot Index', 'prefix sums', 'Return the leftmost index where left sum equals right sum, or -1.', '[1,7,3,6,5,6]', '3', 'Right sum is total - left - nums[i].'],
  ['P18', 5, 'dsa', 'independent', 20, 'Maximum Average Subarray I', 'fixed window', 'Return the maximum average of any contiguous subarray of length k.', '[1,12,-5,-6,50,3], k=4', '12.75', 'Add the incoming value and subtract the outgoing value.'],
  ['P19', 5, 'dsa', 'guided-trace', 10, 'Longest Substring Without Repeating Characters', 'variable window', 'Return the length of the longest substring with unique characters.', '"abcabcbb"', '3', 'Move start to lastIndex[char] + 1 when the repeat is inside the window.'],
  ['P20', 5, 'dsa', 'completion', 10, 'Subarray Sum Equals K', 'prefix frequencies', 'Count subarrays whose sum equals k. Negatives are allowed.', '[1, -1, 0], 0', '3', 'Seed the map with {0: 1} before the scan.'],
  ['A11', 6, 'ai', 'independent', 20, 'Bounded heap of retrieved chunks', 'heap', 'Keep the best k chunks. Break score ties by ascending ID. Payloads may be unorderable.', 'four chunks, k=2', 'The two highest scores, then ID order', 'Store a wrapper so the heap never compares payloads.'],
  ['A12', 6, 'ai', 'independent', 20, 'BFS over a branching workflow', 'bfs', 'Visit a workflow graph with a cycle. Mark nodes when you enqueue them.', 'plan -> search -> rank -> plan', '["plan", "search", "rank"]', 'A seen set at enqueue time prevents a second visit.'],
  ['P21', 6, 'dsa', 'independent', 20, 'Valid Parentheses', 'stack', 'Return true when brackets close in the correct order.', '"()[]{}"', 'true', 'Push openers. A closer must match the top.'],
  ['P22', 6, 'dsa', 'independent', 20, 'Top K Frequent Elements', 'heap or sort', 'Return the k most frequent values. Break frequency ties by ascending value.', '[1,1,1,2,2,3], k=2', '[1, 2]', 'Count first, then rank by (-count, value).'],
  ['P23', 6, 'dsa', 'guided-trace', 10, 'Binary Tree Level Order Traversal', 'bfs', 'Return node values level by level.', '[3,9,20,null,null,15,7]', '[[3],[9,20],[15,7]]', 'The queue length at the start of a level is the level width.'],
  ['P24', 6, 'dsa', 'completion', 10, 'Number of Islands', 'dfs', 'Count 4-connected islands of "1" cells.', 'the 4x5 sample grid', '3', 'Mark a cell when you enter it, then walk four directions.'],
  ['A13', 7, 'ai', 'decoder', 35, 'Closed-book snippet decoder', 'reading', 'Explain four verified site snippets: Annotated reducer, @tool, RunnableParallel with passthrough, and Recall@k.', 'The four excerpts on Day 7', 'Inputs, outputs, intermediate values and failure cases', 'LangGraph reads reducer metadata. A tool is not a bare function. Passthrough keeps the question. Duplicate IDs count once.', { starter: 'starters/a13.py', related: ['/langgraph/foundations#ch-32', '/tool-calling#binding', '/rag-project#lcel', '/advanced-rag/production#ch-25'] }],
  ['A14', 7, 'ai', 'capstone', 75, 'Offline retrieval capstone', 'retrieval', 'Load, chunk, vectorize, rank, prompt or abstain, and score document-level Recall@k.', 'fixtures/corpus.jsonl', 'A grounded prompt or ABSTAIN, plus tests', 'Ranking unit is a chunk. Evaluation unit is a parent document after deduplication.', { starter: 'starters/capstone_starter.py' }],
  ['P25', 7, 'dsa', 'timed', 15, 'Two Sum II', 'two pointers', 'Sorted input. Return 1-based indices of the pair that sums to target.', '[2,7,11,15], 9', '[1, 2]', 'Move the left pointer when the sum is too small.', { starter: 'starters/day7.py' }],
  ['P26', 7, 'dsa', 'timed', 25, 'Daily Temperatures', 'monotonic stack', 'For each day, return how many days until a warmer temperature, or 0.', '[73,74,75,71,69,72,76,73]', '[1,1,4,2,1,1,0,0]', 'Keep unresolved indices on a decreasing stack.', { starter: 'starters/day7.py' }],
  ['P27', 7, 'dsa', 'timed', 20, 'Maximum Depth of Binary Tree', 'dfs', 'Return the number of nodes on the longest root-to-leaf path.', '[3,9,20,null,null,15,7]', '3', 'Empty tree depth is 0.', { starter: 'starters/day7.py' }],
  ['P28', 7, 'dsa', 'timed', 20, 'Climbing Stairs', 'recurrence', 'You can climb 1 or 2 steps. Return the number of distinct ways to reach n.', 'n = 5', '8', 'ways(n) = ways(n-1) + ways(n-2).', { starter: 'starters/day7.py' }],
]

const catalog = rows.map(item)
const out = resolve(dirname(fileURLToPath(import.meta.url)), '../src/dsa-with-python/exercises.json')
writeFileSync(out, JSON.stringify(catalog, null, 2))
console.log(`Wrote ${catalog.length} exercises`)
