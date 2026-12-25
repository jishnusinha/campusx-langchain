# Lesson 1 — Python Foundations for RAG Coding

**Module:** Python Refresher for AI Engineering

**Audience:** Experienced JavaScript developers who are new to Python.

**Goal:** Read, explain and independently write the Python patterns used in RAG interviews and later LangGraph examples.

**Scope:** The four completed learning sessions in Python foundations, culminating in Reciprocal Rank Fusion (RRF). NumPy, LangChain APIs, typed LangGraph state and advanced graph workflows belong to later lessons.

**Prerequisites:** Basic JavaScript programming knowledge and Python 3.11 or newer. No API key, LangChain, NumPy, database, internet connection or paid service is needed for any runnable example in this lesson.

> Use this as a revision notebook, not a general Python textbook. For each concept: connect it to JavaScript, predict the output, run the example, examine the intermediate value, and then write the code from a blank file. Prefer explicit loops until you understand them; learn compact expressions afterward. The RAG terminology here is included only to explain what the code is doing.

## Learning roadmap

| Part | Focus | Interview milestone |
| --- | --- | --- |
| Part 1 | Collections, dictionaries, loops, comprehensions and tuple unpacking | Filter documents by metadata or score |
| Part 2 | Strings, sets, functions and local variables | Implement a keyword-overlap retriever |
| Part 3 | Sorting, lambda functions, slicing and defaults | Write a robust Top-K function |
| Part 4 | enumerate, zip, dictionary accumulation and deduplication | Merge ranked retrieval results correctly |
| RRF capstone | Apply all four parts together | Independently implement Reciprocal Rank Fusion |

### How to revise

- First read the input and output contract: what data type enters, and what data type leaves?
- Trace a tiny example by hand before looking at the implementation.
- Run a self-contained snippet in a Python file or notebook.
- Solve each practice problem before reading its hint and solution.
- Test repeated calls, changed inputs, boundary values and empty inputs.
- Explain the code aloud in JavaScript terms, then write it again without referring to the source.

### Local setup

Check that the interpreter is available. Save code into a file such as lesson1.py and execute it.

```bash title="Check the interpreter and run a script"
python --version
python lesson1.py
```

If the executable is called python3 on your machine, use python3 instead. All Python examples marked Standalone — Offline can be copied into an empty file and run independently. Illustrative excerpts demonstrate a specific idea or a deliberately incorrect approach and are not standalone scripts. Expected outputs are teaching examples; set display order and floating-point representations can vary.

---

## Part 1 — Collections, data shapes and loops

### Part 1.1 — JavaScript objects and Python dictionaries

A dictionary is a mapping from hashable keys to values. In RAG, a document record often contains its ID, text and metadata.

```javascript title="JavaScript document object"
const doc = {
  id: "hr-26",
  text: "India employees receive 20 leave days",
  year: 2026
};

console.log(doc.id);
```

```python title="Python document dictionary" class="Standalone — Offline"
doc = {
    "id": "hr-26",
    "text": "India employees receive 20 leave days",
    "year": 2026,
}

print(doc["id"])
# Expected: hr-26
assert doc["id"] == "hr-26"
```

| JavaScript | Python | Meaning |
| --- | --- | --- |
| `const doc = ...` | `doc = ...` | Bind a name to a value; Python has no const or let keyword here |
| `doc.id` | `doc["id"]` | Access a dictionary value |
| `console.log(value)` | `print(value)` | Display a value |
| Curly braces delimit blocks | Indentation delimits blocks | Whitespace defines Python's function, loop and conditional bodies |
| `null` or `undefined` | `None` | Represents absence; Python has no separate undefined value |

Python dictionaries can use non-string hashable keys too. We quote string keys in document dictionaries because they are actual string values, not JavaScript object-literal shorthand identifiers. Dot access is for attributes on objects, not arbitrary dictionary keys. Later, a LangChain Document object has attributes such as doc.page_content; a plain dictionary uses doc["text"].

### Part 1.2 — Optional keys, get and truthiness

Direct access with a missing key raises KeyError. Use get when a metadata field is optional.

```python title="Read optional metadata safely" class="Standalone — Offline"
doc = {"id": "hr-26", "year": 2026}
print(doc.get("source", "unknown"))
print(doc.get("source"))
# Expected: unknown, then None

try:
    print(doc["source"])
except KeyError:
    print("Missing source")
# Expected: Missing source

assert doc.get("source", "unknown") == "unknown"
assert doc.get("source") is None
```

The closest JavaScript pattern is doc.source ?? "unknown" when the value is missing. One difference matters: Python dict.get(key, default) uses the default only when the key is absent, not when a present value is None. JavaScript's nullish coalescing also replaces null.

```python title="Missing key versus present None" class="Standalone — Offline"
record = {"source": None}
assert record.get("source", "unknown") is None
assert record.get("missing", "unknown") == "unknown"

hits = []
if not hits:
    print("No retrieval hits")
# Expected: No retrieval hits
```

In JavaScript, Boolean([]) is true. In Python, an empty list, empty dictionary, empty set and empty string are falsy. In retrieval code, if not hits is a concise empty-result check. Do not mistake an actual score of zero for missing data when a None check is intended; use is None when testing specifically for None.

### Part 1.3 — The four collections

| Python collection | Example | JS mental model | RAG use |
| --- | --- | --- | --- |
| list | `["A", "B", "C"]` | Array | Ordered retrieval results |
| dict | `{"id": "A", "score": 0.9}` | Object or Map | Metadata and accumulated scores |
| tuple | `("A", 0.9)` | Fixed record or readonly tuple | ID-score pair |
| set | `{"A", "B"}` | Set | Membership tests and unique tokens |

A list is ordered and mutable. A dictionary maps keys to values and preserves insertion order in modern Python. A tuple is ordered and cannot have its slots reassigned, although mutable objects inside a tuple can still change. A set contains unique hashable values and does not promise insertion order. That distinction becomes crucial for ranked retrieval.

```python title="Recognize collection shapes" class="Standalone — Offline"
ids = ["A", "B", "C"]
doc = {"id": "A", "score": 0.9}
hit = ("A", 0.9)
seen = {"A", "B"}

print(type(ids).__name__)
print(type(doc).__name__)
print(type(hit).__name__)
print(type(seen).__name__)
# Expected: list, dict, tuple, set (each on a separate line)

assert isinstance(ids, list)
assert isinstance(doc, dict)
assert isinstance(hit, tuple)
assert isinstance(seen, set)
```

### Part 1.4 — Nested data structures and indexing

A common input is a list of dictionaries.

```python title="Inspect nested document records" class="Standalone — Offline"
docs = [
    {"id": "hr-26", "text": "India employees receive 20 leave days", "year": 2026},
    {"id": "hr-25", "text": "India employees receive 15 leave days", "year": 2025},
    {"id": "eng-e403", "text": "E403 means permission failure", "year": 2026},
]

print(type(docs).__name__)
print(type(docs[0]).__name__)
print(docs[0]["id"])
# Expected: list, dict, hr-26

assert isinstance(docs[0], dict)
assert docs[0]["id"] == "hr-26"
```

| Expression | Shape | Example value |
| --- | --- | --- |
| `docs` | list of dict | All three documents |
| `docs[0]` | dict | First document |
| `docs[0]["id"]` | str | hr-26 |
| `docs[0]["year"]` | int | 2026 |

Type-tracing is a habit worth developing now. It later prevents confusion between list[Document], PromptValue, AIMessage, str and graph-state dictionaries.

### Part 1.5 — Filtering documents with an ordinary loop

Task: collect the IDs of all documents from 2026.

```javascript title="JavaScript: filter using a loop"
const ids = [];
for (const doc of docs) {
  if (doc.year === 2026) {
    ids.push(doc.id);
  }
}
```

```python title="Python: filter using an explicit loop" class="Standalone — Offline"
docs = [
    {"id": "hr-26", "year": 2026},
    {"id": "hr-25", "year": 2025},
    {"id": "eng-e403", "year": 2026},
]
ids = []

for doc in docs:
    if doc["year"] == 2026:
        ids.append(doc["id"])

print(ids)
# Expected: ['hr-26', 'eng-e403']
assert ids == ["hr-26", "eng-e403"]
```

Read the loop as: for each document in docs, check its year; if it matches, add its ID to the result list. Unlike JavaScript, Python append returns None, not the new length. Do not assign ids = ids.append(...).

| Iteration | Year | Decision | ids afterward |
| --- | --- | --- | --- |
| hr-26 | 2026 | Append | ["hr-26"] |
| hr-25 | 2025 | Skip | ["hr-26"] |
| eng-e403 | 2026 | Append | ["hr-26", "eng-e403"] |

### Part 1.6 — List comprehensions

Once the ordinary loop is familiar, express the same transformation compactly.

```javascript title="JavaScript: filter and map"
const ids = docs
  .filter(doc => doc.year === 2026)
  .map(doc => doc.id);
```

```python title="Python: list comprehension" class="Standalone — Offline"
docs = [
    {"id": "hr-26", "year": 2026},
    {"id": "hr-25", "year": 2025},
    {"id": "eng-e403", "year": 2026},
]
ids = [
    doc["id"]
    for doc in docs
    if doc["year"] == 2026
]
assert ids == ["hr-26", "eng-e403"]
print(ids)
```

The grammar is [expression for item in iterable if condition]. Read it in execution order: iterate, filter, then evaluate the expression. The condition is optional. If you cannot explain it, go back to an explicit loop.

### Part 1.7 — Tuples and unpacking

Many retrieval algorithms produce a document ID and score together.

```javascript title="JavaScript destructuring"
const hit = ["hr-26", 0.95];
const [documentId, score] = hit;
```

```python title="Python tuple unpacking" class="Standalone — Offline"
hit = ("hr-26", 0.95)
document_id, score = hit
assert document_id == "hr-26"
assert score == 0.95

hits = [
    ("hr-26", 0.95),
    ("hr-25", 0.72),
    ("eng-e403", 0.30),
]
for document_id, score in hits:
    print(document_id, score)
# Expected:
# hr-26 0.95
# hr-25 0.72
# eng-e403 0.3
```

Unpacking assigns values in order. The number of target variables must match the tuple length unless you use a starred target. If you see a pair formatted as (score, document_id) instead of (document_id, score), the meaning of item[0] and item[1] changes. Always inspect the shape.

### Part 1 practice — Filter by score

**Exercise:** Given retrieval results, return a list of document IDs whose scores are greater than or equal to 0.8. Preserve the existing order. Do not merely print individual IDs.

**Starter data:**

```python title="Practice 1 input" class="Standalone — Offline"
hits = [
    ("doc-a", 0.92),
    ("doc-b", 0.45),
    ("doc-c", 0.81),
    ("doc-d", 0.30),
]
# Target: ["doc-a", "doc-c"]
```

**Hint:** Create an empty list. Unpack the pair inside the loop. Check the score and append the ID.

#### Part 1 practice solution — Explicit loop

```python title="Practice 1 solution" class="Standalone — Offline"
def filter_hits(hits, threshold=0.8):
    result = []
    for doc_id, score in hits:
        if score >= threshold:
            result.append(doc_id)
    return result

hits = [
    ("doc-a", 0.92),
    ("doc-b", 0.45),
    ("doc-c", 0.81),
    ("doc-d", 0.30),
]
assert filter_hits(hits) == ["doc-a", "doc-c"]
assert filter_hits([("boundary", 0.8)]) == ["boundary"]
assert filter_hits([]) == []
print(filter_hits(hits))
```

#### Part 1 practice solution — Compact version

```python title="Practice 1 comprehension variant" class="Standalone — Offline"
def filter_hits(hits, threshold=0.8):
    return [
        doc_id
        for doc_id, score in hits
        if score >= threshold
    ]

assert filter_hits([("A", 0.9), ("B", 0.8), ("C", 0.7)]) == ["A", "B"]
```

A first attempt printed doc_id and checked score > 0.8. The loop and unpacking were correct, but it did not build a reusable list, and it would wrongly exclude a score exactly equal to 0.8. Always test the boundary shown in the specification.

---

## Part 2 — Strings, sets and reusable retrieval functions

### Part 2.1 — String processing for retrieval

The toy lexical retriever splits a question and documents into lowercase words. This normalization is deliberately simple.

```javascript title="JavaScript string processing"
const question = "What is E403 Permission Failure";
const tokens = question.trim().toLowerCase().split(/\s+/);
console.log(tokens);
```

```python title="Python string processing" class="Standalone — Offline"
question = "What is E403 Permission Failure"
lowercase = question.lower()
tokens = lowercase.split()

print(lowercase)
print(tokens)
# Expected: what is e403 permission failure
# ['what', 'is', 'e403', 'permission', 'failure']

assert tokens == ["what", "is", "e403", "permission", "failure"]
```

| JavaScript | Python | Purpose |
| --- | --- | --- |
| `text.toLowerCase()` | `text.lower()` | Case normalization |
| `text.toUpperCase()` | `text.upper()` | Uppercase |
| `text.trim()` | `text.strip()` | Remove surrounding whitespace |
| `text.split(/\s+/)` | `text.split()` | Tokenize on whitespace (empty input is handled differently) |
| `text.includes("E403")` | `"E403" in text` | Substring membership |
| `text.startsWith("E")` | `text.startswith("E")` | Prefix check |
| `text.length` | `len(text)` | Length (JS counts UTF-16 units; Python counts code points) |
| `words.join(" ")` | `" ".join(words)` | Join strings with a separator |

Python split() without an argument groups runs of whitespace and drops leading or trailing whitespace; JavaScript's split(" ") does not do this. Python str.join requires strings, unlike JavaScript's coercing array join.

```python title="Pack individual words into context" class="Standalone — Offline"
words = ["permission", "failure"]
context = " ".join(words)
assert context == "permission failure"
assert "E403?" in "E403? permission"
assert "E403?" != "E403"
print(context)
```

This simple tokenizer does not strip punctuation: "E403?" and "E403" become different tokens. A real retrieval tokenizer needs an appropriate consistent normalization policy for query and documents. Do not confuse this word splitting with an LLM tokenizer.

### Part 2.2 — Sets and set operations

A set removes duplicate entries and helps test membership. An empty set is set(), whereas {} is an empty dictionary.

```python title="Set basics" class="Standalone — Offline"
tokens = set(["rag", "ai", "rag"])
empty_set = set()
empty_dict = {}

assert tokens == {"rag", "ai"}
assert isinstance(empty_set, set)
assert isinstance(empty_dict, dict)
assert "rag" in tokens

print(sorted(tokens))
# Expected: ['ai', 'rag']; use sorting only for a deterministic display.
```

Consider a query containing "e403" and "permission", and a document containing both plus other words.

```python title="Intersection, union and difference" class="Standalone — Offline"
query_tokens = {"e403", "permission"}
doc_tokens = {"e403", "means", "permission", "failure"}

common = query_tokens & doc_tokens
all_words = query_tokens.union(doc_tokens)
query_only = query_tokens - doc_tokens

assert common == {"e403", "permission"}
assert all_words == {"e403", "permission", "means", "failure"}
assert query_only == set()

print(sorted(common))
print(len(common))
# Expected: ['e403', 'permission'] and 2
```

Set intersection uses &, union can use the union() method or the pipe operator, and difference uses -. These Python operators mean different things for other types. Here we use intersection to count distinct matching words, not term frequency.

```javascript title="JavaScript equivalent of set intersection"
const queryTokens = new Set(["e403", "permission"]);
const docTokens = new Set(["e403", "means", "permission", "failure"]);
const common = [...queryTokens].filter(token => docTokens.has(token));
const score = common.length;
```

### Part 2.3 — Define a reusable function

```python title="Keyword overlap as a function" class="Standalone — Offline"
def overlap(query, text):
    q = set(query.lower().split())
    d = set(text.lower().split())
    return len(q & d)

score = overlap("E403 permission", "E403 means permission failure")
print(score)
assert score == 2
assert overlap("RAG", "rag uses retrieval") == 1
assert overlap("RAG", "graphs manage state") == 0
```

def declares a function; the colon introduces an indented body. query and text are parameters. Calling overlap passes arguments. return transfers the computed value back to the caller. Without an explicit return of a value, a Python function returns None.

### Part 2.4 — Build a tiny lexical retriever

Input: question string plus a document list. Output: ordered list of (document_id, matching_word_count) tuples for positive-scoring documents. At this stage, results are in corpus order; ranking comes later.

```python title="Simple keyword retriever" class="Standalone — Offline"
docs = [
    {"id": "A", "text": "India employees receive leave days"},
    {"id": "B", "text": "E403 means permission failure"},
    {"id": "C", "text": "E404 means resource not found"},
]

def retrieve(question, docs):
    query_tokens = set(question.lower().split())
    hits = []

    for doc in docs:
        doc_tokens = set(doc["text"].lower().split())
        score = len(query_tokens & doc_tokens)

        if score > 0:
            hits.append((doc["id"], score))

    return hits

result = retrieve("E403 permission", docs)
print(result)
# Expected: [('B', 2)]
assert result == [("B", 2)]
assert retrieve("leave days", docs) == [("A", 2)]
assert retrieve("unknown", docs) == []
```

Dry run for query "E403 permission":

| Document ID | Matching words | Score | hits after iteration |
| --- | --- | --- | --- |
| A | None | 0 | [] |
| B | e403, permission | 2 | [("B", 2)] |
| C | None | 0 | [("B", 2)] |

This is lexical matching for teaching, not semantic vector retrieval. It has no embeddings or generation step. The point is to understand function inputs, transformations, data shapes and returned results.

### Part 2.5 — print versus return

```python title="A printed result is not a returned result" class="Standalone — Offline"
def wrong():
    hits = ["A", "B"]
    print(hits)

def correct():
    hits = ["A", "B"]
    return hits

result = wrong()
assert result is None

result = correct()
assert result == ["A", "B"]
print(result)
```

In an AI pipeline, another component must consume the returned value. A print statement is for inspection, not data handoff. This later applies to LCEL runnables and LangGraph nodes that return state updates.

### Part 2.6 — Function scope and repeat-call bugs

A key mistake to avoid is computing request-specific data outside the function.

```python title="Incorrect: query and result list captured from outside" class="Illustrative Excerpt"
question = "rag uses"
q_set = set(question.lower().split())
retrieved_docs = []

def retrieve(question, docs):
    for doc in docs:
        t = doc["text"].lower().split()
        if len(q_set & set(t)) >= 2:
            retrieved_docs.append(doc)
    return retrieved_docs
```

Three problems:

- The passed question is ignored; q_set was computed from an earlier external question.
- retrieved_docs belongs to the outer scope; repeat calls append into the same list. Earlier results may also change because they refer to that same list.
- append(doc) returns whole dictionaries rather than the requested ID-score tuples.

Analogy for a JavaScript developer: this is like defining an array outside an Express request handler, pushing results into that same array for every request, and accidentally leaking old results into a later response. In Python, mutating an outer list with append does not require the global keyword, which makes this bug easy to miss. Rebinding a name is a separate operation.

> Rule: request-specific accumulators and derived values must be created inside the function. Pass dependencies as parameters. Return the result instead of relying on print or global state. A corpus can be a shared read-only dependency, but the per-request result list should not be shared.

### Part 2 practice — Retrieve documents with at least two matching words

**Exercise:** Write retrieve(question, docs) that lowercases and splits the question and each document, converts them to sets, calculates matching-word counts, keeps score >= 2 and returns (doc_id, score) pairs. Do not use external question-derived state or a global results list.

```python title="Practice 2 input" class="Standalone — Offline"
docs = [
    {"id": "A", "text": "rag uses retrieval"},
    {"id": "B", "text": "langgraph manages state"},
    {"id": "C", "text": "rag uses embeddings"},
]
question = "rag uses"
# Target: [("A", 2), ("C", 2)]
```

**Hint:** Use set, lower, split, set intersection, len and append. Initialize both q_set and the hits list inside retrieve, and return hits after the loop.

#### Part 2 practice solution

```python title="Practice 2 solution with repeat-call tests" class="Standalone — Offline"
def retrieve(question, docs):
    q_set = set(question.lower().split())
    retrieved_docs = []

    for doc in docs:
        t = set(doc["text"].lower().split())
        score = len(q_set & t)

        if score >= 2:
            retrieved_docs.append((doc["id"], score))

    return retrieved_docs

docs = [
    {"id": "A", "text": "rag uses retrieval"},
    {"id": "B", "text": "langgraph manages state"},
    {"id": "C", "text": "rag uses embeddings"},
]
first = retrieve("rag uses", docs)
second = retrieve("langgraph state", docs)

assert first == [("A", 2), ("C", 2)]
assert second == [("B", 2)]
assert first == [("A", 2), ("C", 2)]  # First result is unchanged.
assert retrieve("rag uses", docs) == first
assert retrieve("nothing matches", docs) == []
assert retrieve("rag uses", []) == []
print(first)
```

**Interview check:** Why pass docs as a parameter? The function can be reused with different corpora and tested without depending on a particular global list.

---

## Part 3 — Sorting, lambda functions and Top-K

### Part 3.1 — sorted versus list.sort

```javascript title="JavaScript: numeric sort without changing the source"
const scores = [0.4, 0.9, 0.2, 0.8];
const ranked = [...scores].sort((a, b) => b - a);
```

```python title="Python: sorted returns a new list" class="Standalone — Offline"
scores = [0.4, 0.9, 0.2, 0.8]
ranked = sorted(scores, reverse=True)

assert ranked == [0.9, 0.8, 0.4, 0.2]
assert scores == [0.4, 0.9, 0.2, 0.8]
print(ranked)

result = scores.sort()
assert result is None
assert scores == [0.2, 0.4, 0.8, 0.9]
```

| Operation | Mutates input? | Return value |
| --- | --- | --- |
| Python sorted(items) | No | New sorted list |
| Python items.sort() | Yes | None |
| JavaScript items.sort(compareFn) | Yes | Sorted original array |
| JavaScript copied array sort | No, if a copy is sorted | Sorted copy |

Python sorts ascending by default. reverse=True requests descending order. For numeric values, Python does not use JavaScript's default lexicographic array sort.

### Part 3.2 — Named key function and callbacks

We need to sort ID-score tuples using the score rather than the document ID.

```python title="Sort tuples using a named key function" class="Standalone — Offline"
hits = [
    ("doc-a", 0.45),
    ("doc-b", 0.92),
    ("doc-c", 0.81),
]

def get_score(item):
    return item[1]

ranked = sorted(hits, key=get_score, reverse=True)
print(ranked)
assert ranked == [("doc-b", 0.92), ("doc-c", 0.81), ("doc-a", 0.45)]
```

Passing key=get_score passes the function itself, without calling it. sorted calls the key function for each item and compares the resulting keys. Do not write key=get_score() because that attempts to call the function immediately without an item. The same callback principle will later appear in builder.add_node("retrieve", retrieve) in LangGraph.

### Part 3.3 — Lambda expressions

A lambda is a small anonymous function containing a single expression. Its expression result is returned implicitly.

```javascript title="JavaScript anonymous function and comparison"
const getScore = item => item[1];
const ranked = [...hits].sort((a, b) => getScore(b) - getScore(a));
```

```python title="Replace the named key function with a lambda" class="Standalone — Offline"
hits = [("doc-a", 0.45), ("doc-b", 0.92), ("doc-c", 0.81)]
ranked = sorted(hits, key=lambda item: item[1], reverse=True)
assert ranked == [("doc-b", 0.92), ("doc-c", 0.81), ("doc-a", 0.45)]
print(ranked)
```

JavaScript sort accepts a comparator that compares two items. Python key receives one item and produces a sortable value. That is the main mental shift.

### Part 3.4 — Multiple keys and deterministic tie-breaking

Requirements: higher score first; when scores are equal, alphabetical document ID first.

```python title="Multi-key sorting: readable version" class="Standalone — Offline"
hits = [
    ("doc-c", 0.90),
    ("doc-b", 0.75),
    ("doc-a", 0.90),
]

def ranking_key(item):
    doc_id = item[0]
    score = item[1]
    return (-score, doc_id)

ranked = sorted(hits, key=ranking_key)
assert ranked == [("doc-a", 0.90), ("doc-c", 0.90), ("doc-b", 0.75)]
print(ranked)
```

| Original tuple | Sort key | Meaning |
| --- | --- | --- |
| ("doc-c", 0.90) | (-0.90, "doc-c") | Primary negative score; secondary ID |
| ("doc-b", 0.75) | (-0.75, "doc-b") | Smaller original score is later |
| ("doc-a", 0.90) | (-0.90, "doc-a") | Equal score; alphabetically before doc-c |

Python sorts the tuple lexicographically: first element, then the second on a tie. Negating the score gives descending score order while preserving ascending ID order.

```python title="Multi-key sorting: compact interview pattern" class="Standalone — Offline"
hits = [("doc-c", 0.90), ("doc-b", 0.75), ("doc-a", 0.90)]
ranked = sorted(hits, key=lambda item: (-item[1], item[0]))
assert ranked == [("doc-a", 0.90), ("doc-c", 0.90), ("doc-b", 0.75)]
```

Do not use reverse=True with key=lambda item: (item[1], item[0]) for this requirement; it also reverses alphabetical ties. Python's sort is stable, but explicit ID tie-breaking prevents order from depending on the input order when scores tie.

### Part 3.5 — Slicing and Top-K

Python slicing uses an exclusive stop index. Sequence indexing starts at zero.

```python title="Slicing ranked results" class="Standalone — Offline"
ranked = [
    ("doc-a", 0.90),
    ("doc-c", 0.90),
    ("doc-b", 0.75),
    ("doc-d", 0.30),
]
k = 2
assert ranked[:k] == [("doc-a", 0.90), ("doc-c", 0.90)]
assert ranked[1:3] == [("doc-c", 0.90), ("doc-b", 0.75)]
assert ranked[-1] == ("doc-d", 0.30)
assert ranked[-2:] == [("doc-b", 0.75), ("doc-d", 0.30)]
assert ranked[:0] == []
assert ranked[:20] == ranked
print(ranked[:k])
```

| Syntax | Meaning |
| --- | --- |
| `items[:k]` | First k items for nonnegative k |
| `items[1:3]` | Index 1 up to, but not including, index 3 |
| `items[2:]` | From index 2 onward |
| `items[-1]` | Last item (fails for an empty list) |
| `items[-2:]` | Last two items |
| `items[::-1]` | Reversed copy |

JavaScript's ranked.slice(0, k) corresponds to ranked[:k]. A negative k has a different slicing meaning; a real Top-K function should reject negative k rather than silently use it as a negative index.

### Part 3.6 — Default parameters and upgrading the retriever

```python title="Retrieve positive hits and return the top K" class="Standalone — Offline"
def retrieve(question, docs, k=2):
    if k < 0:
        raise ValueError("k must be nonnegative")
    q_set = set(question.lower().split())
    hits = []

    for doc in docs:
        t = set(doc["text"].lower().split())
        score = len(q_set & t)
        if score > 0:
            hits.append((doc["id"], score))

    ranked = sorted(hits, key=lambda item: (-item[1], item[0]))
    return ranked[:k]

docs = [
    {"id": "A", "text": "rag uses retrieval"},
    {"id": "B", "text": "langgraph manages state"},
    {"id": "C", "text": "rag uses embeddings"},
]
assert retrieve("rag uses retrieval", docs) == [("A", 3), ("C", 2)]
assert retrieve("rag uses retrieval", docs, k=1) == [("A", 3)]
assert retrieve("rag uses retrieval", docs, k=0) == []
print(retrieve("rag uses retrieval", docs, k=1))
```

A default value such as k=2 means callers can omit k. A keyword argument such as k=1 overrides the default. The output of retrieve is a list of tuples, not a model answer. Use scalar defaults for k and thresholds. Avoid mutable defaults such as def f(items=[]) because the same list is reused across calls.

### Part 3 practice — Implement Top-K with threshold and ties

**Exercise:** Implement top_k(hits, k=3, threshold=0.8). Keep scores greater than or equal to the threshold, order by descending score and alphabetical ID on ties, return at most k tuples, and leave the original list unchanged. Assume threshold is numeric and k is a nonnegative integer.

```python title="Practice 3 input" class="Standalone — Offline"
hits = [
    ("doc-c", 0.85),
    ("doc-b", 0.90),
    ("doc-a", 0.90),
    ("doc-d", 0.40),
    ("doc-e", 0.70),
]
# top_k(hits) -> [("doc-a", 0.90), ("doc-b", 0.90), ("doc-c", 0.85)]
# top_k(hits, k=1) -> [("doc-a", 0.90)]
# top_k(hits, threshold=0.95) -> []
```

**Hint:** Use a fresh filtered_hits list inside the function. After filtering, use sorted with a tuple key. Finally slice the sorted list. Try at least two different calls.

#### Part 3 practice solution — Readable version

```python title="Practice 3 solution with boundary and repeat-call tests" class="Standalone — Offline"
def top_k(hits, k=3, threshold=0.8):
    if k < 0:
        raise ValueError("k must be nonnegative")

    filtered_hits = []
    for hit in hits:
        if hit[1] >= threshold:
            filtered_hits.append(hit)

    ranked = sorted(
        filtered_hits,
        key=lambda item: (-item[1], item[0]),
    )
    return ranked[:k]

hits = [
    ("doc-c", 0.85),
    ("doc-b", 0.90),
    ("doc-a", 0.90),
    ("doc-d", 0.40),
    ("doc-e", 0.70),
]
original = hits[:]

assert top_k(hits) == [("doc-a", 0.90), ("doc-b", 0.90), ("doc-c", 0.85)]
assert top_k(hits, k=1) == [("doc-a", 0.90)]
assert top_k(hits, threshold=0.95) == []
assert top_k(hits, k=0) == []
assert top_k([("boundary", 0.8)]) == [("boundary", 0.8)]
assert top_k([]) == []
assert hits == original
print(top_k(hits))
```

#### Part 3 practice solution — Comprehension variant

```python title="Practice 3 compact variant" class="Standalone — Offline"
def top_k(hits, k=3, threshold=0.8):
    if k < 0:
        raise ValueError("k must be nonnegative")
    filtered = [hit for hit in hits if hit[1] >= threshold]
    ranked = sorted(filtered, key=lambda item: (-item[1], item[0]))
    return ranked[:k]

assert top_k([("C", 0.9), ("A", 0.9), ("B", 0.4)], k=1) == [("A", 0.9)]
```

#### Part 3 — Mistakes to revisit

One first attempt created sorted_hits = [] outside top_k, used def top_k(hits, k, threshold), filtered and sorted, then returned ranked without slicing.

- Move the accumulator inside the function, otherwise a second call includes old filtered hits.
- Use the supplied k parameter to limit the result; a test with k=1 makes this bug visible.
- Preserve the requested defaults, allowing top_k(hits) as a valid call.
- Name intermediate objects accurately: filtered_hits is not sorted until sorted is called.
- A single successful example is not enough. Test changed thresholds, empty input, zero k, ties and immutability.

---

## Part 4 — Iteration, accumulation and order-preserving deduplication

### Part 4.1 — enumerate

RRF uses one-based ranks. enumerate supplies both a counter and the item.

```javascript title="JavaScript: iterate with an index"
ranking.forEach((doc, index) => {
  console.log(index + 1, doc);
});
```

```python title="enumerate and tuple unpacking" class="Standalone — Offline"
ranking = ["A", "B", "C"]

for rank, doc_id in enumerate(ranking, start=1):
    print(rank, doc_id)
# Expected: 1 A, 2 B, 3 C (one pair per line)

assert list(enumerate(ranking)) == [(0, "A"), (1, "B"), (2, "C")]
assert list(enumerate(ranking, start=1)) == [(1, "A"), (2, "B"), (3, "C")]
```

The default counter begins at 0. The start parameter changes the counter, not the items being iterated. enumerate returns a lazy iterator producing tuples, which is why for rank, doc_id in enumerate(...) works.

### Part 4.2 — zip

zip pairs items from two or more sequences by position. This pattern returns ID-score tuples and will be useful for dot products in the next lesson.

```javascript title="JavaScript: pair the IDs and scores"
const hits = ids.map((id, i) => [id, scores[i]]);
```

```python title="zip pairs two collections" class="Standalone — Offline"
ids = ["doc-a", "doc-b", "doc-c"]
scores = [0.92, 0.81, 0.45]

hits = list(zip(ids, scores))
assert hits == [("doc-a", 0.92), ("doc-b", 0.81), ("doc-c", 0.45)]

for doc_id, score in zip(ids, scores):
    print(doc_id, score)

assert list(zip(["A", "B"], [0.8])) == [("A", 0.8)]
```

zip returns an iterator. By default, it stops when the shortest iterable ends, which can silently lose data when lengths differ. If equal lengths are required, use zip(..., strict=True) in Python 3.10+ or check lengths explicitly.

```python title="Reject mismatched lengths" class="Standalone — Offline"
try:
    list(zip(["A", "B"], [0.8], strict=True))
except ValueError:
    print("Mismatched lengths")
else:
    raise AssertionError("Expected a length mismatch")
```

### Part 4.3 — Dictionary accumulation with get

Task: count how many times each document is encountered.

```javascript title="JavaScript: dictionary accumulation"
const counts = {};
for (const id of hits) {
  counts[id] = (counts[id] ?? 0) + 1;
}
```

```python title="Python: accumulate counts" class="Standalone — Offline"
hits = ["A", "B", "A", "C", "B", "A"]
counts = {}

for doc_id in hits:
    counts[doc_id] = counts.get(doc_id, 0) + 1

print(counts)
assert counts == {"A": 3, "B": 2, "C": 1}
```

Read counts[doc_id] = counts.get(doc_id, 0) + 1 as: fetch the old value, use zero if the key is absent, increase the value, and assign it back.

| Encountered ID | Old count | New count | counts |
| --- | --- | --- | --- |
| A | 0 | 1 | {"A": 1} |
| B | 0 | 1 | {"A": 1, "B": 1} |
| A | 1 | 2 | {"A": 2, "B": 1} |
| C | 0 | 1 | {"A": 2, "B": 1, "C": 1} |
| B | 1 | 2 | {"A": 2, "B": 2, "C": 1} |
| A | 2 | 3 | {"A": 3, "B": 2, "C": 1} |

A closely related method is setdefault: initialize a missing value and return the existing or newly-created value. It is useful when grouping records.

```python title="Group IDs by metadata with setdefault" class="Standalone — Offline"
docs = [
    {"id": "A", "year": 2026},
    {"id": "B", "year": 2025},
    {"id": "C", "year": 2026},
]
groups = {}
for doc in docs:
    groups.setdefault(doc["year"], []).append(doc["id"])
assert groups == {2026: ["A", "C"], 2025: ["B"]}
print(groups)
```

### Part 4.4 — defaultdict

defaultdict is a standard-library dictionary subtype. It makes missing-key initialization convenient.

```python title="Count documents using defaultdict" class="Standalone — Offline"
from collections import defaultdict

hits = ["A", "B", "A", "C", "B", "A"]
counts = defaultdict(int)
for doc_id in hits:
    counts[doc_id] += 1
assert dict(counts) == {"A": 3, "B": 2, "C": 1}
print(dict(counts))
```

| Factory | New missing value when accessed with brackets |
| --- | --- |
| defaultdict(int) | 0 |
| defaultdict(float) | 0.0 |
| defaultdict(list) | [] |
| defaultdict(set) | set() |

Pass the factory itself: defaultdict(float), not defaultdict(float()). The dictionary calls float() when a missing key is accessed using brackets. The factory is not called by .get().

```python title="Accumulate relevance scores with defaultdict" class="Standalone — Offline"
from collections import defaultdict

scores = defaultdict(float)
scores["A"] += 0.8
scores["B"] += 0.6
scores["A"] += 0.5

print(dict(scores))
assert dict(scores) == {"A": 1.3, "B": 0.6}
assert scores.get("missing") is None
assert "missing" not in scores
```

This is the same pattern used by RRF, except each contribution comes from the document's position in a ranking. A defaultdict is a dictionary subtype, but printing dict(scores) gives a simpler ordinary-dictionary display.

### Part 4.5 — Iterate through dictionary keys, values and items

```python title="Understand dictionary iteration" class="Standalone — Offline"
scores = {"A": 0.92, "B": 0.81, "C": 0.45}
assert list(scores.keys()) == ["A", "B", "C"]
assert list(scores.values()) == [0.92, 0.81, 0.45]
assert list(scores.items()) == [("A", 0.92), ("B", 0.81), ("C", 0.45)]

for doc_id, score in scores.items():
    print(doc_id, score)

ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
assert ranked == [("A", 0.92), ("B", 0.81), ("C", 0.45)]
```

The views from keys, values and items can be iterated over without converting them to a list when you only need iteration. scores.items() is similar to JavaScript's Object.entries(scores), but returns a view rather than an array.

### Part 4.6 — Remove duplicates without changing ranking order

Consider dense and sparse search results.

```python title="Concatenate search-results lists" class="Standalone — Offline"
dense = ["A", "B", "C"]
sparse = ["B", "D", "A"]
combined = dense + sparse

assert combined == ["A", "B", "C", "B", "D", "A"]
print(combined)
```

Using list(set(combined)) removes duplicates but does not guarantee the original ranking. The reliable beginner method uses two separate collections.

```python title="Order-preserving deduplication" class="Standalone — Offline"
def remove_duplicates(retriever):
    seen = set()
    unique = []

    for r in retriever:
        if r not in seen:
            seen.add(r)
            unique.append(r)

    return unique

assert remove_duplicates(["A", "B", "A", "C"]) == ["A", "B", "C"]
assert remove_duplicates(["A", "B", "C", "B", "D", "A"]) == ["A", "B", "C", "D"]
assert remove_duplicates([]) == []
assert remove_duplicates(["Z"]) == ["Z"]
print(remove_duplicates(["A", "B", "A", "C"]))
```

| Input element | Already seen? | seen membership | unique result |
| --- | --- | --- | --- |
| A | No | A | ["A"] |
| B | No | A, B | ["A", "B"] |
| A | Yes | A, B | ["A", "B"] |
| C | No | A, B, C | ["A", "B", "C"] |

The set checks membership efficiently; the list is the ordered result. There is no need for an else branch or a collection of rejected duplicates. In the first attempt, returning seen would have returned a set, not an ordered list.

Complexity: O(n) expected time and O(n) additional space for n IDs, assuming ordinary hash-table behavior.

```javascript title="JavaScript: deduplicate while keeping insertion order"
const unique = [...new Set(combined)];
```

```python title="Python compact deduplication" class="Standalone — Offline"
combined = ["A", "B", "C", "B", "D", "A"]
unique = list(dict.fromkeys(combined))
assert unique == ["A", "B", "C", "D"]
print(unique)
```

dict.fromkeys creates a dictionary whose keys are the first occurrence of each ID. Modern Python dictionaries preserve insertion order. JavaScript Set has an insertion-order guarantee, while Python set does not.

### Part 4 practice — Build the intermediate structures

**Exercise:** Given duplicate IDs within an individual ranking, return unique IDs in original order and print their one-based ranks. Then use a dictionary to count how often an ID occurs across two already-deduplicated rankings.

```python title="Practice 4 input" class="Standalone — Offline"
rankings = [
    ["A", "B", "A", "C"],
    ["B", "D", "A"],
]
# Expected unique lists: ["A", "B", "C"] and ["B", "D", "A"]
# Expected counts across rankings: {"A": 2, "B": 2, "C": 1, "D": 1}
```

**Hint:** Deduplicate separately inside the outer loop. Use enumerate inside it, then add 1 to that document's existing count. Initialize the shared accumulator once before the outer loop, but keep it inside the function.

#### Part 4 practice solution

```python title="Practice 4: deduplication, nested loops and counting" class="Standalone — Offline"
from collections import defaultdict

def remove_duplicates(ranking):
    seen = set()
    unique = []
    for doc_id in ranking:
        if doc_id not in seen:
            seen.add(doc_id)
            unique.append(doc_id)
    return unique

def count_hits(rankings):
    counts = defaultdict(int)
    for ranking in rankings:
        for rank, doc_id in enumerate(remove_duplicates(ranking), start=1):
            print(rank, doc_id)
            counts[doc_id] += 1
    return dict(counts)

rankings = [["A", "B", "A", "C"], ["B", "D", "A"]]
assert count_hits(rankings) == {"A": 2, "B": 2, "C": 1, "D": 1}
assert count_hits([["X", "X"]]) == {"X": 1}
assert count_hits([]) == {}
```

---

## Capstone — Reciprocal Rank Fusion from scratch

### The code contract

**Exercise:** Write reciprocal_rank_fusion(rankings, k=60, top_k=3) to combine ranked result lists. Remove duplicates within each individual ranking while preserving order; assign one-based ranks after deduplication; accumulate one contribution per document per ranking; sort descending by fusion score, alphabetically by document ID on ties; return the first top_k document IDs as a list. Each invocation must use fresh temporary state.

RRF calculates a score based on rank, not the original similarity score. A rank r contributes 1 / (k + r). The constant k=60 controls how rapidly rank contributions decrease. top_k is different: it is the number of documents returned. Here, assume k and top_k are nonnegative integers.

Input shape: list of lists of string document IDs. Output shape: list of string document IDs ordered by fusion score. No model provider or vector store is required.

```python title="RRF challenge input" class="Standalone — Offline"
rankings = [
    ["A", "B", "A", "C"],
    ["B", "D", "A"],
]
# Expected top three: ["B", "A", "D"]
```

### RRF mental model

```mermaid
flowchart TD
    A["rankings: list of lists"] --> B["Process one ranking"]
    B --> C["Deduplicate, preserving order"]
    C --> D["enumerate with start=1"]
    D --> E["Add 1 / (k + rank) to scores[doc_id]"]
    E --> F{"More rankings?"}
    F -->|"Yes"| B
    F -->|"No"| G["Sort score pairs descending, ID ascending"]
    G --> H["Slice top_k"]
    H --> I["Extract document IDs and return"]
```

Do not remove duplicates across all rankings before scoring: a document appearing in multiple different rankings should receive contributions from each. Deduplicate within a single ranking to prevent a repeated ID in that ranking from receiving multiple contributions or distorting following ranks.

### Step 1 — Deduplicate each ranking separately

| Retriever | Original ranking | Deduplicated |
| --- | --- | --- |
| First | ["A", "B", "A", "C"] | ["A", "B", "C"] |
| Second | ["B", "D", "A"] | ["B", "D", "A"] |

Use the remove_duplicates helper from Part 4. Avoid hardcoding rankings[0] or rankings[1]; the outer loop must support any number of retrievers.

### Step 2 — Enumerate ranks inside the loop

```python title="Verify the nested loops and one-based ranks" class="Standalone — Offline"
def remove_duplicates(ranking):
    seen = set()
    unique = []
    for doc_id in ranking:
        if doc_id not in seen:
            seen.add(doc_id)
            unique.append(doc_id)
    return unique

rankings = [["A", "B", "A", "C"], ["B", "D", "A"]]
for ranking in rankings:
    unique_ranking = remove_duplicates(ranking)
    for rank, doc_id in enumerate(unique_ranking, start=1):
        print(rank, doc_id)
    print()
# Expected:
# 1 A
# 2 B
# 3 C
#
# 1 B
# 2 D
# 3 A
```

A common intermediate mistake is using enumerate(ranking) directly before removing duplicates. For the first ranking, that gives ranks 1 A, 2 B, 3 A, 4 C, which incorrectly scores A twice and gives C the wrong rank.

### Step 3 — Calculate individual contributions

For k=60:

| Rank | Calculation | Contribution (rounded) |
| --- | --- | --- |
| 1 | 1 / 61 | 0.016393 |
| 2 | 1 / 62 | 0.016129 |
| 3 | 1 / 63 | 0.015873 |

The same contribution goes to the document at rank 1 in each ranking. A document may receive several contributions if multiple retrievers return it.

### Step 4 — Accumulate scores by document ID

Initialize scores = defaultdict(float) inside the function but outside the outer loop. If you initialize it inside the inner or outer loop, earlier contributions are lost; if you initialize it globally, independent function calls contaminate each other.

| Document | Ranking 1 contribution | Ranking 2 contribution | Total (rounded) |
| --- | --- | --- | --- |
| A | 1 / 61 | 1 / 63 | 0.032266 |
| B | 1 / 62 | 1 / 61 | 0.032522 |
| C | 1 / 63 | — | 0.015873 |
| D | — | 1 / 62 | 0.016129 |

Never round before sorting. The values in the table are rounded only for display.

The key implementation pattern is:

```python title="Isolated score accumulator" class="Standalone — Offline"
from collections import defaultdict

scores = defaultdict(float)
scores["A"] += 1 / 61
scores["A"] += 1 / 63
assert abs(scores["A"] - (1 / 61 + 1 / 63)) < 1e-12
print(dict(scores))
```

For the inner loop, replace the hardcoded "A" with the current document ID. The += operator adds to the existing value instead of replacing the earlier contribution.

### Step 5 — Sort and extract IDs

The accumulator is a dictionary, so iterate through scores.items() to obtain (doc_id, score) pairs.

```python title="Rank fusion scores and select IDs" class="Standalone — Offline"
scores = {
    "A": 1 / 61 + 1 / 63,
    "B": 1 / 62 + 1 / 61,
    "C": 1 / 63,
    "D": 1 / 62,
}
top_k = 3
ranked_docs = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
result = [doc_id for doc_id, _ in ranked_docs[:top_k]]

assert result == ["B", "A", "D"]
print(result)
```

The underscore in for doc_id, _ in ... is a conventional variable name for a value we do not need. It is not magical syntax: Python still assigns the score to _. The comprehension slices, unpacks pairs and extracts the IDs.

### RRF practice — Try before reading the solution

**Starter:**

```python title="RRF function skeleton" class="Illustrative Excerpt"
from collections import defaultdict

def remove_duplicates(retriever):
    # Create a set for membership and a list for ordered results.
    # Iterate, keep only first occurrences, return the list.
    pass

def reciprocal_rank_fusion(rankings, k=60, top_k=3):
    # 1. Initialize the score accumulator.
    # 2. Visit each ranking and deduplicate it.
    # 3. Enumerate from 1 and add each rank contribution.
    # 4. Sort the score pairs and return top_k IDs.
    pass
```

**Hints in order:**

1. A set answers "Have I seen this ID?" An ordered list answers "What should I return?" Add a new ID to both.
2. Use for ranking in rankings rather than naming individual retrievers.
3. Use enumerate(remove_duplicates(ranking), start=1).
4. Inside the inner loop, calculate contribution = 1 / (k + rank).
5. Add the contribution to scores[doc_id] using +=. defaultdict(float) handles missing keys.
6. Sort scores.items() using a two-element tuple key, then take the first top_k pairs.
7. Return IDs rather than scores, pairs, or a printed value. Test with several successive calls.

### RRF capstone solution — Interview-ready readable version

```python title="Complete RRF implementation and tests" class="Standalone — Offline"
from collections import defaultdict

def remove_duplicates(retriever):
    seen = set()
    unique = []

    for doc_id in retriever:
        if doc_id not in seen:
            seen.add(doc_id)
            unique.append(doc_id)

    return unique


def reciprocal_rank_fusion(rankings, k=60, top_k=3):
    if k < 0 or top_k < 0:
        raise ValueError("k and top_k must be nonnegative")

    scores = defaultdict(float)

    for ranking in rankings:
        unique_ranking = remove_duplicates(ranking)

        for rank, doc_id in enumerate(unique_ranking, start=1):
            contribution = 1 / (k + rank)
            scores[doc_id] += contribution

    ranked_docs = sorted(
        scores.items(),
        key=lambda item: (-item[1], item[0]),
    )

    return [doc_id for doc_id, _ in ranked_docs[:top_k]]


rankings = [
    ["A", "B", "A", "C"],
    ["B", "D", "A"],
]
print(reciprocal_rank_fusion(rankings))
# Expected: ['B', 'A', 'D']

assert reciprocal_rank_fusion(rankings) == ["B", "A", "D"]
assert reciprocal_rank_fusion(rankings, top_k=1) == ["B"]
assert reciprocal_rank_fusion(rankings, top_k=4) == ["B", "A", "D", "C"]
assert reciprocal_rank_fusion(rankings, top_k=0) == []
assert reciprocal_rank_fusion([["Z"]]) == ["Z"]
assert reciprocal_rank_fusion([]) == []
assert reciprocal_rank_fusion([[]]) == []
assert reciprocal_rank_fusion([["B"], ["A"]]) == ["A", "B"]
assert reciprocal_rank_fusion([["A", "A", "B"]]) == ["A", "B"]
assert reciprocal_rank_fusion(rankings) == ["B", "A", "D"]
assert rankings == [["A", "B", "A", "C"], ["B", "D", "A"]]
```

The guards are a small robustness addition to the learning exercise, not part of the RRF formula. They reject negative values. We assume integer arguments and string IDs as specified; no general-purpose input validation framework is introduced.

#### RRF capstone — Compact Python version

```python title="RRF after mastering the explicit implementation" class="Standalone — Offline"
from collections import defaultdict

def reciprocal_rank_fusion(rankings, k=60, top_k=3):
    if k < 0 or top_k < 0:
        raise ValueError("k and top_k must be nonnegative")

    scores = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(dict.fromkeys(ranking), start=1):
            scores[doc_id] += 1 / (k + rank)

    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))[:top_k]

assert reciprocal_rank_fusion([["A", "B", "A", "C"], ["B", "D", "A"]]) == ["B", "A", "D"]
assert reciprocal_rank_fusion([["Z"]]) == ["Z"]
assert reciprocal_rank_fusion([]) == []
```

The compact version iterates dict.fromkeys directly, which yields its keys in insertion order. sorted(scores, ...) sorts dictionary keys rather than item pairs, so its key function looks up the score using scores[doc_id]. Use the explicit version first in an interview if you need to demonstrate the underlying algorithm.

### RRF — Complexity and interview explanation

Let N be the total number of ranked entries, including duplicates, and U be the number of distinct document IDs. Deduplication and accumulation take expected O(N) time using hash tables. Sorting U document-score pairs takes O(U log U) time. The score dictionary and ranked results require O(U) auxiliary space; deduplication uses space bounded by the largest individual unique ranking, itself at most U. Overall: O(N + U log U) expected time and O(U) auxiliary space, plus the returned results.

**Interview check:** "I process each ranked list independently, deduplicate it while preserving the original rank order, then add one reciprocal-rank contribution per document. I use defaultdict(float) for missing scores, sort using negative scores and alphabetical IDs to break ties, and return the requested number of document IDs. Request-specific collections are local to the function. The tests cover ties, zero results, duplicates and consecutive calls."

This is classical rank-based fusion logic with a didactic duplicate-handling policy. It is not a learned reranker and does not require comparable raw similarity scores.

---

## Revision clinic — Reusable debugging habits

### Mistakes observed during Lesson 1

| Mistake | Symptom | Fix |
| --- | --- | --- |
| Printing IDs instead of returning a list | Caller receives None | Collect using append and return the list |
| Using > when the task says at least | Boundary result is excluded | Use >= and test equality |
| Derived query tokens declared globally | New question searches old tokens | Calculate query tokens inside the function |
| Result list declared globally | Repeated calls accumulate stale hits | Create a new list inside each invocation |
| Appending a whole document rather than a tuple | Caller receives the wrong shape | Append (doc_id, score) |
| Accepting k but returning all ranked items | Top-K fails for smaller k | Return ranked[:k] |
| Missing specified defaults | Calls without arguments fail | Use the requested function signature |
| Returning a set after deduplication | Ranking is not preserved | Return the ordered list |
| Naming a fixed number of retrievers | Extra rankings are ignored | Iterate directly through rankings |
| Enumerating before deduplication | Duplicates corrupt the ranks | Deduplicate each ranking before enumerate |
| Calculating but only printing a score | Fusion accumulator stays empty | Add contribution with += |
| Replacing scores instead of accumulating | Earlier contributions disappear | Accumulate across rankings in one local dictionary |
| Sorting but not extracting IDs | Returns tuples rather than list of IDs | Slice and unpack; use _ for the unused score |
| Returning inside a loop by accident | Only first element is processed | Place final return after all loops |

### Reusable function checklist

- [ ] Have I initialized all per-call temporary variables inside the function?
- [ ] Does the implementation use every parameter in its signature?
- [ ] Is my return value exactly the requested type and shape?
- [ ] Did I distinguish >= from >?
- [ ] Do I return after the loop finishes, not prematurely?
- [ ] Have I checked empty input, ties, duplicate input and a boundary value?
- [ ] Do consecutive calls with different inputs stay independent?
- [ ] If order matters, did I use an order-preserving collection?
- [ ] If I sorted, did I leave the caller's input unchanged when required?

### Quick recall — Predict the result

Try each question before reading the answers.

1. Which type is docs[0] when docs is a list of dictionaries?
2. What does doc.get("missing") return if that key is absent?
3. Why does score > 0.8 differ from score >= 0.8?
4. What does len({"a", "b"} & {"b", "c"}) evaluate to?
5. What does a function return if it only prints and has no return statement?
6. Why do key=get_score and key=get_score() mean different things?
7. Given hits=[("B", 0.9), ("A", 0.9)], what is sorted(hits, key=lambda x: (-x[1], x[0]))?
8. What is list(enumerate(["A", "B"], start=1))?
9. What is list(zip(["A", "B"], [0.9]))?
10. Why use both a set and list when removing duplicates from a ranking?
11. What is the difference between the RRF constant k and top_k?
12. Why should scores be initialized before the outer loop but inside the RRF function?

### Quick recall — Answer key

1. A dictionary.
2. None.
3. Greater-than excludes the exact boundary; greater-than-or-equal includes it.
4. 1, because only "b" occurs in both sets.
5. None.
6. The first passes a function reference; the second calls the function immediately.
7. [("A", 0.9), ("B", 0.9)].
8. [(1, "A"), (2, "B")].
9. [("A", 0.9)]; plain zip stops at the shorter iterable.
10. The set checks membership; the list preserves the first-seen ranking.
11. k changes reciprocal-rank weighting; top_k limits the returned result count.
12. One accumulator is needed to combine all rankings, but a fresh one is required for each call.

### Blank-page revision drill

Without copying any solution, implement the following in one Python file:

- filter_hits(hits, threshold=0.8)
- retrieve(question, docs)
- top_k(hits, k=3, threshold=0.8)
- remove_duplicates(ranking)
- reciprocal_rank_fusion(rankings, k=60, top_k=3)

Reuse helpers thoughtfully. For each function write at least three assertions, including an empty or changed-input case. Explain inputs and outputs aloud. Aim for correctness first, then consider compact syntax only if you can reconstruct the explicit form.

### Where this leads in the existing documentation

- [Python syntax patterns](/syntax-guide/python) — collections, comprehensions, sorting, enumerate, zip, dictionaries and functions.
- [Retrieval techniques](/syntax-guide/retrieval) — RRF, hybrid retrieval, BM25 and ranking.
- [RAG templates](/syntax-guide/rag) — the minimal lexical RAG example that builds on retrieve, pack and abstain.
- [Interview coding challenges](/syntax-guide/interview) — repeat related exercises without viewing their implementation.
- [Advanced RAG: retrieval and context](/advanced-rag/retrieval#ch-9) — RRF, fusion and MMR.
- [LangGraph workflow patterns](/syntax-guide/langgraph) — later, named callbacks and returned dictionaries become the foundation for graph nodes and state updates.
- [NumPy and mathematical operations](/syntax-guide/numpy) — next learning step: vector shapes, dot products, normalization, cosine similarity and Top-K.

### Lesson 1 completion criteria

You are ready to proceed when you can explain the list/dict/tuple/set differences, track nested data shapes, use local accumulators, filter and rank results, perform deduplication and write RRF from a blank file with passing assertions.

No need to memorize code line for line. Memorize the contracts and the reusable patterns.

