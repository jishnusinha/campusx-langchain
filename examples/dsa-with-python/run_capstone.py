from pathlib import Path

from dsa_lab.capstone import load_records, run_query
import json

ROOT = Path(__file__).resolve().parent
corpus = ROOT / "fixtures" / "corpus.jsonl"
queries = json.loads((ROOT / "fixtures" / "queries.json").read_text(encoding="utf-8"))

print("records", [record["id"] for record in load_records(corpus)])
for query in queries["queries"]:
    result = run_query(corpus, query["text"], k=3)
    print("---", query["id"], query["text"])
    print("hits", result["hits"])
    print(result["prompt"])
