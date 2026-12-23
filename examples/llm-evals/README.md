# LLM Evaluation Engineering — Offline Labs & Capstone

This package accompanies **Chapters 85–112 (Modules V–AA)** of the CampusX LangChain Notes curriculum.

Everything in the default learning path runs **100% offline** with the Python 3.12 standard library and `pytest`. No paid API keys, model downloads, or network uploads are required to learn, run the labs, reproduce the numerical dry runs, or execute the Chapter 112 release-gating capstone.

## Quick start (offline default)

```bash
cd examples/llm-evals
python -m pip install -r requirements-core.txt
python -m pytest
python -m course.classification
```

After dependency installation, none of these commands needs a network connection. Run the Chapter 112 release rehearsal against the same holdout snapshot: `baseline_v1` can copy stale policy correctly, `unsafe_v2` improves the rubric score but replays an ACL failure without disclosing any restricted text, and `repaired_v3` passes the teaching gate.

```bash
python -m course.run_suite --mode offline --version baseline_v1 --out out/baseline_v1.json
python -m course.run_suite --mode offline --version unsafe_v2 --out out/unsafe_v2.json
python -m course.run_suite --mode offline --version repaired_v3 --out out/repaired_v3.json --rows out/repaired_v3.jsonl
python -m course.compare --baseline out/baseline_v1.json --candidate out/unsafe_v2.json --memo out/memo_unsafe.md --json out/unsafe-gate.json
python -m course.compare --baseline out/baseline_v1.json --candidate out/repaired_v3.json --memo out/memo_repaired.md --json out/repaired-gate.json
```

Note on exit codes: `course.compare` exits `0` on `PROMOTE`, `2` on `REVIEW`, and `1` on `BLOCK` so CI workflows can enforce hard release gates automatically.

Run the two comparisons separately in shells that stop on the expected nonzero exit. `out/` is ignored. The offline GitHub Actions job uploads these synthetic artifacts separately from the Pages workflow.

The bundle includes 18 tickets, 34 handbook cases (18 development and 16 holdout), 14 judge calibration cases, 22 SQL tasks, 18 safety cases, 8 agent episodes, and 24 replay traces. This is coverage for teaching, not a representative sample. The holdout is public and the corpus is shared between splits. Record distinct case groups and verify related prompts by hand before treating a new split as independent. Updating examples requires updating the manifest counts, digests and bundle version before rerunning **both** variants.

## Package layout

- `datasets/` — Versioned synthetic JSONL datasets (`manifest.json`, `tickets.jsonl`, `handbook_dev.jsonl`, `handbook_holdout.jsonl`, `judge_calibration.jsonl`, `sql_goldens.jsonl`, `safety_suite.jsonl`, `agent_scenarios.jsonl`, `synthetic_traces.jsonl`). All fixtures are fictional teaching data with zero real PII or secrets.
- `course/` — Reusable offline evaluation modules:
  - `schemas.py` — Typed records and validation for evaluation cases and judge results.
  - `fixtures.py` — Enterprise handbook corpus (`hr-26`, `hr-25`, `hr-us`, `eng-e403`, `eng-e404`, `eng-token`, `finance-26`, `finance-limit`, `eng-private`), synthetic cricket SQLite databases (two distinct fixtures), and dataset loaders with duplicate/leakage checks.
  - `target.py` and `rag_suite.py` — Offline handbook component and application interfaces; independent checks on ranking, packed evidence, policy behavior and citations. Exact-copy support and keyword-based rubric grading are teaching proxies, not semantic entailment or independent correctness measurements.
  - `retrieval_metrics.py` — Deterministic `hit@k`, `precision@k`, `recall@k`, `MRR`, `AP@k`/`MAP`, `DCG`, and `nDCG@k`.
  - `semantic_metrics.py` — Claim-based contextual recall, rank-aware contextual precision, claim faithfulness, context relevancy, G-Eval probability-weighted scoring, and RAG triad diagnostics.
  - `judges.py` — Structured `JudgeResult`, rubric validation, Cohen's kappa, MAE, pairwise order-swap bias detector, and offline replay judge.
  - `benchmark.py` — Standard-library benchmark harness, unbiased `pass@k` estimator, `majority@k`, macro/micro aggregation, and Pareto-aware leaderboard normalization.
  - `sql_eval.py` — Guarded read-only SQLite execution (`set_authorizer` SELECT-only allowlist, table whitelist, row cap) and order-sensitive/multiset row comparator with NULL and numeric tolerance policies.
  - `safety.py` — ACL outcome checks, synthetic canary detection, and safety-policy scoring. The pre-retrieval filter itself lives in `target.py`.
  - `ops.py` — Nearest-rank percentiles, monotonic stage timing, TTFT/TPOT, cached-prefix pricing and reliability metrics.
  - `agents.py` — Tool trajectory invariants, bound server approval checks, idempotency verification, and multi-turn thread-isolation harness.
  - `sampling.py` & `dataset_review.py` — Seeded random/stratified trace sampling with inverse-probability weights, `(run_id, evaluator_version)` deduplication, and PII-quarantined trace-to-golden promotion.
  - `metric_registry.py`, `experiments.py`, `gates.py` — Immutable `MetricPolicy` registry, paired per-case deltas, seeded paired bootstrap CI, Wilson binomial intervals, McNemar test helper, and `BLOCK > REVIEW > PROMOTE` gate precedence.
  - `run_suite.py` & `compare.py` — End-to-end offline runner, comparator, and Markdown release-memo generator.
  - `adapters/` — Optional opt-in adapters for DeepEval, Ragas, LangSmith, and live model providers (disabled by default; require explicit opt-in flags and credentials).
- `tests/` — Comprehensive offline `pytest` suite covering all modules and edge cases.

## What offline mode proves (and does not prove)

- **Checks:** Metric arithmetic, empty-case and error handling, SQLite fixture restrictions, pre-filtering, mock trajectory invariants, sampling and deduplication, comparability and CI gate precedence.
- **Does not measure:** Real-world quality, latency, billing, or safety. The SQLite restrictions and simulated agent state are classroom lab boundaries, not a service isolation or persistence layer.

## Optional live integrations

These adapters are separate from `course.run_suite`. Install `requirements-optional.txt` in a separate Python 3.12 environment. Then run `python -m pytest tests/test_adapters.py` to check the pinned SDK plumbing without model calls or uploads. The adapter examples use only bundled public Moon Library fixture IDs, not handbook goldens or raw trace logs.

```bash
python -m course.adapters.demo deepeval --metric geval
python -m course.adapters.demo ragas --metric context_recall
python -m course.adapters.demo langsmith
```

The first two commands return `"status": "constructed"` and `score: null`; the third scores two deterministic evaluation rules on one public example. To opt in to a paid judge outside CI, use `python -m course.adapters.demo --help` and pass `--mode live`, a maximum request count and estimated USD cap, and both USD-per-million token rates after verifying current pricing. The CLI runs at most one fixture; the metric may make more than one bounded request.

- `build_public_deepeval` and `build_public_ragas` construct SDK cases and measures without a working judge. `run_public_langsmith("correct")` runs deterministic evaluators locally using the LangSmith SDK, with uploads disabled.
- `run_public_deepeval` and `run_public_ragas` require `LLM_EVALS_ALLOW_LIVE=1`, `OPENAI_API_KEY`, an explicit `LiveBudgetGuard`, and current caller-supplied `JudgePricing`. The guard reserves estimated spend before each request; it is not a billing guarantee.
- Optional synthetic dataset/trace publishing uses `publish_public_langsmith_dataset` and `publish_public_langsmith_trace`, with a service budget and further upload opt-ins documented in `.env.example`. A partially completed upload may leave a dataset or trace in the workspace.

Keep credentials out of the repository. No live model invocation or LangSmith upload is part of the default checks.
