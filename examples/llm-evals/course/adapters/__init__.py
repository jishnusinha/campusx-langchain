"""Optional industry SDKs (install requirements-optional.txt for Python 3.12).

``build_public_deepeval`` and ``build_public_ragas`` construct SDK objects without
calling a judge; ``run_public_langsmith`` evaluates locally with uploads disabled.
Live judge examples take only a bundled fixture ID, metric name, shared
``LiveBudgetGuard``, and caller-supplied ``JudgePricing`` rates. They require
``LLM_EVALS_ALLOW_LIVE=1`` and ``OPENAI_API_KEY``. LangSmith's explicit publish
functions require live opt-in, ``LANGSMITH_DEMO_UPLOAD=1``,
``LANGSMITH_TRACING=true``, a LangSmith key, and a service cost estimate.
"""
