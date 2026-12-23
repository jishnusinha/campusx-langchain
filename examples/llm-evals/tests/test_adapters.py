"""Optional SDK smoke tests: no credentials, model downloads, or HTTP."""

import importlib.metadata
import socket
from contextlib import contextmanager
from threading import local
from types import SimpleNamespace

import pytest

from course.adapters import deepeval_adapter as de
from course.adapters import langsmith_adapter as ls
from course.adapters import ragas_adapter as rg
from course.adapters.model_adapter import (
    JUDGE_MODEL, MAX_COMPLETION_TOKENS, BudgetExhausted, JudgePricing, LiveBudgetGuard,
    _MeteredJudge,
)


@pytest.fixture(autouse=True)
def without_network_or_keys(monkeypatch, tmp_path):
    for key in ("LLM_EVALS_ALLOW_LIVE", "OPENAI_API_KEY", "LANGSMITH_API_KEY",
                "LANGCHAIN_API_KEY", "LANGSMITH_DEMO_UPLOAD", "CONFIDENT_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGSMITH_CONFIG_FILE", str(tmp_path / "no-profile.toml"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    monkeypatch.setenv("DEEPEVAL_DISABLE_DOTENV", "1")
    monkeypatch.setenv("DEEPEVAL_TELEMETRY_OPT_OUT", "1")
    monkeypatch.setenv("DEEPEVAL_UPDATE_WARNING_OPT_IN", "0")
    monkeypatch.setenv("DEEPEVAL_AUTO_TRACE", "0")
    monkeypatch.setenv("RAGAS_DO_NOT_TRACK", "true")
    attempted = []
    socketpair, connect = socket.socketpair, socket.socket.connect
    self_pipe = local()

    def forbid(*args, **kwargs):
        attempted.append(True)
        raise AssertionError("Unexpected network attempt in adapter tests")

    def local_socketpair(*args, **kwargs):
        # Windows asyncio uses a loopback socket pair to wake its event loop.
        self_pipe.creating = True
        try:
            return socketpair(*args, **kwargs)
        finally:
            self_pipe.creating = False

    def guarded_connect(sock, address):
        if (getattr(self_pipe, "creating", False) and isinstance(address, tuple)
                and address[0] in ("127.0.0.1", "::1")):
            return connect(sock, address)
        return forbid()

    monkeypatch.setattr(socket, "socketpair", local_socketpair)
    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", forbid)
    monkeypatch.setattr(socket, "getaddrinfo", forbid)
    yield
    assert not attempted


def _require_pin(package, pin):
    # Check metadata before importing: SDK imports can have side effects.
    try:
        version = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        pytest.skip(f"Install requirements-optional.txt for {package} SDK smoke coverage")
    assert version == pin


@pytest.mark.parametrize("run", [de.run_public_deepeval, rg.run_public_ragas])
def test_model_live_entry_points_refuse_unknown_fixtures_and_need_opt_in(run):
    options = dict(metric="faithfulness", pricing=JudgePricing(1, 2), budget=LiveBudgetGuard())
    with pytest.raises(PermissionError, match="bundled public fixture"):
        run("ordinary unmarked private content", **options)
    with pytest.raises(RuntimeError, match="LLM_EVALS_ALLOW_LIVE=1"):
        run("correct", **options)
    assert options["budget"].requests_used == 0


@pytest.mark.parametrize("run", [ls.publish_public_langsmith_dataset, ls.publish_public_langsmith_trace])
def test_langsmith_live_entry_points_refuse_unknown_fixtures_and_need_opt_in(run):
    options = dict(budget=LiveBudgetGuard(), estimated_usd_per_request=0)
    with pytest.raises(PermissionError, match="bundled public fixture"):
        run("unmarked private trace", **options)
    with pytest.raises(RuntimeError, match="LANGSMITH_DEMO_UPLOAD"):
        run("correct", **options)
    assert options["budget"].requests_used == 0


def test_request_and_estimated_usd_caps_are_charged_before_dispatch(monkeypatch):
    monkeypatch.setenv("LLM_EVALS_ALLOW_LIVE", "1")
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[
            SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="toy response"))
        ])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    price = JudgePricing(input_usd_per_million=1, output_usd_per_million=2)
    budget = LiveBudgetGuard(max_requests=1, max_usd=1)
    judge = _MeteredJudge(client, budget, price)
    assert judge.generate("toy prompt") == "toy response"
    assert budget.estimated_usd_reserved == price.estimate_request(len(b"toy prompt"))
    assert calls[0]["model"] == JUDGE_MODEL
    assert calls[0]["max_completion_tokens"] == MAX_COMPLETION_TOKENS
    with pytest.raises(BudgetExhausted, match="max_requests"):
        judge.generate("toy prompt")
    zero_budget = LiveBudgetGuard(max_requests=1, max_usd=0)
    with pytest.raises(BudgetExhausted, match="max_usd"):
        _MeteredJudge(client, zero_budget, price).generate("toy prompt")
    assert zero_budget.requests_used == 0
    assert len(calls) == 1


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -0.01, True])
def test_invalid_reservations_fail_closed(monkeypatch, invalid):
    monkeypatch.setenv("LLM_EVALS_ALLOW_LIVE", "1")
    budget = LiveBudgetGuard()
    with pytest.raises(ValueError):
        budget.check_and_record(invalid)
    assert budget.requests_used == 0


def test_deepeval_real_case_and_metric_constructors_are_disconnected():
    _require_pin("deepeval", "4.3.7")
    case, scorer = de.build_public_deepeval("incorrect", metric="geval")
    assert case.actual_output != case.expected_output
    assert [field.value for field in scorer.evaluation_params] == [
        "input", "actual_output", "expected_output",
    ]
    assert scorer.model.get_model_name() == JUDGE_MODEL
    with pytest.raises(RuntimeError, match="Dry SDK construction"):
        scorer.model.generate("toy prompt")
    for name in de.DEEPEVAL_METRICS[1:]:
        rag_case, rag_metric = de.build_public_deepeval("correct", metric=name)
        assert rag_case.retrieval_context[0].startswith("Moon Library policy:")
        assert rag_metric.threshold == de.THRESHOLD
        assert not rag_metric.async_mode
        assert ("RETRIEVER_ONLY_PLACEHOLDER" in rag_case.actual_output) == name.startswith("contextual_")


def test_ragas_real_sample_and_modern_metric_constructors_are_disconnected():
    _require_pin("ragas", "0.4.4")
    for name in rg.RAGAS_METRICS:
        sample, scorer = rg.build_public_ragas("incorrect", metric=name)
        assert scorer.name == name
        assert sample.response != sample.reference
        assert sample.retrieved_contexts == ["Moon Library policy: The loan period is seven days."]
        with pytest.raises(RuntimeError, match="Dry SDK construction"):
            scorer.llm.generate("toy prompt", None)


@pytest.mark.parametrize(
    "module,package,pin,metric,reply,expected",
    [
        (de, "deepeval", "4.3.7", "geval",
         {"reason": "The answer contradicts the loan period.", "score": 2}, 0.2),
        (rg, "ragas", "0.4.4", "context_recall",
         {"classifications": [{"statement": "The loan lasts seven days.",
                               "reason": "Supported by the policy.", "attributed": 1}]}, 1.0),
    ],
)
def test_real_metric_api_with_scripted_judge(monkeypatch, module, package, pin, metric, reply, expected):
    _require_pin(package, pin)
    monkeypatch.setenv("LLM_EVALS_ALLOW_LIVE", "1")
    prompts = []

    @contextmanager
    def scripted_judge(budget, pricing):
        def generate(prompt, schema):
            prompts.append(prompt)
            budget.check_and_record(pricing.estimate_request(len(prompt.encode("utf-8"))))
            return schema.model_validate(reply)

        yield generate

    monkeypatch.setattr(module, "_live_openai_judge", scripted_judge)
    runner = de.run_public_deepeval if module is de else rg.run_public_ragas
    options = dict(metric=metric, budget=LiveBudgetGuard(max_requests=1), pricing=JudgePricing(1, 2))
    result = runner("incorrect", **options)
    assert result["score"] == expected
    assert result["status"] == ("failed" if module is de else "scored")
    assert "loan lasts seven days" in prompts[0].lower()
    assert ("loan lasts ten days" in prompts[0].lower()) == (module is de)
    with pytest.raises(BudgetExhausted):
        runner("incorrect", **options)


def test_langsmith_real_local_evaluate_scores_both_fixtures():
    _require_pin("langsmith", "0.18.2")
    assert ls.run_public_langsmith("correct") == {
        "public_demo_exact_match_v1": 1, "public_demo_answer_present_v1": 1,
    }
    assert ls.run_public_langsmith("incorrect") == {
        "public_demo_exact_match_v1": 0, "public_demo_answer_present_v1": 1,
    }


def test_langsmith_sampling_and_upload_shape_use_only_public_fields(monkeypatch):
    calls = []

    class LocalRecorder:
        def create_dataset(self, *args, **kwargs):
            calls.append(("dataset", args, kwargs))
            return SimpleNamespace(id="fake-dataset")

        def create_example(self, **kwargs):
            calls.append(("example", (), kwargs))
            return SimpleNamespace(id="fake-example")

        def create_run(self, *args, **kwargs):
            calls.append(("run", args, kwargs))

        def create_feedback(self, **kwargs):
            calls.append(("feedback", (), kwargs))

    @contextmanager
    def recorder(budget, estimated_usd):
        yield LocalRecorder()

    monkeypatch.setattr(ls, "_require_upload", lambda estimate: None)
    monkeypatch.setattr(ls, "_smith_client", recorder)
    options = dict(budget=LiveBudgetGuard(), estimated_usd_per_request=0)
    result = ls.publish_public_langsmith_trace("incorrect", sample_rate=0, **options)
    assert result["status"] == "skipped_sample"
    assert not calls
    ls.publish_public_langsmith_dataset("incorrect", **options)
    result = ls.publish_public_langsmith_trace("incorrect", sample_rate=1, **options)
    assert [call[0] for call in calls] == ["dataset", "example", "run", "feedback"]
    assert calls[1][2]["reference_outputs"] == {"answer": "The loan lasts seven days."}
    assert calls[2][2]["outputs"] == {"answer": "The loan lasts ten days."}
    assert "seven days" not in repr(calls[2:])
    assert calls[3][2]["key"] == result["key"] == "public_demo_answer_present_v1"
