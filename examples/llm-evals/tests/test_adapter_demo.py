import json

import pytest

from course.adapters import demo


def test_optional_cli_default_only_constructs_a_case(monkeypatch, capsys):
    def build(fixture, *, metric):
        assert (fixture, metric) == ("incorrect", "geval")
        return "toy case", "toy metric"

    def never_run(*args, **kwargs):
        pytest.fail("Offline mode attempted to score a live case.")

    monkeypatch.setattr(demo, "build_public_deepeval", build)
    monkeypatch.setattr(demo, "run_public_deepeval", never_run)
    assert demo.main(["deepeval", "--metric", "geval"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["mode"] == "offline"
    assert result["status"] == "constructed"
    assert result["score"] is None


def test_optional_cli_requires_budget_and_opt_in_before_sdk_import(monkeypatch, capsys):
    monkeypatch.delenv("LLM_EVALS_ALLOW_LIVE", raising=False)
    base = ["ragas", "--mode", "live", "--metric", "faithfulness"]
    with pytest.raises(SystemExit) as missing:
        demo.main(base)
    assert missing.value.code == 2
    assert "Live mode requires" in capsys.readouterr().err
    flags = ["--max-requests", "1", "--max-usd", "0", "--input-usd-per-million", "1",
             "--output-usd-per-million", "2"]
    with pytest.raises(SystemExit) as not_enabled:
        demo.main(base + flags)
    assert not_enabled.value.code == 2
    assert "LLM_EVALS_ALLOW_LIVE=1" in capsys.readouterr().err
