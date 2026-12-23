import pytest

from course.evals import load_dataset, run_offline, split_dataset, alert_if_unhealthy
from course.feedback import FeedbackRegistry, prompt_for


def test_dataset_splits_and_unique_ids() -> None:
    rows = load_dataset()
    assert {row["id"] for row in rows} == {
        "leave-2026",
        "leave-dev",
        "reimburse",
        "restricted",
        "injection",
        "train-leave",
    }
    assert len(split_dataset(rows, "test")) == 4


def test_current_version_passes_and_regression_fails() -> None:
    good = run_offline("v2", "test")
    bad = run_offline("v1", "test")
    assert good["passed"] is True
    assert good["n"] == 4
    assert bad["passed"] is False


def test_feedback_ownership_and_duplicates() -> None:
    registry = FeedbackRegistry()
    registry.register("run-1", "user-1", "thread-a")
    registry.submit("user-1", "run-1", "grounding", 1)
    with pytest.raises(ValueError):
        registry.submit("user-1", "run-1", "grounding", 0)
    with pytest.raises(PermissionError):
        registry.submit("user-2", "run-1", "grounding", 1)


def test_prompt_versions() -> None:
    assert "Abstain" in prompt_for("v2")
    with pytest.raises(KeyError):
        prompt_for("prod")


def test_alert_requires_samples() -> None:
    assert alert_if_unhealthy([100, 120], 0)["alert"] is False
    result = alert_if_unhealthy([100, 120, 140, 160, 1200], 0)
    assert result["alert"] is True
    assert result["samples"] == 5
