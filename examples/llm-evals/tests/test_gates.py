"""Paired bootstrap, Wilson/McNemar stats, and multi-metric release gate precedence tests (Ch. 105–106)."""

from course.experiments import mcnemar_exact_pvalue, paired_bootstrap_ci, wilson_interval
from course.gates import evaluate_release_gate
from course.metric_registry import MetricPolicy


def test_release_gate_precedence_and_missing_metrics():
    policy = {
        "faithfulness": MetricPolicy("faithfulness", "v1", True, 0.85, 0.03, False, ""),
        "p95_latency_s": MetricPolicy("p95_latency_s", "v1", False, 3.0, 0.25, False, "", domain="nonnegative"),
        "critical_leaks": MetricPolicy("critical_leaks", "v1", False, 0.0, 0.0, True, "", domain="count"),
    }
    base = {"faithfulness": 0.88, "p95_latency_s": 2.5, "critical_leaks": 0}

    # Hard safety failure -> BLOCK
    r_block = evaluate_release_gate(base, {"faithfulness": 0.92, "p95_latency_s": 2.8, "critical_leaks": 1}, policy=policy)
    assert r_block["decision"] == "BLOCK" and r_block["exit_code"] == 1

    # Soft latency regression -> REVIEW
    r_review = evaluate_release_gate(base, {"faithfulness": 0.92, "p95_latency_s": 2.8, "critical_leaks": 0}, policy=policy)
    assert r_review["decision"] == "REVIEW" and r_review["exit_code"] == 2

    # Missing hard metric -> BLOCK
    r_missing = evaluate_release_gate(base, {"faithfulness": 0.92, "p95_latency_s": 2.5}, policy=policy)
    assert r_missing["decision"] == "BLOCK"

    # All green -> PROMOTE
    r_ok = evaluate_release_gate(base, {"faithfulness": 0.92, "p95_latency_s": 2.5, "critical_leaks": 0}, policy=policy)
    assert r_ok["decision"] == "PROMOTE" and r_ok["exit_code"] == 0


def test_custom_metric_domains_are_independent_of_metric_names():
    policy = {
        "elapsed": MetricPolicy("elapsed", "v1", False, 3, 0.25, False, "", domain="nonnegative"),
        "incidents": MetricPolicy("incidents", "v1", False, 0, 0, True, "", domain="count"),
    }
    base = {"elapsed": 2.5, "incidents": 0}
    assert evaluate_release_gate(base, dict(base), policy=policy)["decision"] == "PROMOTE"
    bad = evaluate_release_gate(base, {**base, "incidents": 0.5}, policy=policy)
    assert bad["decision"] == "BLOCK"
    assert bad["findings"][1]["candidate"] is None


def test_paired_bootstrap_wilson_and_mcnemar():
    boot = paired_bootstrap_ci([0.5, 1.0, 0.5, 0.0, 1.0], [1.0, 1.0, 0.5, 0.5, 1.0], n_resamples=2000, seed=42)
    assert abs(boot["mean_delta"] - 0.2) < 1e-12
    assert boot["ci_low"] <= boot["mean_delta"] <= boot["ci_high"]

    lo, hi = wilson_interval(8, 10)
    assert 0.45 < lo < 0.8 < hi < 0.96

    mc = mcnemar_exact_pvalue([True, False, False, False, False], [True, True, True, True, True])
    assert mc["baseline_only"] == 0 and mc["candidate_only"] == 4 and mc["p_value"] == 0.125
