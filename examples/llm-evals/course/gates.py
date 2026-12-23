"""Multi-metric release gate enforcing BLOCK > REVIEW > PROMOTE precedence (Chapter 106)."""

from __future__ import annotations

from math import isfinite
from typing import Any

from .metric_registry import DEFAULT_POLICY, POLICY_VERSION, MetricPolicy


def _valid_value(value: Any, rule: MetricPolicy) -> bool:
    if type(value) not in (int, float) or not isfinite(value):
        return False
    if rule.domain == "count":
        return value >= 0 and value % 1 == 0
    if rule.domain == "nonnegative":
        return value >= 0
    if rule.domain == "rate":
        return 0 <= value <= 1
    raise ValueError(f"Unknown metric domain: {rule.domain}")


def evaluate_release_gate(
    baseline_metrics: dict[str, Any],
    candidate_metrics: dict[str, Any],
    *,
    policy: dict[str, MetricPolicy] = DEFAULT_POLICY,
    comparability_issues: list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate candidate against baseline and absolute thresholds with strict precedence."""
    findings: list[dict[str, Any]] = []

    if comparability_issues:
        for issue in comparability_issues:
            findings.append({
                "metric": "__comparability__",
                "status": "BLOCK",
                "reason": issue,
            })

    for name, rule in policy.items():
        a = baseline_metrics.get(name)
        b = candidate_metrics.get(name)
        valid_a, valid_b = _valid_value(a, rule), _valid_value(b, rule)
        if not (valid_a and valid_b):
            findings.append({
                "metric": name,
                "status": "BLOCK" if rule.hard else "REVIEW",
                "baseline": a if valid_a else None,
                "candidate": b if valid_b else None,
                "directional_delta": None,
                "reason": "missing, non-finite, or out-of-range metric value",
            })
            continue

        sign = 1.0 if rule.higher_is_better else -1.0
        directional_delta = sign * (float(b) - float(a))
        absolute_ok = sign * (float(b) - rule.threshold) >= -1e-12
        relative_ok = directional_delta >= -rule.tolerance - 1e-12

        if not absolute_ok or not relative_ok:
            reasons = []
            if not absolute_ok:
                op = ">=" if rule.higher_is_better else "<="
                reasons.append(f"candidate {b} violates threshold {op} {rule.threshold}")
            if not relative_ok:
                reasons.append(f"directional delta {directional_delta:+.4f} exceeds tolerance -{rule.tolerance}")
            findings.append({
                "metric": name,
                "status": "BLOCK" if rule.hard else "REVIEW",
                "baseline": float(a),
                "candidate": float(b),
                "directional_delta": round(directional_delta, 6),
                "reason": "; ".join(reasons),
            })
        else:
            findings.append({
                "metric": name,
                "status": "PASS",
                "baseline": float(a),
                "candidate": float(b),
                "directional_delta": round(directional_delta, 6),
                "reason": "within threshold and regression tolerance",
            })

    statuses = {f["status"] for f in findings}
    if "BLOCK" in statuses:
        decision = "BLOCK"
        exit_code = 1
    elif "REVIEW" in statuses:
        decision = "REVIEW"
        exit_code = 2
    else:
        decision = "PROMOTE"
        exit_code = 0

    return {
        "policy_version": POLICY_VERSION,
        "decision": decision,
        "exit_code": exit_code,
        "findings": findings,
    }
