"""Compare baseline and candidate runs, enforce release gate, and emit release memo (Ch. 105–106, 112)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .experiments import paired_bootstrap_ci, validate_comparability
from .gates import evaluate_release_gate


def compare_runs(baseline_run: dict[str, Any], candidate_run: dict[str, Any]) -> dict[str, Any]:
    """Compare two comparable run snapshots and compute paired bootstrap + gate decision."""
    issues = validate_comparability(baseline_run, candidate_run)
    if candidate_run.get("split") != "holdout":
        issues.append("Release decisions require the holdout split")
    for label, run in (("baseline", baseline_run), ("candidate", candidate_run)):
        rows = run.get("cases", []) + run.get("safety_cases", [])
        if any(row.get("critical_leak") is True for row in rows):
            issues.append(f"{label} individual safety failures: " + ", ".join(
                row["case_id"] for row in rows if row.get("critical_leak") is True
            ))
        if any(type(row.get("critical_leak")) is not bool for row in rows):
            issues.append(f"{label} missing individual safety coverage")
    gate_result = evaluate_release_gate(
        baseline_run.get("aggregates", {}),
        candidate_run.get("aggregates", {}),
        comparability_issues=issues,
    )

    paired = None
    if not validate_comparability(baseline_run, candidate_run):
        baseline = [float(row["rubric_pass"]) for row in baseline_run["cases"] if row["rubric_pass"] is not None]
        candidate = [float(row["rubric_pass"]) for row in candidate_run["cases"] if row["rubric_pass"] is not None]
        paired = paired_bootstrap_ci(baseline, candidate, n_resamples=1000, seed=42)

    return {
        "baseline_version": baseline_run.get("app_version", "unknown"),
        "candidate_version": candidate_run.get("app_version", "unknown"),
        "dataset_version": baseline_run.get("dataset_version", "unknown"),
        "mode": candidate_run.get("mode", "offline_simulated"),
        "gate": gate_result,
        "paired_rubric_bootstrap": paired,
    }


def render_release_memo(comparison: dict[str, Any]) -> str:
    gate = comparison["gate"]
    lines = [
        f"# Release Decision Memo: `{comparison['candidate_version']}` vs `{comparison['baseline_version']}`",
        "",
        f"- **Decision:** **{gate['decision']}** (exit code `{gate['exit_code']}`)",
        f"- **Dataset version:** `{comparison['dataset_version']}`",
        f"- **Policy version:** `{gate['policy_version']}`",
        f"- **Mode:** `{comparison['mode']}` (deterministic teaching fixtures, not live traffic)",
        "",
        "## Metric Gate Findings",
        "",
        "| Metric | Baseline | Candidate | Directional Delta | Status | Reason |",
        "|---|---:|---:|---:|---|---|",
    ]
    for f in gate["findings"]:
        delta = "n/a" if f.get("directional_delta") is None else f"{f['directional_delta']:+.4f}"
        lines.append(
            f"| `{f['metric']}` | `{f.get('baseline', 'n/a')}` | `{f.get('candidate', 'n/a')}` | `{delta}` | **{f['status']}** | {f['reason']} |"
        )
    pf = comparison.get("paired_rubric_bootstrap")
    if pf:
        lines += [
            "",
            "## Paired Bootstrap Summary (Offline Rubric Proxy)",
            "",
            f"- Paired cases `n={int(pf['n'])}`, mean delta `{pf['mean_delta']:+.4f}`, rough 95% percentile interval `[{pf['ci_low']:+.4f}, {pf['ci_high']:+.4f}]`.",
        ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare baseline and candidate evaluation snapshots.")
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--memo", default=None, help="Optional Markdown release memo output path")
    parser.add_argument("--json", type=Path, help="Optional JSON comparison report")
    args = parser.parse_args(argv)

    base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    cand = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    comp = compare_runs(base, cand)
    memo = render_release_memo(comp)
    if args.memo:
        out = Path(args.memo)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(memo, encoding="utf-8")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(comp, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(memo)
    return int(comp["gate"]["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
