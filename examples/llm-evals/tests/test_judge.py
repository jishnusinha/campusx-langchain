"""Inter-rater agreement, judge calibration, order-swap, and benchmark harness tests (Ch. 88–93, 111)."""

from course.benchmark import (
    macro_micro_accuracy,
    majority_vote,
    pareto_frontier,
    pass_at_k,
    rank_leaderboard_candidates,
    run_benchmark_harness,
)
from course.fixtures import DATASETS_DIR, load_jsonl
from course.judges import (
    cohens_kappa,
    mean_absolute_error,
    offline_rubric_replay_judge,
    pairwise_order_swap_check,
    parse_judge_payload,
)


def test_cohens_kappa_and_mae_dry_runs():
    res = cohens_kappa(["pass", "pass", "fail", "fail"], ["pass", "fail", "fail", "fail"])
    assert res["observed_agreement"] == 0.75
    assert res["chance_agreement"] == 0.5
    assert res["kappa"] == 0.5
    assert mean_absolute_error([8, 6, 9], [7, 8, 9]) == 1.0


def test_judge_calibration_dataset_and_order_swap():
    rows = load_jsonl(DATASETS_DIR / "judge_calibration.jsonl")
    assert len(rows) >= 12
    mae = mean_absolute_error([r["human_score"] for r in rows], [r["judge_score"] for r in rows])
    assert mae < 1.0

    assert pairwise_order_swap_check("first", "second") == {"consistent": True, "resolved_winner": "A", "bias_detected": None}
    assert pairwise_order_swap_check("first", "first")["bias_detected"] == "first_position_bias"

    err = parse_judge_payload({"error": "timeout"})
    assert err.verdict == "error" and err.score is None
    bad = parse_judge_payload({"score": 99, "verdict": "pass", "reason": "out of range"})
    assert bad.verdict == "error"

    jr = offline_rubric_replay_judge(
        expected_claims=["India employees receive 20 days"],
        answer="India employees receive 20 annual leave days [hr-26].",
        cited_ids=["hr-26"],
        gold_source_ids=["hr-26"],
    )
    assert jr.verdict == "pass" and jr.score == 5.0


def test_benchmark_pass_at_k_macro_micro_and_leaderboard():
    assert abs(pass_at_k(n=3, c=1, k=1) - 1 / 3) < 1e-12
    assert pass_at_k(n=3, c=1, k=3) == 1.0
    assert majority_vote(["42", "41", "41"]) == "41"

    mm = macro_micro_accuracy({"subj_a": [True, True], "subj_b": [True] * 4 + [False] * 4})
    assert mm["macro_accuracy"] == 0.75
    assert mm["micro_accuracy"] == 0.6

    harness = run_benchmark_harness(
        [
            {"case_id": "q1", "prompt": "2+2", "expected": "4"},
            {"case_id": "q2", "prompt": "3+3", "expected": "6"},
            {"case_id": "q3", "prompt": "bad", "expected": "9"},
        ],
        model_fn=lambda p: {"2+2": "Answer: 4", "3+3": "Answer: 5", "bad": "no number"}[p],
        extractor_fn=lambda out: out.split("Answer:")[1].strip() if "Answer:" in out else None,
        model_name="mock-a",
    )
    assert harness["accuracy"] == 1 / 3
    assert harness["parse_error_rate"] == 1 / 3

    cands = [
        {"name": "ModelA", "quality": 0.9, "speed": 0.3, "cost": 1.0},
        {"name": "ModelB", "quality": 0.8, "speed": 0.9, "cost": 1.0},
    ]
    r_qual = rank_leaderboard_candidates(
        cands, weights={"quality": 0.9, "speed": 0.1}, higher_is_better={"quality": True, "speed": True}, already_normalized=True
    )
    r_bal = rank_leaderboard_candidates(
        cands, weights={"quality": 0.5, "speed": 0.5}, higher_is_better={"quality": True, "speed": True}, already_normalized=True
    )
    assert r_qual[0]["name"] == "ModelA" and abs(r_qual[0]["composite_score"] - 0.84) < 1e-6
    assert r_bal[0]["name"] == "ModelB" and abs(r_bal[0]["composite_score"] - 0.85) < 1e-6
    assert set(pareto_frontier(cands, x_metric="quality", y_metric="speed", x_higher=True, y_higher=True)) == {"ModelA", "ModelB"}
