import math

import pytest

from course.crag import crag_verdict, run_crag
from course.handbook import HANDBOOK


def test_crag_branches_and_boundaries() -> None:
    assert crag_verdict([0.9, 0.2]) == "correct"
    assert crag_verdict([0.1]) == "incorrect"
    assert crag_verdict([0.5, 0.2]) == "ambiguous"
    assert crag_verdict([0.7, 0.3]) == "ambiguous"
    assert crag_verdict([0.3]) == "incorrect"
    assert crag_verdict([]) == "incorrect"
    with pytest.raises(ValueError):
        crag_verdict([math.nan])
    with pytest.raises(ValueError):
        crag_verdict([0.4], upper=0.3, lower=0.7)


def test_crag_paths_preserve_sources() -> None:
    docs = {doc["id"]: doc for doc in HANDBOOK}
    correct = run_crag("2026 leave", [(docs["hr-26"], 0.91), (docs["hr-25"], 0.2)])
    assert correct["verdict"] == "correct"
    assert "hr-26" in correct["citations"]
    incorrect = run_crag("2026 leave", [(docs["hr-25"], 0.1)])
    assert incorrect["verdict"] == "incorrect"
    assert "fallback-leave" in incorrect["citations"]
    ambiguous = run_crag("2026 leave", [(docs["hr-26"], 0.5)])
    assert ambiguous["verdict"] == "ambiguous"
    assert "hr-26" in ambiguous["citations"]
    with pytest.raises(PermissionError):
        run_crag("atlas", [(docs["eng-private"], 0.9)], role="learner")
