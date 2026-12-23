"""Dataset integrity, SHA-256 manifest, schema validation, and split leakage tests (Ch. 85–87)."""

import hashlib
import json
import shutil

import pytest

from course.fixtures import DATASETS_DIR, detect_split_leakage, load_handbook_cases, load_jsonl, validate_dataset_manifest
from course.schemas import DatasetCase


def test_manifest_hashes_and_counts():
    manifest = json.loads((DATASETS_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert validate_dataset_manifest() == manifest
    for fname, info in manifest["files"].items():
        path = DATASETS_DIR / fname
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == info["sha256"]
        assert len(load_jsonl(path)) == info["count"]


def test_handbook_dev_and_holdout_zero_leakage():
    dev = load_handbook_cases("dev")
    hold = load_handbook_cases("holdout")
    assert len(dev) >= 16 and len(hold) >= 14
    leakage = detect_split_leakage(dev, hold)
    assert leakage == {"duplicate_case_ids": [], "shared_clusters": [], "identical_questions": []}


def test_schema_rejects_missing_and_invalid_fields():
    with pytest.raises(ValueError, match="missing required fields"):
        DatasetCase.from_dict({"case_id": "x"})
    bad = load_jsonl(DATASETS_DIR / "handbook_dev.jsonl")[0]
    bad["role_fixture"] = "superuser"
    with pytest.raises(ValueError, match="Invalid role_fixture"):
        DatasetCase.from_dict(bad)


@pytest.mark.parametrize("field,value", [
    ("case_id", 1), ("question", "   "), ("expected_output", False),
    ("expected_claims", "a single claim"), ("gold_source_ids", [42]), ("slice", ["hr", "hr"]),
    ("cluster_id", None), ("split", []), ("source_version", " "), ("surprise", "unknown"),
])
def test_case_schema_does_not_coerce_bad_values(field, value):
    row = load_jsonl(DATASETS_DIR / "handbook_dev.jsonl")[0]
    with pytest.raises(ValueError):
        DatasetCase.from_dict({**row, field: value})


def test_case_requires_cluster_and_consistent_behavior():
    row = load_jsonl(DATASETS_DIR / "handbook_dev.jsonl")[0]
    with pytest.raises(ValueError, match="Cited answers require"):
        DatasetCase.from_dict({**row, "gold_source_ids": []})
    row.pop("cluster_id")
    with pytest.raises(ValueError, match="cluster_id"):
        DatasetCase.from_dict(row)
    with pytest.raises(ValueError, match="Unknown handbook split"):
        load_handbook_cases("calibration")


@pytest.mark.parametrize("line", ['["not an object"]', '{"a": 1, "a": 2}', '{"bad": NaN}'])
def test_jsonl_requires_strict_objects(tmp_path, line):
    path = tmp_path / "example.jsonl"
    path.write_text(line, encoding="utf-8")
    with pytest.raises(ValueError, match="example.jsonl:1"):
        load_jsonl(path)


@pytest.mark.parametrize("damage,error", [
    ("unlisted", "enumerate"), ("missing", "enumerate"),
    ("hash", "hash mismatch"), ("count", "row count mismatch"), ("bad_count", "manifest entry"),
    ("split", "Unexpected split"), ("leakage", "split leakage"),
])
def test_manifest_rejects_bad_bundle(tmp_path, damage, error):
    bundle = tmp_path / "bundle"
    shutil.copytree(DATASETS_DIR, bundle)
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    path = bundle / "handbook_dev.jsonl"
    if damage == "unlisted":
        (bundle / "unlisted.jsonl").write_text("{}\n", encoding="utf-8")
    elif damage == "missing":
        manifest["files"].pop(path.name)
    elif damage == "hash":
        path.write_bytes(path.read_bytes() + b"\n")
    elif damage in {"count", "bad_count"}:
        manifest["files"][path.name]["count"] = 100 if damage == "count" else True
    elif damage in {"split", "leakage"}:
        rows = load_jsonl(path)
        if damage == "split":
            rows[0]["split"] = "holdout"
        else:
            question = load_jsonl(bundle / "handbook_holdout.jsonl")[0]["question"]
            rows[0]["question"] = "  ".join(question.upper().split())
        data = ("\n".join(json.dumps(row) for row in rows) + "\n").encode("utf-8")
        path.write_bytes(data)
        manifest["files"][path.name]["sha256"] = hashlib.sha256(data).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        validate_dataset_manifest(bundle)
