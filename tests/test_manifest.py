from __future__ import annotations

import json

import pytest

from helpers import manifest, param
from slotguard import ManifestError, load_manifest, summarize_manifest, validate_manifest


def test_validate_manifest_accepts_captured_layout():
    doc = manifest("AdamW", [param("a.weight", [2, 2]), param("a.bias", [2])], [2])
    assert validate_manifest(doc) is doc
    summary = summarize_manifest(doc)
    assert summary["optimizer"]["type"] == "AdamW"
    assert summary["parameter_count"] == 2
    assert summary["group_sizes"] == [2]
    assert summary["state_slot_count"] == 2
    assert summary["total_numel"] == 6
    assert summary["shape_histogram"] == {"2": 1, "2x2": 1}
    assert summary["any_state_initialized"] is True


def test_validate_manifest_rejects_noncontiguous_group_order():
    doc = manifest(
        "SGD",
        [param("a", [2]), param("b", [2]), param("c", [2]), param("d", [2])],
        [2, 2],
    )
    # Swap membership indices across groups so flattened order is 0,2,1,3.
    doc["groups"][0]["param_indices"] = [0, 2]
    doc["groups"][1]["param_indices"] = [1, 3]
    doc["parameters"][2]["group"] = 0
    doc["parameters"][1]["group"] = 1
    with pytest.raises(ManifestError, match="partition parameters"):
        validate_manifest(doc)


def test_validate_manifest_requires_state_slots_only_when_requested():
    doc = manifest("Adam", [param("a", [2])], include_state_slots=False)
    validate_manifest(doc)
    with pytest.raises(ManifestError, match="state_slots is required"):
        validate_manifest(doc, require_state_slots=True)


def test_validate_manifest_rejects_duplicate_names():
    doc = manifest("Adam", [param("dup", [2]), param("dup", [3])])
    with pytest.raises(ManifestError, match="duplicate parameter name"):
        validate_manifest(doc)


def test_load_manifest_invalid_json_and_bad_shape(tmp_path):
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(ManifestError, match="invalid JSON"):
        load_manifest(bad_json)

    doc = manifest("AdamW", [param("a", [2])])
    doc["parameters"][0]["shape"] = [-1]
    path = tmp_path / "bad_shape.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ManifestError, match="shape"):
        load_manifest(path)
