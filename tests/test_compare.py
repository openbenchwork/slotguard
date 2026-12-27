from __future__ import annotations

from helpers import manifest, param
from slotguard import (
    VERDICT_AMBIGUOUS,
    VERDICT_SAFE,
    VERDICT_UNSAFE,
    compare_manifests,
    format_diagnostic,
    plan_repair,
)


def _pair(names=("a", "b"), shapes=((2, 2), (2, 2))):
    return [param(name, list(shape)) for name, shape in zip(names, shapes, strict=True)]


def test_same_shape_swap_is_unsafe_with_misassigned_slots():
    saved = manifest("AdamW", [param("a", [2, 2]), param("b", [2, 2])], [2])
    proposed = manifest("AdamW", [param("b", [2, 2]), param("a", [2, 2])], [2])
    report = compare_manifests(saved, proposed)
    assert report["verdict"] == VERDICT_UNSAFE
    assert report["requires_repair"] is True
    assert report["permutation_available"] is True
    slots = report["misassigned_slots"]
    assert len(slots) == 2
    assert slots[0]["slot"] == 0
    assert slots[0]["saved_owner"] == "a"
    assert slots[0]["proposed_owner"] == "b"
    assert slots[0]["true_saved_slot"] == 1
    assert slots[0]["shape_identical"] is True
    assert slots[0]["affected_state_keys"] == ["exp_avg", "exp_avg_sq", "step"]
    assert slots[1]["saved_owner"] == "b"
    assert slots[1]["proposed_owner"] == "a"
    assert slots[1]["true_saved_slot"] == 0


def test_mixed_shape_reorder_flags_position_shape_mismatches():
    saved = manifest("Adam", [param("w", [2, 2]), param("b", [2])], [2])
    proposed = manifest("Adam", [param("b", [2]), param("w", [2, 2])], [2])
    report = compare_manifests(saved, proposed)
    assert report["verdict"] == VERDICT_UNSAFE
    assert report["repairable"] is True
    assert len(report["misassigned_slots"]) == 2
    assert len(report["position_shape_mismatches"]) == 2
    assert all(not item["shape_identical"] for item in report["misassigned_slots"])
    plan = plan_repair(saved, proposed)
    assert plan["status"] == "repair"
    assert plan["permutation"] == [1, 0]


def test_unchanged_layout_is_safe():
    doc = manifest("SGD", [param("a", [2, 2]), param("b", [2])], [1, 1])
    report = compare_manifests(doc, manifest("SGD", [param("a", [2, 2]), param("b", [2])], [1, 1]))
    assert report["verdict"] == VERDICT_SAFE
    assert report["requires_repair"] is False
    assert report["misassigned_slots"] == []
    assert report["permutation_available"] is False
    plan = plan_repair(doc, manifest("SGD", [param("a", [2, 2]), param("b", [2])], [1, 1]))
    assert plan["status"] == "no_action"
    assert plan["changes_required"] is False
    assert "slot_map" not in plan


def test_declared_renames_preserve_safe_identity():
    saved = manifest("AdamW", [param("a", [2]), param("b", [2])], [2])
    proposed = manifest(
        "AdamW", [param("x", [2]), param("y", [2])], [2], renames={"a": "x", "b": "y"}
    )
    report = compare_manifests(saved, proposed)
    assert report["verdict"] == VERDICT_SAFE
    assert plan_repair(saved, proposed)["status"] == "no_action"

    # Renames supplied programmatically (e.g. CLI --rename) behave identically.
    proposed_no_decl = manifest("AdamW", [param("x", [2]), param("y", [2])], [2])
    report_cli = compare_manifests(saved, proposed_no_decl, renames={"a": "x", "b": "y"})
    assert report_cli["verdict"] == VERDICT_SAFE


def test_alias_preserves_identity_safe():
    saved = manifest("AdamW", [param("a", [2]), param("b", [2])], [2])
    proposed = manifest(
        "AdamW",
        [param("x", [2], aliases=["a"]), param("y", [2], aliases=["b"])],
        [2],
    )
    report = compare_manifests(saved, proposed)
    assert report["verdict"] == VERDICT_SAFE


def test_declared_rename_plus_reorder_is_unsafe():
    saved = manifest("AdamW", [param("a", [2]), param("b", [2])], [2])
    proposed = manifest(
        "AdamW", [param("y", [2]), param("x", [2])], [2], renames={"a": "x", "b": "y"}
    )
    report = compare_manifests(saved, proposed)
    assert report["verdict"] == VERDICT_UNSAFE
    slots = report["misassigned_slots"]
    assert [(s["saved_owner"], s["proposed_owner"]) for s in slots] == [
        ("a", "y"),
        ("b", "x"),
    ]
    plan = plan_repair(saved, proposed)
    assert plan["status"] == "repair"
    assert plan["permutation"] == [1, 0]


def test_undeclared_rename_is_ambiguous_and_never_repaired():
    saved = manifest("AdamW", [param("a", [2]), param("b", [2])], [2])
    proposed = manifest("AdamW", [param("x", [2]), param("y", [2])], [2])
    report = compare_manifests(saved, proposed)
    assert report["verdict"] == VERDICT_AMBIGUOUS
    assert any("unmatched_proposed_parameter" in r for r in report["ambiguous_reasons"])
    assert report["permutation_available"] is False
    plan = plan_repair(saved, proposed)
    assert plan["status"] == "abstained"
    assert plan["repairable"] is False
    for field in ("slot_map", "permutation", "param_groups"):
        assert field not in plan


def test_alias_conflict_is_ambiguous():
    saved = manifest("AdamW", [param("a", [2]), param("b", [2])], [2])
    proposed = manifest("AdamW", [param("a", [2]), param("b", [2], aliases=["a"])], [2])
    report = compare_manifests(saved, proposed)
    assert report["verdict"] == VERDICT_AMBIGUOUS
    assert any("conflicting_identity_candidates" in r for r in report["ambiguous_reasons"])
    assert plan_repair(saved, proposed)["status"] == "abstained"


def test_parameter_count_mismatch_is_ambiguous():
    saved = manifest("AdamW", [param("a", [2]), param("b", [2])], [2])
    proposed = manifest("AdamW", [param("a", [2])], [1])
    report = compare_manifests(saved, proposed)
    assert report["verdict"] == VERDICT_AMBIGUOUS
    assert any("parameter_count_mismatch" in r for r in report["ambiguous_reasons"])


def test_group_structure_change_alone_is_unsafe_load_blocker():
    saved = manifest(
        "AdamW",
        [param("a", [2]), param("b", [2]), param("c", [2]), param("d", [2])],
        [2, 2],
    )
    proposed = manifest(
        "AdamW",
        [param("a", [2]), param("b", [2]), param("c", [2]), param("d", [2])],
        [1, 3],
    )
    report = compare_manifests(saved, proposed)
    assert report["verdict"] == VERDICT_UNSAFE
    assert report["misassigned_slots"] == []
    assert report["group_structure"]["native_compatible"] is False
    assert any("group_structure_incompatible" in b for b in report["load_blockers"])
    plan = plan_repair(saved, proposed)
    assert plan["status"] == "repair"
    assert plan["moves"] == []
    assert [g["params"] for g in plan["param_groups"]] == [[0], [1, 2, 3]]
    assert plan["verification"]["groups_rebuilt"] is True


def test_matched_shape_mismatch_is_unsafe_but_not_auto_repaired():
    saved = manifest("AdamW", [param("a", [2, 2])], [1])
    proposed = manifest("AdamW", [param("a", [4])], [1])
    report = compare_manifests(saved, proposed)
    assert report["verdict"] == VERDICT_UNSAFE
    assert len(report["matched_shape_mismatches"]) == 1
    assert report["repairable"] is False
    plan = plan_repair(saved, proposed)
    assert plan["status"] == "abstained"
    assert any(r.startswith("matched_shape_mismatch") for r in plan["reasons"])
    assert "slot_map" not in plan


def test_optimizer_type_mismatch_is_ambiguous():
    saved = manifest("Adam", [param("a", [2])], [1])
    proposed = manifest("AdamW", [param("a", [2])], [1])
    report = compare_manifests(saved, proposed)
    assert report["verdict"] == VERDICT_AMBIGUOUS
    assert any("optimizer_type_mismatch" in r for r in report["ambiguous_reasons"])
    assert plan_repair(saved, proposed)["status"] == "abstained"


def test_format_diagnostic_human_outputs():
    saved = manifest("AdamW", [param("a", [2]), param("b", [2])], [2])
    swapped = manifest("AdamW", [param("b", [2]), param("a", [2])], [2])
    text = format_diagnostic(compare_manifests(saved, swapped))
    assert "UNSAFE RESUME" in text
    assert "Saved owner     a" in text
    assert "Proposed owner  b" in text
    assert "Shape           identical" in text
    assert "Affected state  exp_avg, exp_avg_sq, step" in text
    assert "Verified permutation available." in text

    safe_text = format_diagnostic(
        compare_manifests(saved, manifest("AdamW", [param("a", [2]), param("b", [2])], [2]))
    )
    assert "SAFE RESUME" in safe_text

    amb_text = format_diagnostic(
        compare_manifests(saved, manifest("AdamW", [param("x", [2]), param("y", [2])], [2]))
    )
    assert "AMBIGUOUS RESUME" in amb_text
    assert "unmatched_proposed_parameter" in amb_text
