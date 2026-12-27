from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from helpers import manifest, param
from slotguard import build_repaired_state_dict, plan_repair

ROOT = Path(__file__).resolve().parents[1]


def test_plan_repair_permutation_bijection_and_hyperparams_semantics():
    saved = manifest(
        "AdamW",
        [param("a", [2]), param("b", [3]), param("c", [2])],
        [2, 1],
        hyperparams=[
            {
                "lr": 0.01,
                "betas": [0.9, 0.999],
                "eps": 1e-8,
                "weight_decay": 0.1,
                "amsgrad": False,
            },
            {
                "lr": 0.001,
                "betas": [0.9, 0.999],
                "eps": 1e-8,
                "weight_decay": 0.0,
                "amsgrad": False,
            },
        ],
    )
    proposed = manifest(
        "AdamW",
        [param("b", [3]), param("a", [2]), param("c", [2])],
        [2, 1],
        hyperparams=[
            {"lr": 0.5, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0, "amsgrad": False},
            {"lr": 0.5, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0, "amsgrad": False},
        ],
    )
    plan = plan_repair(saved, proposed)
    assert plan["status"] == "repair"
    assert plan["verified_permutation"] is True
    assert plan["permutation"] == [1, 0, 2]
    assert sorted(plan["permutation"]) == [0, 1, 2]
    assert len(plan["slot_map"]) == 3
    assert plan["verification"]["bijective"] is True
    assert plan["verification"]["all_matched_shapes_equal"] is True
    assert plan["verification"]["group_plan_valid"] is True
    assert plan["verification"]["slot_count"] == 3
    assert plan["verification"]["move_count"] == 2
    assert plan["verification"]["groups_rebuilt"] is False
    # Groups are structurally compatible: plan preserves checkpoint hyperparameters.
    assert plan["param_groups"][0]["lr"] == 0.01
    assert plan["param_groups"][1]["lr"] == 0.001
    assert plan["param_groups"][0]["params"] == [0, 1]
    assert plan["param_groups"][1]["params"] == [2]


def test_group_rebuild_uses_proposed_hyperparameters_when_structure_changes():
    saved = manifest(
        "AdamW",
        [param("a", [2]), param("b", [2]), param("c", [2])],
        [3],
        hyperparams=[
            {"lr": 0.01, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.1, "amsgrad": False}
        ],
    )
    proposed = manifest(
        "AdamW",
        [param("a", [2]), param("b", [2]), param("c", [2])],
        [1, 2],
        hyperparams=[
            {"lr": 0.2, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0, "amsgrad": False},
            {"lr": 0.3, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0, "amsgrad": False},
        ],
    )
    plan = plan_repair(saved, proposed)
    assert plan["status"] == "repair"
    assert plan["permutation"] == [0, 1, 2]
    assert plan["verification"]["groups_rebuilt"] is True
    assert [g["lr"] for g in plan["param_groups"]] == [0.2, 0.3]
    assert [g["params"] for g in plan["param_groups"]] == [[0], [1, 2]]


def test_build_repaired_state_dict_remaps_state_without_mutating_input():
    saved_state_dict = {
        "state": {
            0: {"exp_avg": [1.0]},
            1: {"exp_avg": [2.0]},
        },
        "param_groups": [{"params": [0, 1], "lr": 0.1}],
    }
    original = copy.deepcopy(saved_state_dict)
    plan = {
        "status": "repair",
        "verified_permutation": True,
        "verification": {"bijective": True},
        "permutation": [1, 0],
        "slot_map": [
            {"proposed_slot": 0, "saved_slot": 1},
            {"proposed_slot": 1, "saved_slot": 0},
        ],
        "param_groups": [{"params": [0, 1], "lr": 0.1}],
    }
    repaired = build_repaired_state_dict(saved_state_dict, plan)
    assert repaired["state"] == {0: {"exp_avg": [2.0]}, 1: {"exp_avg": [1.0]}}
    assert repaired["param_groups"] == [{"params": [0, 1], "lr": 0.1}]
    assert saved_state_dict == original
    repaired["state"][0]["exp_avg"].append(99.0)
    assert saved_state_dict == original


def test_build_repaired_state_dict_rejects_non_repair_plan():
    for status in ("abstained", "no_action"):
        plan = {
            "status": status,
            "verified_permutation": False,
            "slot_map": [],
            "permutation": [],
            "param_groups": [],
        }
        with pytest.raises(ValueError, match="only 'repair' plans"):
            build_repaired_state_dict({"state": {}, "param_groups": []}, plan)


def test_build_repaired_state_dict_rejects_invalid_permutation_and_unknown_keys():
    saved_state_dict = {"state": {0: {"v": 1}}, "param_groups": [{"params": [0]}]}
    base_plan = {
        "status": "repair",
        "verified_permutation": True,
        "verification": {"bijective": True},
        "slot_map": [{"proposed_slot": 0, "saved_slot": 0}],
        "permutation": [0],
        "param_groups": [{"params": [0], "lr": 0.1}],
    }
    bad_perm = dict(base_plan, permutation=[1])
    with pytest.raises(ValueError, match="bijection"):
        build_repaired_state_dict(saved_state_dict, bad_perm)

    unknown = {"state": {0: {"v": 1}, 5: {"v": 2}}, "param_groups": [{"params": [0]}]}
    with pytest.raises(ValueError, match="unmapped state keys"):
        build_repaired_state_dict(unknown, base_plan)


def test_plan_for_checked_in_ambiguous_cases_always_abstains_without_repair_payload():
    cases_doc = json.loads((ROOT / "reports" / "cases.json").read_text(encoding="utf-8"))
    ambiguous = [case for case in cases_doc["cases"] if case["label"] == "ambiguous"]
    assert len(ambiguous) == 60
    for case in ambiguous:
        plan = plan_repair(case["saved"], case["proposed"])
        assert plan["status"] == "abstained", case["case_id"]
        for field in ("slot_map", "permutation", "param_groups"):
            assert field not in plan, case["case_id"]
