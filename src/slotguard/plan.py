"""Repair plan generation and state-dict rewriting (pure Python, no tensors)."""

from __future__ import annotations

import copy
from typing import Any

from .compare import VERDICT_AMBIGUOUS, VERDICT_SAFE, VERDICT_UNSAFE, compare_manifests
from .manifest import SCHEMA_VERSION, state_keys_for


def _clean_hyperparameters(hyper: dict[str, Any] | None) -> dict[str, Any]:
    if not hyper:
        return {}
    return {
        key: copy.deepcopy(value)
        for key, value in hyper.items()
        if key not in {"params", "param_names"}
    }


def plan_repair(
    saved: dict[str, Any],
    proposed: dict[str, Any],
    renames: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Generate a verified repair plan, or explicitly abstain.

    The returned plan is JSON-serializable.  Ambiguous layouts never contain a
    slot map, permutation, or rebuilt parameter groups.
    """

    report = compare_manifests(saved, proposed, renames=renames)
    verdict = report["verdict"]
    base: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "optimizer": report.get("optimizer"),
        "verdict": verdict,
        "parameter_count": report.get("parameter_count"),
        "summary": report.get("summary", {}),
    }

    if verdict == VERDICT_AMBIGUOUS:
        return {
            **base,
            "status": "abstained",
            "repairable": False,
            "verified_permutation": False,
            "reasons": list(report.get("ambiguous_reasons") or []),
        }

    if verdict == VERDICT_SAFE:
        return {
            **base,
            "status": "no_action",
            "changes_required": False,
            "repairable": False,
            "verified_permutation": False,
            "reasons": [],
        }

    if verdict != VERDICT_UNSAFE:
        return {
            **base,
            "status": "abstained",
            "repairable": False,
            "verified_permutation": False,
            "reasons": [f"unexpected_verdict:{verdict}"],
        }

    if not report.get("repairable"):
        reasons = [
            f"matched_shape_mismatch: saved {item['saved_owner']} {item['saved_shape']} "
            f"vs proposed {item['proposed_owner']} {item['proposed_shape']}"
            for item in report.get("matched_shape_mismatches") or []
        ]
        if not reasons:
            reasons = ["layout_not_repairable"]
        return {
            **base,
            "status": "abstained",
            "repairable": False,
            "verified_permutation": False,
            "reasons": reasons,
        }

    saved_params = saved["parameters"]
    proposed_params = proposed["parameters"]
    n = len(proposed_params)

    # Recompute the identity mapping independently of the compare report's
    # display fields so the plan is self-verifying.
    from .compare import resolve_identities

    mapping, reasons = resolve_identities(saved, proposed, renames)
    if mapping is None:
        return {
            **base,
            "status": "abstained",
            "repairable": False,
            "verified_permutation": False,
            "reasons": reasons,
        }

    slot_map: list[dict[str, Any]] = []
    moves: list[dict[str, Any]] = []
    for j in range(n):
        saved_slot = mapping[j]
        s_param = saved_params[saved_slot]
        p_param = proposed_params[j]
        entry = {
            "proposed_slot": j,
            "saved_slot": saved_slot,
            "proposed_owner": p_param["name"],
            "saved_owner": s_param["name"],
            "shape": list(p_param["shape"]),
            "state_keys": state_keys_for(saved, saved_slot) or state_keys_for(proposed, j),
        }
        slot_map.append(entry)
        if saved_slot != j:
            moves.append(
                {
                    "proposed_slot": j,
                    "saved_slot": saved_slot,
                    "proposed_owner": p_param["name"],
                    "saved_owner_at_raw_slot": saved_params[j]["name"],
                }
            )

    permutation = [entry["saved_slot"] for entry in slot_map]
    saved_group_sizes = [len(g["param_indices"]) for g in saved["groups"]]
    proposed_group_sizes = [len(g["param_indices"]) for g in proposed["groups"]]
    groups_compatible = saved_group_sizes == proposed_group_sizes

    param_groups: list[dict[str, Any]] = []
    for gi, group in enumerate(proposed["groups"]):
        if groups_compatible and gi < len(saved["groups"]):
            hyper = _clean_hyperparameters(saved["groups"][gi].get("hyperparameters"))
        else:
            hyper = {}
        if not hyper:
            hyper = _clean_hyperparameters(group.get("hyperparameters"))
        if not hyper and gi < len(saved["groups"]):
            hyper = _clean_hyperparameters(saved["groups"][gi].get("hyperparameters"))
        param_groups.append({"params": list(group["param_indices"]), **hyper})

    bijective = sorted(permutation) == list(range(n))
    all_slots_mapped = len(slot_map) == n and all(
        entry["proposed_slot"] == j for j, entry in enumerate(slot_map)
    )
    all_shapes_match = all(
        saved_params[mapping[j]]["shape"] == proposed_params[j]["shape"] for j in range(n)
    )
    flattened_group_params: list[int] = []
    for group in param_groups:
        flattened_group_params.extend(group["params"])
    group_plan_valid = flattened_group_params == list(range(n))
    verified = bijective and all_slots_mapped and all_shapes_match and group_plan_valid

    if not verified:
        reasons: list[str] = []
        if not bijective:
            reasons.append("permutation_not_bijective")
        if not all_slots_mapped:
            reasons.append("slots_not_fully_mapped")
        if not all_shapes_match:
            reasons.append("matched_shapes_differ")
        if not group_plan_valid:
            reasons.append("group_plan_does_not_partition_proposed_order")
        return {
            **base,
            "status": "abstained",
            "repairable": False,
            "verified_permutation": False,
            "reasons": reasons,
        }

    return {
        **base,
        "status": "repair",
        "repairable": True,
        "changes_required": True,
        "verified_permutation": True,
        "reasons": [],
        "slot_map": slot_map,
        "permutation": permutation,
        "moves": moves,
        "param_groups": param_groups,
        "verification": {
            "bijective": bijective,
            "all_slots_mapped": all_slots_mapped,
            "all_matched_shapes_equal": all_shapes_match,
            "group_plan_valid": group_plan_valid,
            "slot_count": n,
            "move_count": len(moves),
            "groups_rebuilt": not groups_compatible,
        },
        "load_blockers": list(report.get("load_blockers") or []),
    }


def build_repaired_state_dict(
    saved_state_dict: dict[str, Any],
    plan: dict[str, Any],
) -> dict[str, Any]:
    """Rewrite a native PyTorch optimizer state_dict according to a repair plan.

    The returned mapping is compatible with native
    ``optimizer.load_state_dict(...)`` on the proposed optimizer layout.
    The input state dict is not mutated.
    """

    if not isinstance(saved_state_dict, dict):
        raise ValueError("saved_state_dict must be a mapping")
    if plan.get("status") != "repair":
        raise ValueError(
            f"cannot apply a plan with status {plan.get('status')!r}; only 'repair' plans apply"
        )
    verification = plan.get("verification")
    if not isinstance(verification, dict) or not plan.get("verified_permutation"):
        raise ValueError("plan is missing a verified permutation")
    slot_map = plan.get("slot_map")
    permutation = plan.get("permutation")
    param_groups = plan.get("param_groups")
    if not isinstance(slot_map, list) or not isinstance(permutation, list):
        raise ValueError("plan is missing slot_map/permutation")
    if not isinstance(param_groups, list) or not param_groups:
        raise ValueError("plan is missing param_groups")

    n = len(slot_map)
    if len(permutation) != n:
        raise ValueError("plan permutation length does not match slot_map")
    if sorted(permutation) != list(range(n)):
        raise ValueError("plan permutation is not a bijection on 0..N-1")
    for j, entry in enumerate(slot_map):
        if entry.get("proposed_slot") != j:
            raise ValueError("plan slot_map is not ordered by proposed slot")
        if entry.get("saved_slot") != permutation[j]:
            raise ValueError("plan slot_map and permutation disagree")

    state = saved_state_dict.get("state")
    if not isinstance(state, dict):
        raise ValueError("saved_state_dict must contain a 'state' mapping")
    saved_slots = set(permutation)
    unknown_keys = [key for key in state if not isinstance(key, int) or key not in saved_slots]
    if unknown_keys:
        raise ValueError(f"state dict contains unmapped state keys: {unknown_keys[:5]!r}")

    new_state: dict[int, Any] = {}
    for proposed_slot in range(n):
        saved_slot = permutation[proposed_slot]
        if saved_slot in state:
            new_state[proposed_slot] = copy.deepcopy(state[saved_slot])

    new_groups: list[dict[str, Any]] = []
    flattened: list[int] = []
    for group in param_groups:
        if not isinstance(group, dict) or "params" not in group:
            raise ValueError("plan param_groups entries must be objects with 'params'")
        new_groups.append(copy.deepcopy(group))
        flattened.extend(group["params"])
    if flattened != list(range(n)):
        raise ValueError("plan param_groups do not partition proposed parameter order")

    return {"state": new_state, "param_groups": new_groups}
