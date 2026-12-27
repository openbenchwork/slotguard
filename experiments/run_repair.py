#!/usr/bin/env python3
"""Verify repair plans with native PyTorch load_state_dict on synthetic tensors."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from slotguard import (  # noqa: E402
    build_repaired_state_dict,
    plan_repair,
    state_keys_for,
)

CASES = ROOT / "reports" / "cases.json"
REPORT = ROOT / "reports" / "repair.json"


def _hyper_kwargs(hyper: dict[str, Any]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    for key, value in hyper.items():
        if key in {"params", "param_names"}:
            continue
        if key == "betas" and isinstance(value, list):
            kwargs[key] = tuple(value)
        else:
            kwargs[key] = value
    return kwargs


def _build_torch_optimizer(manifest: dict[str, Any]):
    opt_type = manifest["optimizer"]["type"]
    opt_cls = getattr(torch.optim, opt_type)
    params = [
        torch.nn.Parameter(
            torch.zeros(tuple(param["shape"]), dtype=torch.float32, requires_grad=True)
        )
        for param in manifest["parameters"]
    ]
    groups = []
    for group in manifest["groups"]:
        group_params = [params[i] for i in group["param_indices"]]
        kwargs = _hyper_kwargs(group.get("hyperparameters") or {})
        groups.append({"params": group_params, **kwargs})
    optimizer = opt_cls(groups)
    flattened = [p for group in optimizer.param_groups for p in group["params"]]
    if [id(p) for p in flattened] != [id(p) for p in params]:
        raise RuntimeError("optimizer constructor did not preserve manifest parameter order")
    return optimizer, params


def _slot_keys(manifest: dict[str, Any], index: int) -> list[str]:
    keys = state_keys_for(manifest, index)
    if not keys:
        keys = manifest["optimizer"].get("state_keys") or []
    return sorted(str(k) for k in keys)


def _make_marker(slot: int, key_index: int, shape: list[int], key: str) -> torch.Tensor:
    marker = float(slot * 100 + key_index + 1)
    if key == "step":
        return torch.tensor(marker, dtype=torch.float32)
    return torch.full(tuple(shape), marker, dtype=torch.float32)


def _build_saved_state(saved_manifest: dict[str, Any]):
    optimizer, params = _build_torch_optimizer(saved_manifest)
    saved_keys: list[list[str]] = []
    expected_markers: dict[tuple[int, str], torch.Tensor] = {}
    for slot, (param, manifest_param) in enumerate(
        zip(params, saved_manifest["parameters"], strict=True)
    ):
        keys = _slot_keys(saved_manifest, slot)
        saved_keys.append(keys)
        state: dict[str, torch.Tensor] = {}
        for key_index, key in enumerate(keys):
            marker = _make_marker(slot, key_index, manifest_param["shape"], key)
            state[key] = marker
            expected_markers[(slot, key)] = marker.clone()
        optimizer.state[param] = state
    state_dict = optimizer.state_dict()
    if sorted(state_dict["state"].keys()) != list(range(len(params))):
        raise RuntimeError("saved state dict keys do not match slot count")
    return state_dict, saved_keys, expected_markers


def _verify_proposed_state(
    optimizer: torch.optim.Optimizer,
    params: list[torch.nn.Parameter],
    truth_slot_map: list[int],
    saved_keys: list[list[str]],
    expected_markers: dict[tuple[int, str], torch.Tensor],
) -> tuple[bool, list[dict[str, Any]]]:
    failures: list[dict[str, Any]] = []
    for proposed_slot, param in enumerate(params):
        expected_saved_slot = truth_slot_map[proposed_slot]
        expected_keys = saved_keys[expected_saved_slot]
        loaded_state = optimizer.state.get(param, {})
        loaded_keys = sorted(str(k) for k in loaded_state.keys())
        if loaded_keys != sorted(expected_keys):
            failures.append(
                {
                    "proposed_slot": proposed_slot,
                    "expected_saved_slot": expected_saved_slot,
                    "reason": "state_key_set_mismatch",
                    "loaded_keys": loaded_keys,
                    "expected_keys": expected_keys,
                }
            )
            continue
        for key in expected_keys:
            expected = expected_markers[(expected_saved_slot, key)]
            actual = loaded_state[key]
            if not isinstance(actual, torch.Tensor) or not torch.equal(actual, expected):
                failures.append(
                    {
                        "proposed_slot": proposed_slot,
                        "expected_saved_slot": expected_saved_slot,
                        "reason": "state_value_or_shape_mismatch",
                        "key": key,
                        "actual_shape": list(actual.shape)
                        if isinstance(actual, torch.Tensor)
                        else None,
                        "expected_shape": list(expected.shape),
                    }
                )
    # Every expected marker must appear exactly once across the proposed state.
    all_loaded = [
        optimizer.state[p][key]
        for p in params
        for key in sorted(optimizer.state.get(p, {}).keys())
        if isinstance(optimizer.state[p][key], torch.Tensor)
    ]
    if len(all_loaded) != len(expected_markers):
        failures.append(
            {
                "reason": "total_state_tensor_count_mismatch",
                "loaded": len(all_loaded),
                "expected": len(expected_markers),
            }
        )
    return (len(failures) == 0), failures


def main() -> int:
    torch.set_num_threads(1)
    raw = CASES.read_bytes()
    cases_doc = json.loads(raw)
    cases_sha256 = hashlib.sha256(raw).hexdigest()
    cases = cases_doc["cases"]

    details: list[dict[str, Any]] = []
    ambiguous_details: list[dict[str, Any]] = []
    safe_details: list[dict[str, Any]] = []

    unsafe_cases = [c for c in cases if c["label"] == "unsafe"]
    safe_cases = [c for c in cases if c["label"] == "safe"]
    ambiguous_cases = [c for c in cases if c["label"] == "ambiguous"]

    verified_repairs = 0
    exact_repairs = 0
    misassigned_repairs = 0
    native_load_failures = 0
    plan_truth_mismatches = 0

    for case in unsafe_cases:
        saved = case["saved"]
        proposed = case["proposed"]
        truth = case["truth_slot_map"]
        plan = plan_repair(saved, proposed)
        detail: dict[str, Any] = {
            "case_id": case["case_id"],
            "optimizer": case["optimizer"],
            "category": case["category"],
            "plan_status": plan.get("status"),
            "plan_truth_matches": False,
            "native_load_succeeded": False,
            "exact_slot_owner_equality": False,
            "verified": False,
            "error": None,
            "moves": len(plan.get("moves") or []),
        }
        if plan.get("status") != "repair":
            detail["error"] = f"plan status {plan.get('status')!r}: {plan.get('reasons')}"
            details.append(detail)
            continue

        permutation = plan.get("permutation")
        plan_truth_matches = permutation == truth
        detail["plan_truth_matches"] = plan_truth_matches
        if not plan_truth_matches:
            plan_truth_mismatches += 1

        try:
            saved_state_dict, saved_keys, expected_markers = _build_saved_state(saved)
            repaired_state_dict = build_repaired_state_dict(saved_state_dict, plan)
            proposed_opt, proposed_params = _build_torch_optimizer(proposed)
            proposed_opt.load_state_dict(repaired_state_dict)
            detail["native_load_succeeded"] = True
            exact, failures = _verify_proposed_state(
                proposed_opt,
                proposed_params,
                truth,
                saved_keys,
                expected_markers,
            )
            detail["exact_slot_owner_equality"] = exact
            if not exact:
                detail["failures"] = failures[:10]
            verified = bool(plan_truth_matches and exact)
            detail["verified"] = verified
            if exact:
                exact_repairs += 1
            if verified:
                verified_repairs += 1
            if not plan_truth_matches or not exact:
                misassigned_repairs += 1
        except Exception as exc:
            detail["error"] = f"{type(exc).__name__}: {exc}"
            if not detail["native_load_succeeded"]:
                native_load_failures += 1
            if not plan_truth_matches:
                misassigned_repairs += 1
        details.append(detail)

    ambiguous_auto_repaired = 0
    for case in ambiguous_cases:
        plan = plan_repair(case["saved"], case["proposed"])
        repair_payload = bool(
            plan.get("status") not in (None, "abstained", "no_action")
            or "slot_map" in plan
            or "permutation" in plan
            or "param_groups" in plan
        )
        auto = plan.get("status") == "repair" or (
            repair_payload and plan.get("status") != "no_action"
        )
        if auto:
            ambiguous_auto_repaired += 1
            ambiguous_details.append(
                {
                    "case_id": case["case_id"],
                    "plan_status": plan.get("status"),
                    "auto_repaired": True,
                }
            )

    safe_no_action = 0
    for case in safe_cases:
        plan = plan_repair(case["saved"], case["proposed"])
        if plan.get("status") == "no_action":
            safe_no_action += 1
        else:
            safe_details.append(
                {"case_id": case["case_id"], "plan_status": plan.get("status")}
            )

    output = {
        "schema_version": 1,
        "input": "reports/cases.json",
        "input_cases_sha256": cases_sha256,
        "optimizer_versions": {
            "torch": torch.__version__,
            "python": sys.version.split()[0],
        },
        "unsafe_cases": len(unsafe_cases),
        "repair_attempts": len(unsafe_cases),
        "verified_unambiguous_repairs": verified_repairs,
        "exact_slot_owner_equality_repairs": exact_repairs,
        "repairs_with_misassigned_slots": misassigned_repairs,
        "native_load_failures": native_load_failures,
        "plan_truth_mismatches": plan_truth_mismatches,
        "safe_cases": len(safe_cases),
        "safe_no_action": safe_no_action,
        "safe_unexpected_action": len(safe_details),
        "ambiguous_checked": len(ambiguous_cases),
        "ambiguous_auto_repaired": ambiguous_auto_repaired,
        "ambiguous_failures": ambiguous_details,
        "details": details,
        "safe_failures": safe_details,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"wrote {REPORT.relative_to(ROOT)}: verified_repairs={verified_repairs} "
        f"exact={exact_repairs} misassigned={misassigned_repairs} "
        f"ambiguous_auto_repaired={ambiguous_auto_repaired}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
