"""Metadata-only comparison of saved and proposed optimizer layouts."""

from __future__ import annotations

from typing import Any

from .manifest import SCHEMA_VERSION, state_keys_for, validate_manifest

VERDICT_UNSAFE = "UNSAFE_RESUME"
VERDICT_SAFE = "SAFE"
VERDICT_AMBIGUOUS = "AMBIGUOUS"


def _param_tokens(param: dict[str, Any]) -> list[str]:
    tokens = [param["name"]]
    tokens.extend(param.get("aliases") or [])
    return tokens


def _merge_renames(
    saved: dict[str, Any],
    proposed: dict[str, Any],
    renames: dict[str, str] | None,
) -> tuple[dict[str, str], list[str]]:
    merged: dict[str, str] = {}
    reasons: list[str] = []
    sources = [
        ("saved.renames", saved.get("renames") or {}),
        ("proposed.renames", proposed.get("renames") or {}),
        ("cli.renames", renames or {}),
    ]
    for source_name, mapping in sources:
        for old, new in mapping.items():
            if old in merged and merged[old] != new:
                reasons.append(
                    f"conflicting_rename_declaration: {old!r} -> {merged[old]!r} "
                    f"(and {new!r} from {source_name})"
                )
            else:
                merged[old] = new
    return merged, reasons


def resolve_identities(
    saved: dict[str, Any],
    proposed: dict[str, Any],
    renames: dict[str, str] | None = None,
) -> tuple[list[int] | None, list[str]]:
    """Resolve proposed parameter positions to saved parameter positions.

    Returns ``(mapping, reasons)`` where ``mapping[j]`` is the saved parameter
    index holding the state that belongs to proposed parameter ``j``.  When
    identity is not uniquely resolved, ``mapping`` is ``None`` and ``reasons``
    lists every ambiguity found.
    """

    saved_params = saved["parameters"]
    proposed_params = proposed["parameters"]
    if len(saved_params) != len(proposed_params):
        return None, [
            "parameter_count_mismatch: "
            f"saved={len(saved_params)} proposed={len(proposed_params)}"
        ]

    merged_renames, reasons = _merge_renames(saved, proposed, renames)

    saved_tokens: dict[str, int] = {}
    token_conflicts: set[str] = set()
    for i, param in enumerate(saved_params):
        for token in _param_tokens(param):
            existing = saved_tokens.get(token)
            if existing is not None and existing != i:
                token_conflicts.add(token)
            else:
                saved_tokens[token] = i
    for token in sorted(token_conflicts):
        reasons.append(f"duplicate_saved_identity_token: {token!r}")

    for old, new in merged_renames.items():
        if old not in saved_tokens:
            reasons.append(f"rename_source_not_found: {old!r}")
            continue
        target_saved = saved_tokens[old]
        existing = saved_tokens.get(new)
        if existing is not None and existing != target_saved:
            reasons.append(
                f"rename_target_collision: {new!r} already identifies "
                f"{saved_params[existing]['name']!r}"
            )
            continue
        saved_tokens[new] = target_saved

    mapping: list[int] = [-1] * len(proposed_params)
    used_saved: dict[int, int] = {}
    for j, param in enumerate(proposed_params):
        candidates: set[int] = set()
        for token in _param_tokens(param):
            if token in saved_tokens:
                candidates.add(saved_tokens[token])
        if len(candidates) == 0:
            reasons.append(
                f"unmatched_proposed_parameter: {param['name']!r} has no saved identity"
            )
        elif len(candidates) > 1:
            names = sorted(saved_params[i]["name"] for i in candidates)
            reasons.append(
                f"conflicting_identity_candidates: {param['name']!r} matches {names}"
            )
        else:
            saved_idx = next(iter(candidates))
            if saved_idx in used_saved:
                reasons.append(
                    f"duplicate_proposed_match: saved parameter "
                    f"{saved_params[saved_idx]['name']!r} matches both "
                    f"{proposed_params[used_saved[saved_idx]]['name']!r} and {param['name']!r}"
                )
            else:
                used_saved[saved_idx] = j
                mapping[j] = saved_idx

    for i, param in enumerate(saved_params):
        if i not in used_saved:
            reasons.append(f"unmatched_saved_parameter: {param['name']!r}")

    if reasons:
        return None, reasons
    if any(idx < 0 for idx in mapping):
        return None, ["unresolved_identity_without_reason"]
    if len(set(mapping)) != len(mapping):
        return None, ["identity_mapping_not_bijective"]
    return mapping, []


def compare_manifests(
    saved: dict[str, Any],
    proposed: dict[str, Any],
    renames: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Compare a saved checkpoint manifest with a proposed optimizer layout."""

    validate_manifest(saved, role="saved manifest")
    validate_manifest(proposed, role="proposed manifest")

    saved_opt = saved["optimizer"]
    proposed_opt = proposed["optimizer"]
    saved_params = saved["parameters"]
    proposed_params = proposed["parameters"]
    saved_slots = saved.get("state_slots")
    saved_group_sizes = [len(g["param_indices"]) for g in saved["groups"]]
    proposed_group_sizes = [len(g["param_indices"]) for g in proposed["groups"]]
    groups_compatible = saved_group_sizes == proposed_group_sizes

    base: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "optimizer": proposed_opt.get("type"),
        "saved_optimizer": saved_opt.get("type"),
        "parameter_count": len(proposed_params),
        "saved_parameter_count": len(saved_params),
        "group_structure": {
            "saved_group_sizes": saved_group_sizes,
            "proposed_group_sizes": proposed_group_sizes,
            "native_compatible": groups_compatible,
        },
        "misassigned_slots": [],
        "position_shape_mismatches": [],
        "matched_shape_mismatches": [],
        "load_blockers": [],
        "ambiguous_reasons": [],
        "warnings": [],
        "requires_repair": False,
        "repairable": False,
        "permutation_available": False,
    }

    mismatch_reasons: list[str] = []
    if saved_opt.get("type") != proposed_opt.get("type"):
        mismatch_reasons.append(
            f"optimizer_type_mismatch: saved={saved_opt.get('type')!r} "
            f"proposed={proposed_opt.get('type')!r}"
        )
        base["ambiguous_reasons"] = mismatch_reasons
        base["verdict"] = VERDICT_AMBIGUOUS
        base["repair_status"] = "abstained"
        return base

    mapping, reasons = resolve_identities(saved, proposed, renames)
    if mapping is None:
        base["ambiguous_reasons"] = reasons
        base["verdict"] = VERDICT_AMBIGUOUS
        base["repair_status"] = "abstained"
        return base

    # mapping[j] == saved slot holding the state that belongs to proposed slot j.
    n = len(proposed_params)
    misassigned: list[dict[str, Any]] = []
    matched_shape_mismatches: list[dict[str, Any]] = []
    position_shape_mismatches: list[dict[str, Any]] = []

    for j in range(n):
        saved_idx = mapping[j]
        s_param = saved_params[saved_idx]
        p_param = proposed_params[j]
        if s_param["shape"] != p_param["shape"]:
            matched_shape_mismatches.append(
                {
                    "proposed_slot": j,
                    "saved_slot": saved_idx,
                    "saved_owner": s_param["name"],
                    "proposed_owner": p_param["name"],
                    "saved_shape": s_param["shape"],
                    "proposed_shape": p_param["shape"],
                }
            )
        raw_saved = saved_params[j]
        if raw_saved["shape"] != p_param["shape"]:
            position_shape_mismatches.append(
                {
                    "slot": j,
                    "saved_owner": raw_saved["name"],
                    "proposed_owner": p_param["name"],
                    "saved_shape": raw_saved["shape"],
                    "proposed_shape": p_param["shape"],
                }
            )
        if saved_idx != j:
            keys = state_keys_for(saved, j)
            if not keys:
                keys = state_keys_for(saved, saved_idx)
            misassigned.append(
                {
                    "slot": j,
                    "group": proposed_params[j].get("group"),
                    "saved_owner": raw_saved["name"],
                    "proposed_owner": p_param["name"],
                    "true_saved_slot": saved_idx,
                    "true_saved_owner": s_param["name"],
                    "shape_saved": raw_saved["shape"],
                    "shape_proposed": p_param["shape"],
                    "shape_identical": raw_saved["shape"] == p_param["shape"],
                    "affected_state_keys": keys,
                }
            )

    blockers: list[str] = []
    if misassigned:
        blockers.append(f"misassigned_slots={len(misassigned)}")
    if position_shape_mismatches:
        blockers.append(
            f"position_shape_mismatches={len(position_shape_mismatches)}"
        )
    if not groups_compatible:
        blockers.append(
            "group_structure_incompatible: "
            f"saved={saved_group_sizes} proposed={proposed_group_sizes}"
        )
    if matched_shape_mismatches:
        blockers.append(f"matched_shape_mismatches={len(matched_shape_mismatches)}")

    repairable = not matched_shape_mismatches
    unsafe = bool(blockers)
    warnings: list[str] = []
    if groups_compatible:
        for gi, (sg, pg) in enumerate(zip(saved["groups"], proposed["groups"], strict=True)):
            sh = sg.get("hyperparameters") or {}
            ph = pg.get("hyperparameters") or {}
            if sh and ph and sh != ph:
                warnings.append(f"group_hyperparameters_differ: group {gi}")

    if unsafe:
        verdict = VERDICT_UNSAFE
        status = "repair" if repairable else "abstained"
    else:
        verdict = VERDICT_SAFE
        status = "no_action"

    base.update(
        {
            "verdict": verdict,
            "misassigned_slots": misassigned,
            "position_shape_mismatches": position_shape_mismatches,
            "matched_shape_mismatches": matched_shape_mismatches,
            "load_blockers": blockers,
            "warnings": warnings,
            "requires_repair": unsafe,
            "repairable": bool(unsafe and repairable),
            "permutation_available": bool(unsafe and repairable),
            "repair_status": status,
            "summary": {
                "misassigned_slot_count": len(misassigned),
                "position_shape_mismatch_count": len(position_shape_mismatches),
                "matched_shape_mismatch_count": len(matched_shape_mismatches),
                "group_structure_compatible": groups_compatible,
                "state_slots_checked": n,
                "saved_state_slot_count": len(saved_slots) if saved_slots is not None else n,
            },
        }
    )
    return base


def format_diagnostic(report: dict[str, Any], max_slots: int = 20) -> str:
    """Render a human-readable diagnostic for a compare report."""

    verdict = report.get("verdict")
    if verdict == VERDICT_SAFE:
        lines = ["SAFE RESUME", "No optimizer state slot would be reassigned."]
        for warning in report.get("warnings") or []:
            lines.append(f"Note: {warning}")
        return "\n".join(lines)

    if verdict == VERDICT_AMBIGUOUS:
        lines = [
            "AMBIGUOUS RESUME — abstaining",
            "Parameter identity is not uniquely resolved; no repair was generated.",
        ]
        for reason in report.get("ambiguous_reasons") or []:
            lines.append(f"  - {reason}")
        return "\n".join(lines)

    lines = ["UNSAFE RESUME"]
    optimizer = report.get("optimizer", "unknown")
    slots = report.get("misassigned_slots") or []
    for item in slots[:max_slots]:
        lines.append(f"{optimizer} group {item.get('group')}, slot {item.get('slot')}")
        lines.append("")
        lines.append(f"Saved owner     {item.get('saved_owner')}")
        lines.append(f"Proposed owner  {item.get('proposed_owner')}")
        shape_text = "identical" if item.get("shape_identical") else "different"
        lines.append(f"Shape           {shape_text}")
        keys = ", ".join(item.get("affected_state_keys") or [])
        lines.append(f"Affected state  {keys}")
        lines.append("")
    if len(slots) > max_slots:
        lines.append(f"... and {len(slots) - max_slots} more misassigned slots")
        lines.append("")
    if not slots:
        lines.append("No positional parameter reorder; other resume blockers were found.")
        lines.append("")
    for blocker in report.get("load_blockers") or []:
        if blocker.startswith("group_structure") or blocker.startswith("matched_shape"):
            lines.append(f"Blocker: {blocker}")
    for mismatch in report.get("matched_shape_mismatches") or []:
        lines.append(
            f"Shape mismatch: saved {mismatch['saved_owner']} {mismatch['saved_shape']} "
            f"vs proposed {mismatch['proposed_owner']} {mismatch['proposed_shape']}"
        )
    if report.get("permutation_available"):
        lines.append("Verified permutation available.")
    else:
        lines.append("No automatic repair is available for this layout.")
    return "\n".join(lines)
