"""Deterministic generator for the 360 pre-registered SlotGuard layouts.

The generator assigns labels by construction, independently of the detector:
unsafe layouts contain positionally misassigned or structurally incompatible
state slots with resolvable parameter identity; safe layouts preserve identity
and slot ownership; ambiguous layouts lack a unique parameter identity mapping.
"""

from __future__ import annotations

import copy
import math
import random
from typing import Any

OPTIMIZERS = ("Adam", "AdamW", "SGD")
SEED = 20261227

STATE_KEYS = {
    "Adam": ["exp_avg", "exp_avg_sq", "step"],
    "AdamW": ["exp_avg", "exp_avg_sq", "step"],
    "SGD": ["momentum_buffer"],
}


def default_hyperparameters(optimizer: str) -> dict[str, Any]:
    if optimizer == "Adam":
        return {
            "lr": 0.001,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "weight_decay": 0.0,
            "amsgrad": False,
        }
    if optimizer == "AdamW":
        return {
            "lr": 0.001,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "weight_decay": 0.01,
            "amsgrad": False,
        }
    if optimizer == "SGD":
        return {
            "lr": 0.01,
            "momentum": 0.9,
            "dampening": 0.0,
            "weight_decay": 0.0,
            "nesterov": False,
        }
    raise ValueError(f"unsupported optimizer {optimizer!r}")


def _group_hyperparams(optimizer: str, group_count: int) -> list[dict[str, Any]]:
    base = default_hyperparameters(optimizer)
    result = []
    for gi in range(group_count):
        hyper = copy.deepcopy(base)
        if optimizer in ("Adam", "AdamW") and gi > 0:
            hyper["lr"] = base["lr"] * 0.5
        result.append(hyper)
    return result


def _param_spec(name: str, shape: list[int], aliases: list[str] | None = None) -> dict[str, Any]:
    return {
        "name": name,
        "shape": list(shape),
        "aliases": list(aliases or []),
        "dtype": "float32",
        "_origin": name,
    }


def _truth_map(specs: list[dict[str, Any]], saved: dict[str, Any]) -> list[int] | None:
    """Map proposed slot -> saved slot using generator-side origin tags."""

    name_to_saved = {p["name"]: i for i, p in enumerate(saved["parameters"])}
    truth: list[int] = []
    for spec in specs:
        origin = spec.get("_origin", spec["name"])
        if origin not in name_to_saved:
            return None
        truth.append(name_to_saved[origin])
    if sorted(truth) != list(range(len(saved["parameters"]))):
        return None
    return truth


def _materialize_manifest(
    optimizer: str,
    specs: list[dict[str, Any]],
    group_sizes: list[int],
    group_hyperparams: list[dict[str, Any]],
    *,
    renames: dict[str, str] | None = None,
    state_initialized: bool,
) -> dict[str, Any]:
    if sum(group_sizes) != len(specs):
        raise ValueError("group_sizes must sum to parameter count")
    if len(group_hyperparams) != len(group_sizes):
        raise ValueError("group_hyperparams length must match group_sizes")
    keys = STATE_KEYS[optimizer]

    parameters: list[dict[str, Any]] = []
    state_slots: list[dict[str, Any]] = []
    groups: list[dict[str, Any]] = []
    offset = 0
    for gi, size in enumerate(group_sizes):
        group_indices: list[int] = []
        for _ in range(size):
            spec = specs[offset]
            numel = math.prod(spec["shape"]) if spec["shape"] else 1
            entry = {
                "index": offset,
                "name": spec["name"],
                "aliases": list(spec.get("aliases", [])),
                "shape": list(spec["shape"]),
                "dtype": spec.get("dtype", "float32"),
                "numel": int(numel),
                "group": gi,
                "requires_grad": True,
                "state_keys": list(keys),
            }
            parameters.append(entry)
            state_slots.append(
                {
                    "slot": offset,
                    "param_index": offset,
                    "param_name": spec["name"],
                    "state_keys": list(keys),
                    "state_initialized": state_initialized,
                }
            )
            group_indices.append(offset)
            offset += 1
        groups.append(
            {
                "index": gi,
                "hyperparameters": copy.deepcopy(group_hyperparams[gi]),
                "param_indices": group_indices,
            }
        )
    return {
        "schema_version": 1,
        "optimizer": {"type": optimizer, "state_keys": list(keys)},
        "groups": groups,
        "parameters": parameters,
        "state_slots": state_slots,
        "renames": dict(renames or {}),
    }


def _base_layout(rng: random.Random, prefix: str) -> dict[str, Any]:
    n_blocks = rng.choice([3, 4, 5])
    width = rng.choice([4, 6])
    specs: dict[str, dict[str, Any]] = {}
    group0: list[str] = []
    group1: list[str] = []
    for b in range(n_blocks):
        weight = f"{prefix}enc.block{b}.proj.weight"
        bias = f"{prefix}enc.block{b}.proj.bias"
        specs[weight] = _param_spec(weight, [width, width])
        specs[bias] = _param_spec(bias, [width])
        group0.append(weight)
        group1.append(bias)
    head_w = f"{prefix}decoder.head.weight"
    head_b = f"{prefix}decoder.head.bias"
    norm_w = f"{prefix}decoder.norm.weight"
    specs[head_w] = _param_spec(head_w, [2, width])
    specs[head_b] = _param_spec(head_b, [2])
    specs[norm_w] = _param_spec(norm_w, [width])
    group0.append(head_w)
    group1.extend([head_b, norm_w])
    return {
        "n_blocks": n_blocks,
        "width": width,
        "specs": specs,
        "group0": group0,
        "group1": group1,
        "group_sizes": [len(group0), len(group1)],
        "ordered_names": group0 + group1,
    }


def _specs_in_order(layout: dict[str, Any], names: list[str]) -> list[dict[str, Any]]:
    return [copy.deepcopy(layout["specs"][name]) for name in names]


def _nonidentity_perm(rng: random.Random, n: int) -> list[int]:
    values = list(range(n))
    if n < 2:
        raise ValueError("need at least two items to permute")
    while True:
        perm = values[:]
        rng.shuffle(perm)
        if perm != values:
            return perm


def _block_permuted_names(
    layout: dict[str, Any], rng: random.Random, *, weight_perm: list[int] | None = None,
    bias_perm: list[int] | None = None,
) -> list[str]:
    n_blocks = layout["n_blocks"]
    w_perm = weight_perm or _nonidentity_perm(rng, n_blocks)
    b_perm = bias_perm or _nonidentity_perm(rng, n_blocks)
    prefix_names = layout["group0"]
    group0_orig = prefix_names[:-1]  # block weights, head.weight last
    group1_orig = layout["group1"][:-2]  # block biases, then head.bias, norm
    group0 = [group0_orig[i] for i in w_perm] + [prefix_names[-1]]
    group1 = [group1_orig[i] for i in b_perm] + layout["group1"][-2:]
    return group0 + group1


def _different_group_sizes(rng: random.Random, n: int, saved_sizes: list[int]) -> list[int]:
    candidates: list[list[int]] = [[n], [n - 1, 1], [1, n - 1]]
    for split in range(1, n):
        candidate = [split, n - split]
        if candidate not in candidates:
            candidates.append(candidate)
    if n >= 3:
        candidates.append([1, 1, n - 2])
        third = n // 3
        if third >= 1 and n - 2 * third >= 1:
            candidates.append([third, third, n - 2 * third])
    candidates = [c for c in candidates if all(x > 0 for x in c) and c != saved_sizes]
    return rng.choice(candidates)


def _rename_everything(
    specs: list[dict[str, Any]], names: list[str], *, mode: str
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Return renamed specs and an old->new rename map.

    mode:
      - "declared": new primary names, renames map declared separately
      - "alias": new primary names, old names kept as aliases
      - "undeclared": new primary names, no aliases and no renames map
    """

    out: list[dict[str, Any]] = []
    renames: dict[str, str] = {}
    for spec in specs:
        old = spec["name"]
        new = f"refactored.{old}"
        new_spec = copy.deepcopy(spec)
        new_spec["name"] = new
        if mode == "alias":
            new_spec["aliases"] = [old]
        else:
            new_spec["aliases"] = []
        if mode == "declared":
            renames[old] = new
        out.append(new_spec)
    return out, renames


def generate_cases() -> dict[str, Any]:
    """Generate all 360 layouts deterministically."""

    rng = random.Random(SEED)
    cases: list[dict[str, Any]] = []
    global_index = 0

    for optimizer in OPTIMIZERS:
        per_opt_counter = {"unsafe": 0, "safe": 0, "ambiguous": 0}

        def add_case(
            label: str,
            category: str,
            note: str,
            saved: dict[str, Any],
            proposed: dict[str, Any],
            truth_specs: list[dict[str, Any]] | None = None,
            _counter: dict[str, int] = per_opt_counter,
            _optimizer: str = optimizer,
        ) -> None:
            nonlocal global_index
            _counter[label] += 1
            within = _counter[label]
            case_id = f"{_optimizer.lower()}_{label}_{within:03d}"
            truth = _truth_map(truth_specs, saved) if truth_specs is not None else None
            if label in ("unsafe", "safe") and truth is None:
                raise AssertionError(f"missing ground-truth slot map for {case_id}")
            cases.append(
                {
                    "case_id": case_id,
                    "order": global_index,
                    "optimizer": _optimizer,
                    "label": label,
                    "category": category,
                    "note": note,
                    "truth_slot_map": truth,
                    "saved": saved,
                    "proposed": proposed,
                }
            )
            global_index += 1

        def new_base(
            _optimizer: str = optimizer,
        ) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
            nonlocal rng
            prefix = f"m{global_index:03d}."
            layout = _base_layout(rng, prefix)
            hyper = _group_hyperparams(_optimizer, len(layout["group_sizes"]))
            saved = _materialize_manifest(
                _optimizer,
                _specs_in_order(layout, layout["ordered_names"]),
                layout["group_sizes"],
                hyper,
                state_initialized=True,
            )
            return layout, [saved], [hyper]

        # ---------------- UNSAFE (60 per optimizer) ----------------
        # 1. Same-shape reorder (24): block weights/biases permuted; shapes at
        # every position are unchanged, so native load succeeds with wrong owners.
        for i in range(24):
            layout, [saved], [hyper] = new_base()
            w_perm = _nonidentity_perm(rng, layout["n_blocks"])
            b_perm = _nonidentity_perm(rng, layout["n_blocks"])
            if i % 3 == 0:
                b_perm = w_perm[:]
            names = _block_permuted_names(layout, rng, weight_perm=w_perm, bias_perm=b_perm)
            proposed_specs = _specs_in_order(layout, names)
            proposed = _materialize_manifest(
                optimizer,
                proposed_specs,
                layout["group_sizes"],
                hyper,
                state_initialized=False,
            )
            add_case(
                "unsafe",
                "same_shape_reorder",
                "same-shaped encoder blocks reordered within optimizer groups",
                saved,
                proposed,
                truth_specs=proposed_specs,
            )

        # 2. Mixed-shape reorder (12): arbitrary within-group permutations,
        # including shape-changing positions (native load fails or misassigns).
        for _ in range(12):
            layout, [saved], [hyper] = new_base()
            g0 = layout["group0"]
            g1 = layout["group1"]
            perm0 = _nonidentity_perm(rng, len(g0))
            # Force head.weight to move off the final group-0 position.
            if perm0[-1] == len(g0) - 1:
                perm0 = perm0[1:] + perm0[:1]
            perm1 = _nonidentity_perm(rng, len(g1))
            names = [g0[p] for p in perm0] + [g1[p] for p in perm1]
            proposed_specs = _specs_in_order(layout, names)
            proposed = _materialize_manifest(
                optimizer,
                proposed_specs,
                layout["group_sizes"],
                hyper,
                state_initialized=False,
            )
            add_case(
                "unsafe",
                "mixed_shape_reorder",
                "mixed-shape permutation across slots within groups",
                saved,
                proposed,
                truth_specs=proposed_specs,
            )

        # 3. Declared rename + reorder (12): identity resolved by explicit renames.
        for _ in range(12):
            layout, [saved], [hyper] = new_base()
            names = _block_permuted_names(
                layout,
                rng,
                weight_perm=_nonidentity_perm(rng, layout["n_blocks"]),
                bias_perm=_nonidentity_perm(rng, layout["n_blocks"]),
            )
            specs = _specs_in_order(layout, names)
            renamed_specs, renames = _rename_everything(specs, names, mode="declared")
            proposed = _materialize_manifest(
                optimizer,
                renamed_specs,
                layout["group_sizes"],
                hyper,
                renames=renames,
                state_initialized=False,
            )
            add_case(
                "unsafe",
                "declared_rename_reorder",
                "reordered blocks with explicitly declared saved->proposed renames",
                saved,
                proposed,
                truth_specs=renamed_specs,
            )

        # 4. Group reconstruction (12): 6 group-only and 6 with reorder.
        for i in range(12):
            layout, [saved], [hyper] = new_base()
            new_sizes = _different_group_sizes(
                rng, len(layout["ordered_names"]), layout["group_sizes"]
            )
            new_hyper = _group_hyperparams(optimizer, len(new_sizes))
            if i < 6:
                names = list(layout["ordered_names"])
                note = "optimizer group construction changed without reordering parameters"
                category = "group_reconstruction"
            else:
                names = _block_permuted_names(
                    layout,
                    rng,
                    weight_perm=_nonidentity_perm(rng, layout["n_blocks"]),
                    bias_perm=_nonidentity_perm(rng, layout["n_blocks"]),
                )
                note = "optimizer group reconstruction combined with block reorder"
                category = "group_reconstruction_reorder"
            proposed_specs = _specs_in_order(layout, names)
            proposed = _materialize_manifest(
                optimizer,
                proposed_specs,
                new_sizes,
                new_hyper,
                state_initialized=False,
            )
            add_case("unsafe", category, note, saved, proposed, truth_specs=proposed_specs)

        # ---------------- SAFE (40 per optimizer) ----------------
        # 1. Unchanged layout (15)
        for _ in range(15):
            layout, [saved], [hyper] = new_base()
            proposed_specs = _specs_in_order(layout, layout["ordered_names"])
            proposed = _materialize_manifest(
                optimizer,
                proposed_specs,
                layout["group_sizes"],
                hyper,
                state_initialized=False,
            )
            add_case(
                "safe",
                "unchanged",
                "identical optimizer layout",
                saved,
                proposed,
                truth_specs=proposed_specs,
            )

        # 2. Declared renames preserving order (10)
        for i in range(10):
            layout, [saved], [hyper] = new_base()
            specs = _specs_in_order(layout, layout["ordered_names"])
            if i < 5:
                chosen = specs
            else:
                chosen = [specs[0], specs[len(specs) // 2], specs[-1]]
            renamed_specs = copy.deepcopy(specs)
            renames: dict[str, str] = {}
            for spec in chosen:
                old = spec["name"]
                new = f"refactored.{old}"
                renames[old] = new
            for spec in renamed_specs:
                if spec["name"] in renames:
                    spec["name"] = renames[spec["name"]]
            proposed = _materialize_manifest(
                optimizer,
                renamed_specs,
                layout["group_sizes"],
                hyper,
                renames=renames,
                state_initialized=False,
            )
            add_case(
                "safe",
                "declared_rename",
                "declared rename preserving parameter order and groups",
                saved,
                proposed,
                truth_specs=renamed_specs,
            )

        # 3. Aliases preserving identity (10)
        for _ in range(10):
            layout, [saved], [hyper] = new_base()
            specs = _specs_in_order(layout, layout["ordered_names"])
            aliased, _ = _rename_everything(specs, layout["ordered_names"], mode="alias")
            proposed = _materialize_manifest(
                optimizer,
                aliased,
                layout["group_sizes"],
                hyper,
                state_initialized=False,
            )
            add_case(
                "safe",
                "alias_preserved",
                "new primary names with old names retained as aliases",
                saved,
                proposed,
                truth_specs=aliased,
            )

        # 4. Hyperparameters only (5)
        for i in range(5):
            layout, [saved], [hyper] = new_base()
            changed = copy.deepcopy(hyper)
            changed[0]["lr"] = round(changed[0]["lr"] * (2.0 + i), 8)
            if optimizer == "AdamW":
                changed[0]["weight_decay"] = 0.02 + 0.01 * i
            proposed_specs = _specs_in_order(layout, layout["ordered_names"])
            proposed = _materialize_manifest(
                optimizer,
                proposed_specs,
                layout["group_sizes"],
                changed,
                state_initialized=False,
            )
            add_case(
                "safe",
                "hyperparams_only",
                "layout unchanged; optimizer hyperparameters changed",
                saved,
                proposed,
                truth_specs=proposed_specs,
            )

        # ---------------- AMBIGUOUS (20 per optimizer) ----------------
        # 1. Undeclared renames (9): 5 order-preserving, 4 reordered.
        for i in range(9):
            layout, [saved], [hyper] = new_base()
            if i < 5:
                names = list(layout["ordered_names"])
                note = "all names changed with no renames or aliases"
            else:
                names = _block_permuted_names(
                    layout,
                    rng,
                    weight_perm=_nonidentity_perm(rng, layout["n_blocks"]),
                    bias_perm=_nonidentity_perm(rng, layout["n_blocks"]),
                )
                note = "all names changed and blocks reordered with no identity declarations"
            specs = _specs_in_order(layout, names)
            renamed, _ = _rename_everything(specs, names, mode="undeclared")
            proposed = _materialize_manifest(
                optimizer,
                renamed,
                layout["group_sizes"],
                hyper,
                state_initialized=False,
            )
            add_case("ambiguous", "undeclared_rename", note, saved, proposed)

        # 2. Alias/rename conflicts (5)
        for variant in range(5):
            layout, [saved], [hyper] = new_base()
            specs = _specs_in_order(layout, layout["ordered_names"])
            saved_copy = copy.deepcopy(saved)
            proposed_specs = copy.deepcopy(specs)
            proposed_renames: dict[str, str] = {}
            saved_renames: dict[str, str] | None = None

            if variant == 0:
                proposed_specs[1]["aliases"] = [saved["parameters"][0]["name"]]
                note = "proposed parameter carries an alias belonging to another saved parameter"
            elif variant == 1:
                saved_copy["parameters"][1]["aliases"] = [saved["parameters"][0]["name"]]
                note = "two saved parameters share an alias identity token"
            elif variant == 2:
                proposed_renames = {
                    saved["parameters"][0]["name"]: "collision.shared.name",
                    saved["parameters"][1]["name"]: "collision.shared.name",
                }
                note = "two saved names are declared renamed to the same new name"
            elif variant == 3:
                proposed_renames = {"missing.saved.param": saved["parameters"][0]["name"]}
                note = "declared rename references an unknown saved parameter"
            else:
                old = saved["parameters"][0]["name"]
                saved_renames = {old: "conflict.rename.a"}
                proposed_renames = {old: "conflict.rename.b"}
                proposed_specs[0]["name"] = "conflict.rename.a"
                note = "saved and proposed manifests declare conflicting renames"

            if saved_renames is not None:
                saved_copy["renames"] = saved_renames
            proposed = _materialize_manifest(
                optimizer,
                proposed_specs,
                layout["group_sizes"],
                hyper,
                renames=proposed_renames,
                state_initialized=False,
            )
            add_case("ambiguous", "alias_conflict", note, saved_copy, proposed)

        # 3. Unmatched members (6)
        for variant in range(6):
            layout, [saved], [hyper] = new_base()
            specs = _specs_in_order(layout, layout["ordered_names"])
            if variant == 0:
                # Drop the final parameter (count N-1).
                new_specs = specs[:-1]
                new_sizes = [layout["group_sizes"][0], layout["group_sizes"][1] - 1]
                new_hyper = _group_hyperparams(optimizer, 2)
                note = "proposed layout has one fewer parameter than saved checkpoint"
            elif variant == 1:
                # Add one extra parameter (count N+1).
                width = layout["width"]
                extra = _param_spec(f"m{global_index:03d}.decoder.extra.weight", [width])
                new_specs = specs + [extra]
                new_sizes = [layout["group_sizes"][0], layout["group_sizes"][1] + 1]
                new_hyper = _group_hyperparams(optimizer, 2)
                note = "proposed layout has one extra parameter"
            elif variant == 2:
                # Replace the final parameter with a new name, same count.
                new_specs = copy.deepcopy(specs)
                new_specs[-1]["name"] = f"m{global_index:03d}.decoder.replacement.weight"
                new_sizes = list(layout["group_sizes"])
                new_hyper = hyper
                note = "last parameter replaced by an undeclared new parameter"
            elif variant == 3:
                # Rename one early parameter with no declaration.
                new_specs = copy.deepcopy(specs)
                new_specs[0]["name"] = f"m{global_index:03d}.enc.renamed.weight"
                new_sizes = list(layout["group_sizes"])
                new_hyper = hyper
                note = "one parameter renamed without alias or rename declaration"
            elif variant == 4:
                # Drop one group-0 parameter and append a new group-0 parameter.
                new_specs = [copy.deepcopy(s) for s in specs]
                dropped = new_specs.pop(0)
                new_specs.insert(
                    layout["group_sizes"][0] - 1,
                    _param_spec(
                        f"m{global_index:03d}.encoder.extra.weight", list(dropped["shape"])
                    ),
                )
                new_sizes = list(layout["group_sizes"])
                new_hyper = hyper
                note = "one group-0 parameter removed and an unknown parameter added"
            else:
                # Two parameters renamed to new names, rest unchanged.
                new_specs = copy.deepcopy(specs)
                new_specs[0]["name"] = f"m{global_index:03d}.enc.first.new"
                new_specs[len(new_specs) // 2]["name"] = f"m{global_index:03d}.mid.new"
                new_sizes = list(layout["group_sizes"])
                new_hyper = hyper
                note = "two parameters given undeclared new names"

            proposed = _materialize_manifest(
                optimizer,
                new_specs,
                new_sizes,
                new_hyper,
                state_initialized=False,
            )
            add_case("ambiguous", "unmatched_member", note, saved, proposed)

    labels = {"unsafe": 0, "safe": 0, "ambiguous": 0}
    by_optimizer: dict[str, dict[str, int]] = {}
    for case in cases:
        labels[case["label"]] += 1
        by_optimizer.setdefault(case["optimizer"], {"unsafe": 0, "safe": 0, "ambiguous": 0})
        by_optimizer[case["optimizer"]][case["label"]] += 1

    return {
        "schema_version": 1,
        "generator": "slotguard experiments/casegen.py",
        "seed": SEED,
        "optimizers": list(OPTIMIZERS),
        "total_cases": len(cases),
        "counts": labels,
        "counts_by_optimizer": by_optimizer,
        "cases": cases,
    }
