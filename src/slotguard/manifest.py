"""Manifest schema, validation and metadata-only inspection helpers.

A manifest is a JSON document that records the optimizer-visible parameter
layout of a checkpoint or of a proposed training setup.  It contains no model
weights: only parameter names, aliases, shapes, dtypes, optimizer group
membership, optimizer hyperparameters and the optimizer state-slot layout.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

# State keys created by PyTorch optimizers once their state is initialized.
# Step tensors are scalars; other keys follow the parameter shape.
STATE_KEYS_BY_OPTIMIZER: dict[str, list[str]] = {
    "Adam": ["exp_avg", "exp_avg_sq", "step"],
    "AdamW": ["exp_avg", "exp_avg_sq", "step"],
    "SGD": ["momentum_buffer"],
}

SUPPORTED_OPTIMIZERS = tuple(STATE_KEYS_BY_OPTIMIZER)


class ManifestError(ValueError):
    """Raised when a manifest is malformed."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_manifest(
    manifest: Any,
    *,
    require_state_slots: bool = False,
    role: str = "manifest",
) -> dict[str, Any]:
    """Validate a manifest and return it unchanged.

    Raises:
        ManifestError: if the structure is invalid.
    """

    def fail(message: str) -> None:
        raise ManifestError(f"{role}: {message}")

    if not isinstance(manifest, dict):
        fail("top-level value must be an object")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        fail(f"schema_version must be {SCHEMA_VERSION}")

    optimizer = manifest.get("optimizer")
    if not isinstance(optimizer, dict):
        fail("optimizer must be an object")
    opt_type = optimizer.get("type")
    if not isinstance(opt_type, str) or not opt_type:
        fail("optimizer.type must be a non-empty string")
    state_keys = optimizer.get("state_keys")
    if state_keys is not None:
        if not isinstance(state_keys, list) or not all(isinstance(k, str) for k in state_keys):
            fail("optimizer.state_keys must be a list of strings")

    params = manifest.get("parameters")
    if not isinstance(params, list) or not params:
        fail("parameters must be a non-empty list")
    n_params = len(params)

    names_seen: set[str] = set()
    for i, p in enumerate(params):
        if not isinstance(p, dict):
            fail(f"parameters[{i}] must be an object")
        if not _is_int(p.get("index")) or p["index"] != i:
            fail(f"parameters[{i}].index must equal its list position {i}")
        name = p.get("name")
        if not isinstance(name, str) or not name:
            fail(f"parameters[{i}].name must be a non-empty string")
        if name in names_seen:
            fail(f"duplicate parameter name {name!r}")
        names_seen.add(name)
        aliases = p.get("aliases", [])
        if not isinstance(aliases, list) or not all(isinstance(a, str) and a for a in aliases):
            fail(f"parameters[{i}].aliases must be a list of non-empty strings")
        shape = p.get("shape")
        if not isinstance(shape, list) or not all(_is_int(d) and d >= 0 for d in shape):
            fail(f"parameters[{i}].shape must be a list of non-negative integers")
        if "dtype" in p and not isinstance(p["dtype"], str):
            fail(f"parameters[{i}].dtype must be a string")
        if "numel" in p and not _is_int(p["numel"]):
            fail(f"parameters[{i}].numel must be an integer")
        if "group" in p and not _is_int(p["group"]):
            fail(f"parameters[{i}].group must be an integer")

    groups = manifest.get("groups")
    if not isinstance(groups, list) or not groups:
        fail("groups must be a non-empty list")
    flattened: list[int] = []
    for gi, group in enumerate(groups):
        if not isinstance(group, dict):
            fail(f"groups[{gi}] must be an object")
        if not _is_int(group.get("index")) or group["index"] != gi:
            fail(f"groups[{gi}].index must equal its list position {gi}")
        indices = group.get("param_indices")
        if not isinstance(indices, list) or not all(_is_int(x) for x in indices):
            fail(f"groups[{gi}].param_indices must be a list of integers")
        hyper = group.get("hyperparameters", {})
        if not isinstance(hyper, dict):
            fail(f"groups[{gi}].hyperparameters must be an object")
        for idx in indices:
            if idx < 0 or idx >= n_params:
                fail(f"groups[{gi}] references out-of-range parameter index {idx}")
            if "group" in params[idx] and params[idx]["group"] != gi:
                fail(
                    f"parameters[{idx}].group={params[idx]['group']} does not match "
                    f"groups[{gi}] membership"
                )
        flattened.extend(indices)
    if flattened != list(range(n_params)):
        fail("group membership must partition parameters 0..N-1 in optimizer order")

    renames = manifest.get("renames", {})
    if not isinstance(renames, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in renames.items()
    ):
        fail("renames must be an object mapping strings to strings")

    slots = manifest.get("state_slots")
    if slots is not None:
        if not isinstance(slots, list):
            fail("state_slots must be a list")
        if len(slots) != n_params:
            fail("state_slots must have one entry per parameter")
        for si, slot in enumerate(slots):
            if not isinstance(slot, dict):
                fail(f"state_slots[{si}] must be an object")
            if slot.get("slot") != si or not _is_int(slot.get("slot")):
                fail(f"state_slots[{si}].slot must equal {si}")
            if slot.get("param_index") != si or not _is_int(slot.get("param_index")):
                fail(f"state_slots[{si}].param_index must equal {si}")
            keys = slot.get("state_keys", [])
            if not isinstance(keys, list) or not all(isinstance(k, str) for k in keys):
                fail(f"state_slots[{si}].state_keys must be a list of strings")
    elif require_state_slots:
        fail("state_slots is required")

    return manifest


def load_manifest(path: str | Path, *, role: str | None = None) -> dict[str, Any]:
    """Read and validate a manifest JSON file."""

    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ManifestError(f"cannot read manifest {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ManifestError(f"invalid JSON in manifest {path}: {exc}") from exc
    return validate_manifest(data, role=role or str(path))


def state_keys_for(manifest: dict[str, Any], param_index: int) -> list[str]:
    """Return the optimizer state keys associated with a parameter slot."""

    slots = manifest.get("state_slots")
    if slots is not None:
        keys = slots[param_index].get("state_keys")
        if keys:
            return list(keys)
    optimizer = manifest.get("optimizer", {})
    keys = optimizer.get("state_keys")
    if keys:
        return list(keys)
    return list(STATE_KEYS_BY_OPTIMIZER.get(optimizer.get("type", ""), []))


def summarize_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """Build a compact, JSON-serializable summary of a manifest."""

    validate_manifest(manifest)
    params = manifest["parameters"]
    groups = manifest["groups"]
    optimizer = manifest["optimizer"]
    slots = manifest.get("state_slots")
    shape_counts: dict[str, int] = {}
    dtype_counts: dict[str, int] = {}
    for p in params:
        shape_key = "x".join(str(d) for d in p["shape"]) or "scalar"
        shape_counts[shape_key] = shape_counts.get(shape_key, 0) + 1
        dtype = p.get("dtype", "unknown")
        dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1

    renames = manifest.get("renames", {})
    alias_count = sum(len(p.get("aliases", [])) for p in params)
    state_initialized = None
    if slots is not None:
        state_initialized = any(slot.get("state_keys") for slot in slots)

    return {
        "schema_version": SCHEMA_VERSION,
        "optimizer": {
            "type": optimizer.get("type"),
            "state_keys": list(optimizer.get("state_keys") or []),
        },
        "parameter_count": len(params),
        "parameter_records": len(params),
        "group_count": len(groups),
        "group_sizes": [len(g["param_indices"]) for g in groups],
        "state_slot_count": len(slots) if slots is not None else len(params),
        "total_numel": sum(int(p.get("numel", 0)) for p in params),
        "shape_histogram": dict(sorted(shape_counts.items())),
        "dtype_histogram": dict(sorted(dtype_counts.items())),
        "declared_alias_count": alias_count,
        "declared_rename_count": len(renames),
        "any_state_initialized": state_initialized,
    }
