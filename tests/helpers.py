"""Small manifest builders shared by tests."""

from __future__ import annotations

import math
from typing import Any

STATE_KEYS = {
    "Adam": ["exp_avg", "exp_avg_sq", "step"],
    "AdamW": ["exp_avg", "exp_avg_sq", "step"],
    "SGD": ["momentum_buffer"],
}

HYPERPARAMS = {
    "Adam": {
        "lr": 0.001,
        "betas": [0.9, 0.999],
        "eps": 1e-8,
        "weight_decay": 0.0,
        "amsgrad": False,
    },
    "AdamW": {
        "lr": 0.001,
        "betas": [0.9, 0.999],
        "eps": 1e-8,
        "weight_decay": 0.01,
        "amsgrad": False,
    },
    "SGD": {
        "lr": 0.01,
        "momentum": 0.9,
        "dampening": 0.0,
        "weight_decay": 0.0,
        "nesterov": False,
    },
}


def param(name: str, shape: list[int], aliases: list[str] | None = None) -> dict[str, Any]:
    return {"name": name, "shape": list(shape), "aliases": list(aliases or [])}


def manifest(
    optimizer: str,
    params: list[dict[str, Any]],
    group_sizes: list[int] | None = None,
    *,
    hyperparams: list[dict[str, Any]] | None = None,
    renames: dict[str, str] | None = None,
    include_state_slots: bool = True,
) -> dict[str, Any]:
    if group_sizes is None:
        group_sizes = [len(params)]
    if sum(group_sizes) != len(params):
        raise ValueError("group_sizes must sum to parameter count")
    if hyperparams is None:
        hyperparams = [
            dict(HYPERPARAMS[optimizer]) for _ in range(len(group_sizes))
        ]
    keys = STATE_KEYS[optimizer]
    entries: list[dict[str, Any]] = []
    slots: list[dict[str, Any]] = []
    groups: list[dict[str, Any]] = []
    offset = 0
    for gi, size in enumerate(group_sizes):
        indices = []
        for _ in range(size):
            spec = params[offset]
            entries.append(
                {
                    "index": offset,
                    "name": spec["name"],
                    "aliases": list(spec.get("aliases") or []),
                    "shape": list(spec["shape"]),
                    "dtype": "float32",
                    "numel": math.prod(spec["shape"]) if spec["shape"] else 1,
                    "group": gi,
                    "requires_grad": True,
                    "state_keys": list(keys),
                }
            )
            slots.append(
                {
                    "slot": offset,
                    "param_index": offset,
                    "param_name": spec["name"],
                    "state_keys": list(keys),
                    "state_initialized": True,
                }
            )
            indices.append(offset)
            offset += 1
        groups.append(
            {
                "index": gi,
                "hyperparameters": hyperparams[gi],
                "param_indices": indices,
            }
        )
    doc: dict[str, Any] = {
        "schema_version": 1,
        "optimizer": {"type": optimizer, "state_keys": list(keys)},
        "groups": groups,
        "parameters": entries,
        "renames": dict(renames or {}),
    }
    if include_state_slots:
        doc["state_slots"] = slots
    return doc
