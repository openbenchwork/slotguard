#!/usr/bin/env python3
"""Generate the 100,000-parameter manifests used by the benchmark."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = ROOT / ".runtime" / "benchmark"
SAVED_PATH = RUNTIME_DIR / "saved.json"
PROPOSED_PATH = RUNTIME_DIR / "proposed.json"
PARAMETER_RECORDS = 100_000
HALF = PARAMETER_RECORDS // 2


def build_manifests() -> tuple[dict[str, Any], dict[str, Any]]:
    state_keys = ["exp_avg", "exp_avg_sq", "step"]
    base_hyper_0 = {
        "lr": 0.001,
        "betas": [0.9, 0.999],
        "eps": 1e-8,
        "weight_decay": 0.01,
        "amsgrad": False,
    }
    base_hyper_1 = {
        "lr": 0.001,
        "betas": [0.9, 0.999],
        "eps": 1e-8,
        "weight_decay": 0.0,
        "amsgrad": False,
    }

    def make_parameters(order: list[tuple[int, int]]) -> list[dict[str, Any]]:
        params = []
        for new_index, (original_index, group) in enumerate(order):
            if group == 0:
                block = original_index
                name = f"blocks.{block:05d}.proj.weight"
                shape = [8, 8]
                group_index = 0
                numel = 64
            else:
                block = original_index - HALF
                name = f"blocks.{block:05d}.proj.bias"
                shape = [8]
                group_index = 1
                numel = 8
            params.append(
                {
                    "index": new_index,
                    "name": name,
                    "aliases": [],
                    "shape": shape,
                    "dtype": "float32",
                    "numel": numel,
                    "group": group_index,
                    "requires_grad": True,
                    "state_keys": list(state_keys),
                }
            )
        return params

    base_order = [(i, 0) for i in range(HALF)] + [(HALF + i, 1) for i in range(HALF)]
    proposed_order = list(base_order)
    # Swap two same-shaped weights and two same-shaped biases -> 4 misassigned slots.
    proposed_order[0], proposed_order[1] = proposed_order[1], proposed_order[0]
    proposed_order[HALF], proposed_order[HALF + 1] = (
        proposed_order[HALF + 1],
        proposed_order[HALF],
    )

    def make_manifest(order: list[tuple[int, int]], *, saved: bool) -> dict[str, Any]:
        params = make_parameters(order)
        groups = [
            {
                "index": 0,
                "hyperparameters": base_hyper_0,
                "param_indices": list(range(HALF)),
            },
            {
                "index": 1,
                "hyperparameters": base_hyper_1,
                "param_indices": list(range(HALF, PARAMETER_RECORDS)),
            },
        ]
        manifest: dict[str, Any] = {
            "schema_version": 1,
            "optimizer": {"type": "AdamW", "state_keys": list(state_keys)},
            "groups": groups,
            "parameters": params,
            "state_slots": [
                {
                    "slot": i,
                    "param_index": i,
                    "param_name": params[i]["name"],
                    "state_keys": list(state_keys),
                    "state_initialized": saved,
                }
                for i in range(PARAMETER_RECORDS)
            ],
            "renames": {},
        }
        return manifest

    return make_manifest(base_order, saved=True), make_manifest(proposed_order, saved=False)


def main() -> int:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    saved, proposed = build_manifests()
    for path, payload in ((SAVED_PATH, saved), (PROPOSED_PATH, proposed)):
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {SAVED_PATH.relative_to(ROOT)} and {PROPOSED_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
