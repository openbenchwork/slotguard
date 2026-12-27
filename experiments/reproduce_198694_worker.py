#!/usr/bin/env python3
"""Reproduce the #198694 mechanism in one PyTorch environment.

Saved optimizer state belongs to same-shaped parameters in one order.  The
model's parameter order is then reversed by a refactor and a fresh optimizer
loads the checkpoint with native ``load_state_dict``.  The load succeeds, but
raw slot ownership is wrong: state tensors saved for one layer are attached to
the other same-shaped layer.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


class TwoBlockModel(torch.nn.Module):
    def __init__(self, order: tuple[str, str] = ("block_a", "block_b")) -> None:
        super().__init__()
        self.block_a = torch.nn.Linear(3, 3)
        self.block_b = torch.nn.Linear(3, 3)
        self._order = order

    def parameters(self, recurse: bool = True):  # type: ignore[override]
        for name in self._order:
            yield from getattr(self, name).parameters(recurse=recurse)


def _name_by_param_id(model: torch.nn.Module) -> dict[int, str]:
    return {id(param): name for name, param in model.named_parameters(remove_duplicate=False)}


def _state_owner(
    loaded_state: dict[str, torch.Tensor],
    saved_by_name: dict[str, dict[str, torch.Tensor]],
) -> str | None:
    matches = []
    for name, saved_state in saved_by_name.items():
        if set(saved_state) != set(loaded_state):
            continue
        if all(torch.equal(loaded_state[key], saved_state[key]) for key in saved_state):
            matches.append(name)
    if len(matches) == 1:
        return matches[0]
    return None


def run() -> dict:
    torch.manual_seed(0)
    model = TwoBlockModel(("block_a", "block_b"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    x = torch.tensor([[0.5, -0.25, 0.75], [0.1, 0.2, 0.3]], dtype=torch.float32)
    for _ in range(3):
        optimizer.zero_grad()
        loss = (
            (model.block_a(x) - 1.0).pow(2).mean()
            + 3.0 * (model.block_b(x) + 2.0).pow(2).mean()
        )
        loss.backward()
        optimizer.step()

    names_by_id = _name_by_param_id(model)
    saved_state_by_name = {
        name: {
            str(key): value.detach().clone()
            for key, value in optimizer.state[param].items()
        }
        for name, param in model.named_parameters(remove_duplicate=False)
    }
    saved_optimizer_order = [
        names_by_id[id(param)]
        for group in optimizer.param_groups
        for param in group["params"]
    ]
    state_dict = optimizer.state_dict()
    saved_state_keys = sorted(int(k) for k in state_dict["state"].keys())
    model_state = model.state_dict()

    # Refactor: same modules and shapes, but parameter order reversed.
    refactored = TwoBlockModel(("block_b", "block_a"))
    refactored.load_state_dict(model_state)
    refactored_names = _name_by_param_id(refactored)
    proposed_optimizer_order = [
        refactored_names[id(param)] for param in refactored.parameters()
    ]
    proposal_optimizer = torch.optim.AdamW(refactored.parameters(), lr=1e-2)

    load_succeeded = True
    load_error: str | None = None
    try:
        proposal_optimizer.load_state_dict(state_dict)
    except Exception as exc:  # pragma: no cover - reproduction expects success
        load_succeeded = False
        load_error = f"{type(exc).__name__}: {exc}"

    raw_slots = []
    incorrect_slots = 0
    state_restored_after_load = False
    if load_succeeded:
        for slot, raw_param in enumerate(
            p for group in proposal_optimizer.param_groups for p in group["params"]
        ):
            current_owner = refactored_names[id(raw_param)]
            loaded_state = {
                str(key): value.detach().clone()
                for key, value in proposal_optimizer.state.get(raw_param, {}).items()
            }
            detected_saved_owner = _state_owner(loaded_state, saved_state_by_name)
            saved_owner_at_slot = saved_optimizer_order[slot]
            ownership_correct = detected_saved_owner == current_owner
            if not ownership_correct:
                incorrect_slots += 1
            raw_slots.append(
                {
                    "slot": slot,
                    "saved_owner_at_slot": saved_owner_at_slot,
                    "current_owner_in_proposed_optimizer": current_owner,
                    "loaded_state_belongs_to": detected_saved_owner,
                    "raw_ownership_correct": ownership_correct,
                    "state_keys": sorted(loaded_state.keys()),
                }
            )
        state_restored_after_load = len(proposal_optimizer.state) == len(
            saved_state_by_name
        )

    return {
        "issue": "pytorch/pytorch#198694",
        "mechanism": (
            "native Optimizer.load_state_dict zips saved and current flattened "
            "parameter groups by position; same-shaped parameters reordered by a "
            "model refactor receive another parameter's optimizer state without error"
        ),
        "torch_version": torch.__version__,
        "python_version": sys.version.split()[0],
        "torch_num_threads": torch.get_num_threads(),
        "model_state_load_ok": True,
        "load_succeeded": load_succeeded,
        "load_error": load_error,
        "saved_state_keys": saved_state_keys,
        "saved_optimizer_order": saved_optimizer_order,
        "proposed_optimizer_order": proposed_optimizer_order,
        "raw_slots": raw_slots,
        "incorrect_raw_slot_ownership_slots": incorrect_slots,
        "state_restored_after_load": state_restored_after_load,
        "successful_load_with_incorrect_raw_slot_ownership": bool(
            load_succeeded and incorrect_slots > 0
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = run()
    Path(args.out).write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
