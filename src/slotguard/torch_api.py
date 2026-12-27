"""Optional PyTorch helpers: manifest capture and repaired state loading.

Importing this module requires PyTorch.  The metadata-only CLI paths
(``inspect``, ``compare``, ``plan``) do not import it.
"""

from __future__ import annotations

from typing import Any

from .manifest import SCHEMA_VERSION, STATE_KEYS_BY_OPTIMIZER
from .plan import build_repaired_state_dict


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except Exception:  # pragma: no cover - defensive for exotic scalar types
            pass
    return str(value)


def _expected_state_keys(optimizer: Any) -> list[str]:
    name = type(optimizer).__name__
    if name in ("Adam", "AdamW"):
        return list(STATE_KEYS_BY_OPTIMIZER[name])
    if name == "SGD":
        momentum = 0
        for group in optimizer.param_groups:
            momentum = max(momentum, group.get("momentum", 0) or 0)
        return ["momentum_buffer"] if momentum else []
    observed: set[str] = set()
    for state in optimizer.state.values():
        if isinstance(state, dict):
            observed.update(str(key) for key in state)
    return sorted(observed)


def capture_manifest(
    model: Any,
    optimizer: Any,
    *,
    renames: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Capture a metadata-only manifest from a PyTorch model and optimizer.

    Parameter names come from ``model.named_parameters(remove_duplicate=False)``
    so tied/shared parameters keep their secondary names as aliases.  Optimizer
    ordering comes from ``optimizer.param_groups``, which is the order PyTorch
    uses to pack state-slot IDs in ``state_dict()``.
    """

    names_by_id: dict[int, list[str]] = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        names_by_id.setdefault(id(param), []).append(name)

    expected_keys = _expected_state_keys(optimizer)
    opt_type = type(optimizer).__name__

    parameters: list[dict[str, Any]] = []
    state_slots: list[dict[str, Any]] = []
    groups: list[dict[str, Any]] = []
    index = 0
    for gi, group in enumerate(optimizer.param_groups):
        group_indices: list[int] = []
        hyper = {
            str(key): _jsonable(value)
            for key, value in group.items()
            if key not in {"params", "param_names"}
        }
        for param in group["params"]:
            names = names_by_id.get(id(param))
            if not names:
                raise ValueError(
                    "optimizer parameter is not registered on the provided model; "
                    "cannot determine its metadata name"
                )
            name = names[0]
            aliases = names[1:]
            observed = optimizer.state.get(param, {})
            observed_keys = [str(key) for key in observed.keys()] if observed else []
            if observed_keys:
                slot_keys = observed_keys
            else:
                slot_keys = list(expected_keys)
            parameters.append(
                {
                    "index": index,
                    "name": name,
                    "aliases": aliases,
                    "shape": [int(dim) for dim in param.shape],
                    "dtype": str(param.dtype).replace("torch.", ""),
                    "numel": int(param.numel()),
                    "group": gi,
                    "requires_grad": bool(param.requires_grad),
                    "state_keys": slot_keys,
                }
            )
            state_slots.append(
                {
                    "slot": index,
                    "param_index": index,
                    "param_name": name,
                    "state_keys": slot_keys,
                    "state_initialized": bool(observed),
                }
            )
            group_indices.append(index)
            index += 1
        groups.append(
            {
                "index": gi,
                "hyperparameters": hyper,
                "param_indices": group_indices,
            }
        )

    all_keys: set[str] = set(expected_keys)
    for slot in state_slots:
        all_keys.update(slot["state_keys"])
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "optimizer": {"type": opt_type, "state_keys": sorted(all_keys)},
        "groups": groups,
        "parameters": parameters,
        "state_slots": state_slots,
        "renames": dict(renames or {}),
    }
    return manifest


def apply_plan(optimizer: Any, saved_state_dict: dict[str, Any], plan: dict[str, Any]) -> Any:
    """Apply a repair plan to a proposed optimizer via native load_state_dict."""

    repaired = build_repaired_state_dict(saved_state_dict, plan)
    optimizer.load_state_dict(repaired)
    return optimizer
