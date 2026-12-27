from __future__ import annotations

import copy

import pytest
import torch

from slotguard import build_repaired_state_dict, compare_manifests, plan_repair
from slotguard.torch_api import apply_plan, capture_manifest

pytestmark = pytest.mark.live

STATE_KEYS = {
    "Adam": ["exp_avg", "exp_avg_sq", "step"],
    "AdamW": ["exp_avg", "exp_avg_sq", "step"],
    "SGD": ["momentum_buffer"],
}


class OrderedModel(torch.nn.Module):
    """Two same-shaped layers whose parameter() order can be reversed."""

    def __init__(self, order=("a", "b")) -> None:
        super().__init__()
        self.a = torch.nn.Linear(3, 3)
        self.b = torch.nn.Linear(3, 3)
        self._order = order

    def parameters(self, recurse: bool = True):  # type: ignore[override]
        for name in self._order:
            yield from getattr(self, name).parameters(recurse=recurse)


class RenamedModel(torch.nn.Module):
    def __init__(self, order=("new_a", "new_b")) -> None:
        super().__init__()
        self.new_a = torch.nn.Linear(3, 3)
        self.new_b = torch.nn.Linear(3, 3)
        self._order = order

    def parameters(self, recurse: bool = True):  # type: ignore[override]
        for name in self._order:
            yield from getattr(self, name).parameters(recurse=recurse)


def make_optimizer(kind: str, params, lr: float = 0.01):
    if kind == "Adam":
        return torch.optim.Adam(params, lr=lr)
    if kind == "AdamW":
        return torch.optim.AdamW(params, lr=lr)
    if kind == "SGD":
        return torch.optim.SGD(params, lr=lr, momentum=0.9)
    raise ValueError(kind)


def _name_by_id(model: torch.nn.Module) -> dict[int, str]:
    return {id(p): name for name, p in model.named_parameters(remove_duplicate=False)}


def _fill_markers(
    optimizer, model: torch.nn.Module, kind: str
) -> dict[tuple[str, str], torch.Tensor]:
    name_by_id = _name_by_id(model)
    markers: dict[tuple[str, str], torch.Tensor] = {}
    for group in optimizer.param_groups:
        for param in group["params"]:
            name = name_by_id[id(param)]
            owner_index = sorted(name_by_id.values()).index(name)
            state = {}
            for key_index, key in enumerate(STATE_KEYS[kind]):
                value = float(owner_index * 10 + key_index + 1)
                tensor = (
                    torch.tensor(value, dtype=torch.float32)
                    if key == "step"
                    else torch.full(tuple(param.shape), value, dtype=torch.float32)
                )
                state[key] = tensor
                markers[(name, key)] = tensor.clone()
            optimizer.state[param] = state
    return markers


def _verify_ownership(optimizer, model: torch.nn.Module, kind: str, markers) -> None:
    name_by_id = _name_by_id(model)
    seen = 0
    for group in optimizer.param_groups:
        for param in group["params"]:
            name = name_by_id[id(param)]
            state = optimizer.state.get(param, {})
            assert sorted(str(k) for k in state.keys()) == sorted(STATE_KEYS[kind])
            for key in STATE_KEYS[kind]:
                assert torch.equal(state[key], markers[(name, key)]), (name, key)
                seen += 1
    assert seen == len(markers)


def test_live_reproduce_198694_mechanism():
    torch.manual_seed(0)
    saved_model = OrderedModel(("a", "b"))
    saved_opt = torch.optim.AdamW(saved_model.parameters(), lr=0.01)
    x = torch.tensor([[0.2, -0.3, 0.5], [0.1, 0.4, -0.2]])
    for _ in range(2):
        saved_opt.zero_grad()
        loss = (saved_model.a(x) - 1).pow(2).mean() + 3 * (saved_model.b(x) + 2).pow(2).mean()
        loss.backward()
        saved_opt.step()
    saved_state = copy.deepcopy(saved_opt.state_dict())
    saved_by_name = {
        name: {k: v.clone() for k, v in saved_opt.state[p].items()}
        for name, p in saved_model.named_parameters(remove_duplicate=False)
    }

    proposed_model = OrderedModel(("b", "a"))
    proposed_opt = torch.optim.AdamW(proposed_model.parameters(), lr=0.01)
    proposed_opt.load_state_dict(saved_state)  # succeeds silently
    names = _name_by_id(proposed_model)
    for param in proposed_opt.param_groups[0]["params"]:
        name = names[id(param)]
        other = "a" if name.startswith("b.") else "b"
        other_name = f"{other}.{name.split('.', 1)[1]}"
        loaded_exp_avg = proposed_opt.state[param]["exp_avg"]
        assert torch.equal(loaded_exp_avg, saved_by_name[other_name]["exp_avg"])
        assert not torch.equal(loaded_exp_avg, saved_by_name[name]["exp_avg"])


@pytest.mark.parametrize("kind", ["Adam", "AdamW", "SGD"])
def test_live_repair_three_optimizers_exact_owner_equality(kind):
    saved_model = OrderedModel(("a", "b"))
    saved_opt = make_optimizer(kind, saved_model.parameters())
    markers = _fill_markers(saved_opt, saved_model, kind)
    saved_manifest = capture_manifest(saved_model, saved_opt)
    saved_state = saved_opt.state_dict()

    proposed_model = OrderedModel(("b", "a"))
    proposed_opt = make_optimizer(kind, proposed_model.parameters())
    proposed_manifest = capture_manifest(proposed_model, proposed_opt)

    report = compare_manifests(saved_manifest, proposed_manifest)
    assert report["verdict"] == "UNSAFE_RESUME"
    assert len(report["misassigned_slots"]) == 4
    plan = plan_repair(saved_manifest, proposed_manifest)
    assert plan["status"] == "repair"
    assert plan["permutation"] == [2, 3, 0, 1]

    apply_plan(proposed_opt, saved_state, plan)
    _verify_ownership(proposed_opt, proposed_model, kind, markers)


def test_live_repair_with_group_reconstruction():
    torch.manual_seed(1)
    saved_model = OrderedModel(("a", "b"))
    saved_opt = torch.optim.AdamW(saved_model.parameters(), lr=0.01)
    markers = _fill_markers(saved_opt, saved_model, "AdamW")
    saved_manifest = capture_manifest(saved_model, saved_opt)
    saved_state = saved_opt.state_dict()

    proposed_model = OrderedModel(("a", "b"))
    params = list(proposed_model.parameters())
    proposed_opt = torch.optim.AdamW(
        [{"params": params[:1], "lr": 0.02}, {"params": params[1:], "lr": 0.03}]
    )
    proposed_manifest = capture_manifest(proposed_model, proposed_opt)
    report = compare_manifests(saved_manifest, proposed_manifest)
    assert report["verdict"] == "UNSAFE_RESUME"
    assert any("group_structure_incompatible" in b for b in report["load_blockers"])
    plan = plan_repair(saved_manifest, proposed_manifest)
    assert plan["status"] == "repair"
    assert plan["verification"]["groups_rebuilt"] is True

    with pytest.raises(ValueError, match="different number of parameter groups"):
        proposed_opt.load_state_dict(saved_state)

    apply_plan(proposed_opt, saved_state, plan)
    _verify_ownership(proposed_opt, proposed_model, "AdamW", markers)
    assert [g["lr"] for g in proposed_opt.param_groups] == [0.02, 0.03]


def test_live_declared_rename_plus_reorder_repair():
    saved_model = OrderedModel(("a", "b"))
    # Reuse OrderedModel but capture names a.* / b.*; rename to new_a.* / new_b.*.
    saved_opt = torch.optim.Adam(saved_model.parameters(), lr=0.01)
    markers = _fill_markers(saved_opt, saved_model, "Adam")
    saved_manifest = capture_manifest(saved_model, saved_opt)
    saved_state = saved_opt.state_dict()

    proposed_model = RenamedModel(("new_b", "new_a"))
    proposed_opt = torch.optim.Adam(proposed_model.parameters(), lr=0.01)
    proposed_manifest = capture_manifest(proposed_model, proposed_opt)
    renames = {
        "a.weight": "new_a.weight",
        "a.bias": "new_a.bias",
        "b.weight": "new_b.weight",
        "b.bias": "new_b.bias",
    }
    plan = plan_repair(saved_manifest, proposed_manifest, renames=renames)
    assert plan["status"] == "repair"
    assert plan["permutation"] == [2, 3, 0, 1]
    apply_plan(proposed_opt, saved_state, plan)

    proposed_names = _name_by_id(proposed_model)
    for param in proposed_opt.param_groups[0]["params"]:
        new_name = proposed_names[id(param)]
        old_name = new_name.replace("new_", "", 1)
        for key in STATE_KEYS["Adam"]:
            assert torch.equal(proposed_opt.state[param][key], markers[(old_name, key)])


def test_live_capture_manifest_records_tied_weight_aliases_and_roundtrip():
    class TiedModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = torch.nn.Linear(3, 3, bias=False)
            self.dec = torch.nn.Linear(3, 3, bias=False)
            self.dec.weight = self.enc.weight

    model = TiedModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    x = torch.ones(2, 3)
    loss = model.dec(model.enc(x)).pow(2).sum()
    loss.backward()
    optimizer.step()
    manifest = capture_manifest(model, optimizer)
    assert manifest["parameters"][0]["name"] == "enc.weight"
    assert manifest["parameters"][0]["aliases"] == ["dec.weight"]
    assert manifest["state_slots"][0]["state_initialized"] is True
    assert set(manifest["state_slots"][0]["state_keys"]) == {"exp_avg", "exp_avg_sq", "step"}

    proposed_model = TiedModel()
    proposed_model.load_state_dict(model.state_dict())
    proposed_opt = torch.optim.AdamW(proposed_model.parameters(), lr=0.01)
    proposed_manifest = capture_manifest(proposed_model, proposed_opt)
    report = compare_manifests(manifest, proposed_manifest)
    assert report["verdict"] == "SAFE"
    assert plan_repair(manifest, proposed_manifest)["status"] == "no_action"


def test_live_unchanged_layout_native_load_preserves_owners_and_plan_is_no_action():
    saved_model = OrderedModel(("a", "b"))
    saved_opt = make_optimizer("SGD", saved_model.parameters())
    markers = _fill_markers(saved_opt, saved_model, "SGD")
    saved_manifest = capture_manifest(saved_model, saved_opt)
    saved_state = saved_opt.state_dict()

    proposed_model = OrderedModel(("a", "b"))
    proposed_opt = make_optimizer("SGD", proposed_model.parameters())
    proposed_manifest = capture_manifest(proposed_model, proposed_opt)
    report = compare_manifests(saved_manifest, proposed_manifest)
    assert report["verdict"] == "SAFE"
    plan = plan_repair(saved_manifest, proposed_manifest)
    assert plan["status"] == "no_action"
    proposed_opt.load_state_dict(saved_state)
    _verify_ownership(proposed_opt, proposed_model, "SGD", markers)


def test_live_apply_plan_rejects_ambiguous_plan_without_mutating_optimizer():
    saved_model = OrderedModel(("a", "b"))
    saved_opt = torch.optim.AdamW(saved_model.parameters(), lr=0.01)
    saved_manifest = capture_manifest(saved_model, saved_opt)

    proposed_model = OrderedModel(("b", "a"))
    proposed_opt = torch.optim.AdamW(proposed_model.parameters(), lr=0.01)
    proposed_manifest = capture_manifest(proposed_model, proposed_opt)
    # Remove identity by renaming both proposed params without aliases/renames.
    for index, param in enumerate(proposed_manifest["parameters"]):
        param["name"] = f"unknown_{index}"
    for index, slot in enumerate(proposed_manifest["state_slots"]):
        slot["param_name"] = f"unknown_{index}"
    plan = plan_repair(saved_manifest, proposed_manifest)
    assert plan["status"] == "abstained"
    with pytest.raises(ValueError):
        apply_plan(proposed_opt, {"state": {}, "param_groups": []}, plan)
    assert len(proposed_opt.state) == 0


def test_live_build_repaired_state_dict_does_not_mutate_native_state_dict():
    saved_model = OrderedModel(("a", "b"))
    saved_opt = make_optimizer("AdamW", saved_model.parameters())
    _fill_markers(saved_opt, saved_model, "AdamW")
    saved_state = saved_opt.state_dict()
    before = {
        slot: {key: value.clone() for key, value in state.items()}
        for slot, state in saved_state["state"].items()
    }

    proposed_model = OrderedModel(("b", "a"))
    proposed_opt = make_optimizer("AdamW", proposed_model.parameters())
    plan = plan_repair(
        capture_manifest(saved_model, saved_opt),
        capture_manifest(proposed_model, proposed_opt),
    )
    repaired = build_repaired_state_dict(saved_state, plan)
    assert set(repaired["state"].keys()) == {0, 1, 2, 3}
    assert set(saved_state["state"].keys()) == {0, 1, 2, 3}
    for slot, state in before.items():
        for key, tensor in state.items():
            assert torch.equal(saved_state["state"][slot][key], tensor)
