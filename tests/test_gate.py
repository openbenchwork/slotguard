from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_check_gate():
    path = ROOT / "experiments" / "check_gate.py"
    spec = importlib.util.spec_from_file_location("slotguard_check_gate", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_checked_in_gate_json_passes_and_matches_fresh_recompute():
    gate_path = ROOT / "reports" / "gate.json"
    checked_in = json.loads(gate_path.read_text(encoding="utf-8"))
    assert checked_in["gate_passed"] is True
    assert checked_in["all_success_passed"] is True
    assert checked_in["kill_triggered"] is False
    assert [c["id"] for c in checked_in["criteria"]] == ["S1", "S2", "S3", "S4", "S5"]
    assert all(c["passed"] is True for c in checked_in["criteria"])
    assert [k["id"] for k in checked_in["kill_criteria"]] == ["K1", "K2", "K3", "K4"]
    assert all(k["triggered"] is False for k in checked_in["kill_criteria"])

    check_gate = _load_check_gate()
    recomputed = check_gate.build_gate(ROOT / "reports")
    assert recomputed == checked_in


def test_check_gate_detects_misassigned_repair_evidence(tmp_path):
    check_gate = _load_check_gate()
    reports = tmp_path / "reports"
    shutil.copytree(ROOT / "reports", reports)
    repair_path = reports / "repair.json"
    repair = json.loads(repair_path.read_text(encoding="utf-8"))
    repair["details"][0]["native_load_succeeded"] = True
    repair["details"][0]["exact_slot_owner_equality"] = False
    repair["details"][0]["verified"] = False
    repair_path.write_text(json.dumps(repair), encoding="utf-8")

    gate = check_gate.build_gate(reports)
    assert gate["gate_passed"] is False
    assert gate["kill_triggered"] is True
    k3 = next(k for k in gate["kill_criteria"] if k["id"] == "K3")
    assert k3["triggered"] is True
    assert k3["observed"]["repairs_with_misassigned_slots"] >= 1


def test_check_gate_detects_benchmark_threshold_miss_and_k4(tmp_path):
    check_gate = _load_check_gate()
    reports = tmp_path / "reports"
    shutil.copytree(ROOT / "reports", reports)
    bench_path = reports / "benchmark.json"
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    bench["elapsed_seconds"] = 11.5
    bench_path.write_text(json.dumps(bench), encoding="utf-8")

    gate = check_gate.build_gate(reports)
    assert gate["gate_passed"] is False
    s5 = next(c for c in gate["criteria"] if c["id"] == "S5")
    assert s5["passed"] is False
    k4 = next(k for k in gate["kill_criteria"] if k["id"] == "K4")
    assert k4["triggered"] is True
    assert "S5" in k4["observed"]["failed_criteria"]
