#!/usr/bin/env python3
"""Compute reports/gate.json from checked-in evidence of real runs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORTS = ROOT / "reports"

PINNED_RELEASES = ["2.9.1+cpu", "2.10.0+cpu"]
REQUIRED_OPTIMIZERS = ["Adam", "AdamW", "SGD"]
REQUIRED_CASE_COUNTS = {"unsafe": 180, "safe": 120, "ambiguous": 60}
REQUIRED_TOTAL_CASES = 360
MIN_VERIFIED_REPAIRS = 120
BENCHMARK_PARAMETER_RECORDS = 100_000
MAX_BENCHMARK_SECONDS = 10.0
MAX_BENCHMARK_RSS_MIB = 512.0


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(reports_dir: Path, name: str) -> tuple[dict[str, Any] | None, str | None]:
    path = reports_dir / name
    if not path.exists():
        return None, None
    return json.loads(path.read_text(encoding="utf-8")), _sha256(path)


def _criterion(
    cid: str,
    description: str,
    threshold: str,
    observed: Any,
    passed: bool,
) -> dict[str, Any]:
    return {
        "id": cid,
        "description": description,
        "threshold": threshold,
        "observed": observed,
        "passed": bool(passed),
    }


def build_gate(reports_dir: Path) -> dict[str, Any]:
    reproduction, reproduction_sha = _load(reports_dir, "reproduction.json")
    cases_doc, cases_sha = _load(reports_dir, "cases.json")
    accuracy, accuracy_sha = _load(reports_dir, "accuracy.json")
    repair, repair_sha = _load(reports_dir, "repair.json")
    benchmark, benchmark_sha = _load(reports_dir, "benchmark.json")

    # ---------------- S1: pinned reproduction ----------------
    s1_observed: dict[str, Any] = {}
    s1_passed = False
    if reproduction is None:
        s1_observed = {"error": "reports/reproduction.json missing"}
    else:
        results = reproduction.get("results") or []
        verified_pins = sorted(
            {
                r.get("pin")
                for r in results
                if isinstance(r, dict)
                and r.get("pin") in PINNED_RELEASES
                and r.get("pin_verified") is True
                and r.get("torch_version") == r.get("pin")
                and r.get("load_succeeded") is True
                and r.get("successful_load_with_incorrect_raw_slot_ownership") is True
            }
        )
        successful_wrong_loads = sum(
            1
            for r in results
            if isinstance(r, dict)
            and r.get("load_succeeded") is True
            and r.get("successful_load_with_incorrect_raw_slot_ownership") is True
            and r.get("pin") in PINNED_RELEASES
            and r.get("torch_version") == r.get("pin")
            and r.get("pin_verified") is True
        )
        slot_counts = {
            r.get("pin"): r.get("incorrect_raw_slot_ownership_slots")
            for r in results
            if isinstance(r, dict)
        }
        s1_observed = {
            "pinned_releases": PINNED_RELEASES,
            "verified_pins": verified_pins,
            "successful_loads_with_incorrect_raw_slot_ownership": successful_wrong_loads,
            "incorrect_raw_slot_ownership_slots_by_release": slot_counts,
            "reported_successful_loads": reproduction.get("successful_loads"),
            "reported_successful_wrong_loads": reproduction.get(
                "successful_loads_with_incorrect_raw_slot_ownership"
            ),
        }
        s1_passed = (
            len(verified_pins) == len(PINNED_RELEASES)
            and set(verified_pins) == set(PINNED_RELEASES)
            and successful_wrong_loads == len(PINNED_RELEASES)
        )

    # ---------------- S2: layout corpus ----------------
    s2_observed: dict[str, Any] = {}
    s2_passed = False
    if cases_doc is None:
        s2_observed = {"error": "reports/cases.json missing"}
    else:
        cases = cases_doc.get("cases") or []
        label_counts = {"unsafe": 0, "safe": 0, "ambiguous": 0}
        optimizer_counts: dict[str, int] = {}
        param_counts_by_label = {key: 0 for key in label_counts}
        for case in cases:
            label = case.get("label")
            if label in label_counts:
                label_counts[label] += 1
                param_counts_by_label[label] += 1
            optimizer = case.get("optimizer")
            optimizer_counts[optimizer] = optimizer_counts.get(optimizer, 0) + 1
        s2_observed = {
            "total_cases": len(cases),
            "counts": label_counts,
            "optimizers": sorted(k for k in optimizer_counts if k),
            "counts_by_optimizer": dict(sorted(optimizer_counts.items())),
        }
        s2_passed = (
            len(cases) == REQUIRED_TOTAL_CASES
            and label_counts == REQUIRED_CASE_COUNTS
            and set(optimizer_counts) == set(REQUIRED_OPTIMIZERS)
            and all(count > 0 for count in optimizer_counts.values())
        )

    # ---------------- S3: detection accuracy ----------------
    s3_observed: dict[str, Any] = {}
    s3_passed = False
    cases_sha_current = cases_sha
    accuracy_fresh = (
        accuracy is not None and accuracy.get("input_cases_sha256") == cases_sha_current
    )
    if accuracy is None:
        s3_observed = {"error": "reports/accuracy.json missing"}
    else:
        case_records = accuracy.get("cases") or []
        unsafe_detected = 0
        safe_flagged = 0
        ambiguous_abstained = 0
        for record in case_records:
            label = record.get("label")
            verdict = record.get("verdict")
            if label == "unsafe" and verdict == "UNSAFE_RESUME":
                unsafe_detected += 1
            elif label == "safe" and verdict != "SAFE":
                safe_flagged += 1
            elif (
                label == "ambiguous"
                and verdict == "AMBIGUOUS"
                and record.get("plan_status") == "abstained"
            ):
                ambiguous_abstained += 1
        s3_observed = {
            "unsafe_detected": unsafe_detected,
            "safe_flagged": safe_flagged,
            "ambiguous_abstained": ambiguous_abstained,
            "cases_evaluated": len(case_records),
            "evidence_fresh": accuracy_fresh,
            "input_cases_sha256": accuracy.get("input_cases_sha256"),
            "current_cases_sha256": cases_sha_current,
            "reported": {
                "unsafe_detected": accuracy.get("unsafe_detected"),
                "safe_flagged": accuracy.get("safe_flagged"),
                "ambiguous_abstained": accuracy.get("ambiguous_abstained"),
            },
        }
        s3_passed = (
            accuracy_fresh
            and unsafe_detected == 180
            and safe_flagged == 0
            and ambiguous_abstained == 60
            and len(case_records) == REQUIRED_TOTAL_CASES
        )

    # ---------------- S4: verified repairs ----------------
    s4_observed: dict[str, Any] = {}
    s4_passed = False
    repair_fresh = repair is not None and repair.get("input_cases_sha256") == cases_sha_current
    misassigned_from_details = 0
    native_load_failures_from_details = 0
    if repair is None:
        s4_observed = {"error": "reports/repair.json missing"}
    else:
        details = repair.get("details") or []
        verified = 0
        exact = 0
        attempted = 0
        for item in details:
            if item.get("plan_status") != "repair":
                continue
            attempted += 1
            if (
                item.get("verified") is True
                and item.get("plan_truth_matches") is True
                and item.get("native_load_succeeded") is True
                and item.get("exact_slot_owner_equality") is True
            ):
                verified += 1
            if item.get("exact_slot_owner_equality") is True:
                exact += 1
            if not item.get("native_load_succeeded"):
                native_load_failures_from_details += 1
            if item.get("plan_truth_matches") is False or (
                item.get("native_load_succeeded") is True
                and item.get("exact_slot_owner_equality") is False
            ):
                misassigned_from_details += 1
        s4_observed = {
            "verified_unambiguous_repairs": verified,
            "exact_slot_owner_equality_repairs": exact,
            "repair_attempts": attempted,
            "details_count": len(details),
            "evidence_fresh": repair_fresh,
            "input_cases_sha256": repair.get("input_cases_sha256"),
            "current_cases_sha256": cases_sha_current,
            "reported_verified_unambiguous_repairs": repair.get("verified_unambiguous_repairs"),
            "torch_version": (repair.get("optimizer_versions") or {}).get("torch"),
        }
        s4_passed = repair_fresh and verified >= MIN_VERIFIED_REPAIRS and verified == exact

    # ---------------- S5: large-manifest benchmark ----------------
    s5_observed: dict[str, Any] = {}
    s5_passed = False
    if benchmark is None:
        s5_observed = {"error": "reports/benchmark.json missing"}
    else:
        records = benchmark.get("parameter_records")
        saved_records = benchmark.get("saved_parameter_records")
        elapsed = benchmark.get("elapsed_seconds")
        additional_rss = benchmark.get("additional_rss_mib")
        s5_observed = {
            "parameter_records": records,
            "saved_parameter_records": saved_records,
            "elapsed_seconds": elapsed,
            "additional_rss_mib": additional_rss,
            "peak_rss_mib": benchmark.get("peak_rss_mib"),
            "verdict": benchmark.get("verdict"),
            "misassigned_slot_count": benchmark.get("misassigned_slot_count"),
        }
        s5_passed = (
            records == BENCHMARK_PARAMETER_RECORDS
            and saved_records == BENCHMARK_PARAMETER_RECORDS
            and isinstance(elapsed, (int, float))
            and elapsed <= MAX_BENCHMARK_SECONDS
            and isinstance(additional_rss, (int, float))
            and additional_rss <= MAX_BENCHMARK_RSS_MIB
        )

    criteria = [
        _criterion(
            "S1",
            "reproduce PyTorch #198694 mechanism on 2 pinned CPU PyTorch releases "
            "(2 successful loads with incorrect raw slot ownership).",
            "2 pinned CPU PyTorch releases (2.9.1+cpu, 2.10.0+cpu), each with a "
            "successful load with incorrect raw slot ownership",
            s1_observed,
            s1_passed,
        ),
        _criterion(
            "S2",
            "360 layouts across 3 optimizers: exactly 180 unsafe, 120 safe, 60 ambiguous.",
            "total=360, unsafe=180, safe=120, ambiguous=60 across Adam, AdamW, SGD",
            s2_observed,
            s2_passed,
        ),
        _criterion(
            "S3",
            "unsafe_detected=180, safe_flagged=0, ambiguous_abstained=60.",
            "unsafe_detected=180, safe_flagged=0, ambiguous_abstained=60 on fresh cases.json",
            s3_observed,
            s3_passed,
        ),
        _criterion(
            "S4",
            ">=120 unambiguous repairs with exact synthetic slot-to-owner equality "
            "after native load_state_dict.",
            ">=120 verified repairs with exact synthetic slot-to-owner equality after "
            "native load_state_dict",
            s4_observed,
            s4_passed,
        ),
        _criterion(
            "S5",
            "100,000-parameter-record benchmark <=10 s and <=512 MiB additional RSS.",
            "parameter_records=100000, elapsed_seconds<=10, additional_rss_mib<=512",
            s5_observed,
            s5_passed,
        ),
    ]
    all_success_passed = all(item["passed"] for item in criteria)
    failed_ids = [item["id"] for item in criteria if not item["passed"]]

    # ---------------- kill criteria ----------------
    k1_observed = {
        "s1_passed": s1_passed,
        "successful_loads_with_incorrect_raw_slot_ownership": s1_observed.get(
            "successful_loads_with_incorrect_raw_slot_ownership", 0
        ),
        "verified_pins": s1_observed.get("verified_pins", []),
    }
    k1_triggered = not s1_passed

    accuracy_auto_repaired_ambiguous = 0
    accuracy_ambiguous_checked = 0
    if accuracy is not None:
        for record in accuracy.get("cases") or []:
            if record.get("label") != "ambiguous":
                continue
            accuracy_ambiguous_checked += 1
            if record.get("plan_status") != "abstained" or record.get("auto_repaired") is True:
                accuracy_auto_repaired_ambiguous += 1
    repair_auto_repaired_ambiguous = 0
    repair_ambiguous_checked = 0
    if repair is not None:
        repair_ambiguous_checked = int(repair.get("ambiguous_checked") or 0)
        repair_auto_repaired_ambiguous = int(repair.get("ambiguous_auto_repaired") or 0)
        repair_auto_repaired_ambiguous = max(
            repair_auto_repaired_ambiguous,
            len(repair.get("ambiguous_failures") or []),
        )
    ambiguous_auto_repaired = max(
        accuracy_auto_repaired_ambiguous, repair_auto_repaired_ambiguous
    )
    k2_observed = {
        "ambiguous_auto_repaired": ambiguous_auto_repaired,
        "accuracy_ambiguous_checked": accuracy_ambiguous_checked,
        "accuracy_auto_repaired": accuracy_auto_repaired_ambiguous,
        "repair_ambiguous_checked": repair_ambiguous_checked,
        "repair_auto_repaired": repair_auto_repaired_ambiguous,
    }
    k2_triggered = ambiguous_auto_repaired > 0

    reported_misassigned = int(repair.get("repairs_with_misassigned_slots") or 0) if repair else 0
    k3_observed = {
        "repairs_with_misassigned_slots": max(
            reported_misassigned, misassigned_from_details
        ),
        "details_misassigned": misassigned_from_details,
        "reported_misassigned": reported_misassigned,
        "native_load_failures": native_load_failures_from_details,
    }
    k3_triggered = k3_observed["repairs_with_misassigned_slots"] > 0

    k4_observed = {
        "all_success_passed": all_success_passed,
        "failed_criteria": failed_ids,
    }
    k4_triggered = not all_success_passed

    kill_criteria = [
        {
            "id": "K1",
            "description": "pinned reproduction fails",
            "observed": k1_observed,
            "triggered": bool(k1_triggered),
        },
        {
            "id": "K2",
            "description": "any ambiguous case auto-repaired",
            "observed": k2_observed,
            "triggered": bool(k2_triggered),
        },
        {
            "id": "K3",
            "description": "any repair misassigns a slot",
            "observed": k3_observed,
            "triggered": bool(k3_triggered),
        },
        {
            "id": "K4",
            "description": "thresholds missed",
            "observed": k4_observed,
            "triggered": bool(k4_triggered),
        },
    ]

    kill_triggered = any(item["triggered"] for item in kill_criteria)
    gate_passed = bool(all_success_passed and not kill_triggered)
    evidence = {
        name: digest
        for name, digest in (
            ("reports/reproduction.json", reproduction_sha),
            ("reports/cases.json", cases_sha),
            ("reports/accuracy.json", accuracy_sha),
            ("reports/repair.json", repair_sha),
            ("reports/benchmark.json", benchmark_sha),
        )
    }
    return {
        "schema_version": 1,
        "criteria": criteria,
        "kill_criteria": kill_criteria,
        "all_success_passed": all_success_passed,
        "kill_triggered": kill_triggered,
        "gate_passed": gate_passed,
        "evidence_sha256": evidence,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports-dir", default=str(DEFAULT_REPORTS))
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    reports_dir = Path(args.reports_dir)
    out_path = Path(args.out) if args.out else reports_dir / "gate.json"
    gate = build_gate(reports_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(gate, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"wrote {out_path}: gate_passed={gate['gate_passed']} "
        f"all_success_passed={gate['all_success_passed']} "
        f"kill_triggered={gate['kill_triggered']}"
    )
    for criterion in gate["criteria"]:
        print(f"  {criterion['id']}: passed={criterion['passed']}")
    for kill in gate["kill_criteria"]:
        if kill["triggered"]:
            print(f"  {kill['id']}: TRIGGERED ({kill['description']})")
    return 0 if gate["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
