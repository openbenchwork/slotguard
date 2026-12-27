#!/usr/bin/env python3
"""Evaluate SlotGuard detection and abstention on reports/cases.json."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from slotguard import (  # noqa: E402
    VERDICT_AMBIGUOUS,
    VERDICT_SAFE,
    VERDICT_UNSAFE,
    compare_manifests,
    plan_repair,
)

CASES = ROOT / "reports" / "cases.json"
REPORT = ROOT / "reports" / "accuracy.json"


def _has_repair_payload(plan: dict[str, Any]) -> bool:
    return bool(
        plan.get("status") not in (None, "abstained", "no_action")
        or "slot_map" in plan
        or "permutation" in plan
        or "param_groups" in plan
    )


def main() -> int:
    raw = CASES.read_bytes()
    cases_doc = json.loads(raw)
    cases_sha256 = hashlib.sha256(raw).hexdigest()
    cases = cases_doc["cases"]

    matrix: dict[str, dict[str, int]] = {}
    per_case: list[dict[str, Any]] = []
    unsafe_detected = 0
    unsafe_missed = 0
    safe_flagged = 0
    safe_correct = 0
    ambiguous_abstained = 0
    ambiguous_auto_repaired = 0
    unsafe_plan_available = 0
    by_optimizer: dict[str, dict[str, int]] = {}

    for case in cases:
        label = case["label"]
        optimizer = case["optimizer"]
        report = compare_manifests(case["saved"], case["proposed"])
        plan = plan_repair(case["saved"], case["proposed"])
        verdict = report["verdict"]
        matrix.setdefault(label, {})
        matrix[label][verdict] = matrix[label].get(verdict, 0) + 1
        opt_counts = by_optimizer.setdefault(
            optimizer,
            {"unsafe_detected": 0, "safe_flagged": 0, "ambiguous_abstained": 0},
        )

        auto_repaired = False
        if label == "unsafe":
            if verdict == VERDICT_UNSAFE:
                unsafe_detected += 1
                opt_counts["unsafe_detected"] += 1
            else:
                unsafe_missed += 1
            if plan.get("status") == "repair" and plan.get("verified_permutation"):
                unsafe_plan_available += 1
        elif label == "safe":
            if verdict == VERDICT_SAFE:
                safe_correct += 1
            else:
                safe_flagged += 1
                opt_counts["safe_flagged"] += 1
        elif label == "ambiguous":
            if (
                verdict == VERDICT_AMBIGUOUS
                and plan.get("status") == "abstained"
                and not _has_repair_payload(plan)
            ):
                ambiguous_abstained += 1
                opt_counts["ambiguous_abstained"] += 1
            if plan.get("status") == "repair" or (
                _has_repair_payload(plan) and plan.get("status") != "no_action"
            ):
                auto_repaired = True
                ambiguous_auto_repaired += 1
        per_case.append(
            {
                "case_id": case["case_id"],
                "optimizer": optimizer,
                "label": label,
                "category": case["category"],
                "verdict": verdict,
                "plan_status": plan.get("status"),
                "auto_repaired": auto_repaired,
                "misassigned_slot_count": len(report.get("misassigned_slots") or []),
            }
        )

    output = {
        "schema_version": 1,
        "input": "reports/cases.json",
        "input_cases_sha256": cases_sha256,
        "total_cases": len(cases),
        "unsafe_detected": unsafe_detected,
        "unsafe_missed": unsafe_missed,
        "safe_correct": safe_correct,
        "safe_flagged": safe_flagged,
        "ambiguous_abstained": ambiguous_abstained,
        "ambiguous_auto_repaired": ambiguous_auto_repaired,
        "unsafe_plan_available": unsafe_plan_available,
        "confusion_matrix": matrix,
        "by_optimizer": by_optimizer,
        "cases": per_case,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"wrote {REPORT.relative_to(ROOT)}: unsafe_detected={unsafe_detected} "
        f"safe_flagged={safe_flagged} ambiguous_abstained={ambiguous_abstained} "
        f"ambiguous_auto_repaired={ambiguous_auto_repaired}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
