#!/usr/bin/env python3
"""Measure one metadata-only comparison of large manifests."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

# Import the comparison implementation before measuring the baseline.
from slotguard import compare_manifests  # noqa: E402


def _status_kib() -> dict[str, int]:
    status = Path("/proc/self/status").read_text(encoding="utf-8")
    values: dict[str, int] = {}
    for line in status.splitlines():
        if line.startswith("VmRSS:"):
            values["rss"] = int(line.split()[1])
        elif line.startswith("VmHWM:"):
            values["hwm"] = int(line.split()[1])
    if "rss" not in values or "hwm" not in values:
        raise RuntimeError("VmRSS/VmHWM not found in /proc/self/status")
    return values


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--saved", required=True)
    parser.add_argument("--proposed", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    gc.collect()
    baseline_status = _status_kib()
    baseline_rss_kib = baseline_status["rss"]

    t0 = time.perf_counter()
    with open(args.saved, encoding="utf-8") as handle:
        saved = json.load(handle)
    with open(args.proposed, encoding="utf-8") as handle:
        proposed = json.load(handle)
    report = compare_manifests(saved, proposed)
    report_bytes = len(json.dumps(report, sort_keys=True))
    t1 = time.perf_counter()

    final_status = _status_kib()
    peak_rss_kib = final_status["hwm"]
    elapsed = t1 - t0
    additional_kib = max(0, peak_rss_kib - baseline_rss_kib)
    result = {
        "schema_version": 1,
        "parameter_records": len(proposed["parameters"]),
        "saved_parameter_records": len(saved["parameters"]),
        "elapsed_seconds": round(elapsed, 6),
        "baseline_rss_mib": round(baseline_rss_kib / 1024.0, 3),
        "peak_rss_mib": round(peak_rss_kib / 1024.0, 3),
        "additional_rss_mib": round(additional_kib / 1024.0, 3),
        "verdict": report["verdict"],
        "misassigned_slot_count": len(report.get("misassigned_slots") or []),
        "report_json_bytes": report_bytes,
    }
    Path(args.out).write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
