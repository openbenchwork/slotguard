#!/usr/bin/env python3
"""Generate 100,000-parameter manifests and benchmark metadata comparison."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from slotguard import __version__  # noqa: E402

RUNTIME_DIR = ROOT / ".runtime" / "benchmark"
SAVED_PATH = RUNTIME_DIR / "saved.json"
PROPOSED_PATH = RUNTIME_DIR / "proposed.json"
WORKER_OUT = RUNTIME_DIR / "result.json"
REPORT = ROOT / "reports" / "benchmark.json"
GENERATOR = ROOT / "experiments" / "benchmark_generate.py"
WORKER = ROOT / "experiments" / "benchmark_worker.py"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    # Generate in a separate process so this supervisor stays small and the
    # measured worker's peak RSS reflects only the comparison workload.
    gen = subprocess.run(
        [sys.executable, str(GENERATOR)],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        check=False,
        timeout=300,
    )
    if gen.returncode != 0:
        raise SystemExit(
            f"benchmark manifest generation failed ({gen.returncode}): "
            f"{(gen.stderr or gen.stdout)[-1000:]}"
        )

    started = time.perf_counter()
    proc = subprocess.run(
        [
            sys.executable,
            str(WORKER),
            "--saved",
            str(SAVED_PATH),
            "--proposed",
            str(PROPOSED_PATH),
            "--out",
            str(WORKER_OUT),
        ],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        check=False,
        timeout=300,
    )
    process_wall = time.perf_counter() - started
    if proc.returncode != 0 or not WORKER_OUT.exists():
        raise SystemExit(
            f"benchmark worker failed ({proc.returncode}): "
            f"{(proc.stderr or proc.stdout)[-1000:]}"
        )
    result = json.loads(WORKER_OUT.read_text(encoding="utf-8"))
    result.update(
        {
            "input": {
                "saved_file": ".runtime/benchmark/saved.json",
                "proposed_file": ".runtime/benchmark/proposed.json",
                "saved_sha256": _sha256(SAVED_PATH),
                "proposed_sha256": _sha256(PROPOSED_PATH),
                "saved_bytes": SAVED_PATH.stat().st_size,
                "proposed_bytes": PROPOSED_PATH.stat().st_size,
            },
            "process_wall_seconds": round(process_wall, 6),
            "python_version": sys.version.split()[0],
            "slotguard_version": __version__,
        }
    )
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"wrote {REPORT.relative_to(ROOT)}: records={result['parameter_records']} "
        f"elapsed={result['elapsed_seconds']}s additional_rss={result['additional_rss_mib']}MiB "
        f"verdict={result['verdict']} misassigned={result['misassigned_slot_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
