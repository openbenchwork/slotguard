#!/usr/bin/env python3
"""Run the #198694 mechanism reproduction on two pinned CPU PyTorch releases."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "experiments" / "reproduce_198694_worker.py"
REPORT = ROOT / "reports" / "reproduction.json"
PINNED_RELEASES = ("2.9.1+cpu", "2.10.0+cpu")
PYTORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"


def _interpreter_for(version: str) -> Path:
    if version == "2.9.1+cpu":
        candidates = [ROOT / ".venv" / "bin" / "python", Path(sys.executable)]
        for candidate in candidates:
            if candidate.exists():
                probe = subprocess.run(
                    [str(candidate), "-c", "import torch; print(torch.__version__)"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if probe.returncode == 0 and probe.stdout.strip() == version:
                    return candidate
        raise RuntimeError(
            "project environment does not have pinned torch 2.9.1+cpu; run `uv sync`"
        )

    venv_dir = ROOT / ".runtime" / "venvs" / f"torch-{version.split('+')[0]}"
    python = venv_dir / "bin" / "python"
    if python.exists():
        probe = subprocess.run(
            [str(python), "-c", "import torch; print(torch.__version__)"],
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode == 0 and probe.stdout.strip() == version:
            return python
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError(
            f"uv is required to create the pinned torch {version} environment under .runtime"
        )
    venv_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [uv, "venv", str(venv_dir), "--python", "3.12", "-q"],
        check=True,
    )
    subprocess.run(
        [
            uv,
            "pip",
            "install",
            "--python",
            str(python),
            "--index-url",
            PYTORCH_CPU_INDEX,
            f"torch=={version}",
        ],
        check=True,
    )
    return python


def _run_worker(python: Path, pin: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as tmp:
        out_path = Path(tmp) / "worker.json"
        env = dict(os.environ)
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        proc = subprocess.run(
            [str(python), str(WORKER), "--out", str(out_path)],
            capture_output=True,
            text=True,
            cwd=str(ROOT),
            env=env,
            timeout=600,
            check=False,
        )
        if proc.returncode != 0 or not out_path.exists():
            raise RuntimeError(
                f"worker failed for {pin} (exit {proc.returncode}): "
                f"{(proc.stderr or proc.stdout)[-800:]}"
            )
        result = json.loads(out_path.read_text(encoding="utf-8"))
    result["pin"] = pin
    result["pin_verified"] = result.get("torch_version") == pin
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default=str(REPORT),
        help="output report path (default: reports/reproduction.json)",
    )
    args = parser.parse_args(argv)
    report_path = Path(args.out)
    runtime_dir = ROOT / ".runtime"
    runtime_dir.mkdir(exist_ok=True)
    results: list[dict[str, Any]] = []
    for pin in PINNED_RELEASES:
        entry: dict[str, Any] = {"pin": pin}
        try:
            python = _interpreter_for(pin)
            entry = _run_worker(python, pin)
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
            entry["successful_load_with_incorrect_raw_slot_ownership"] = False
            entry["load_succeeded"] = False
            entry["pin_verified"] = False
        results.append(entry)

    successful_loads = sum(1 for r in results if r.get("load_succeeded") is True)
    successful_wrong_loads = sum(
        1
        for r in results
        if r.get("successful_load_with_incorrect_raw_slot_ownership") is True
    )
    pins_verified = sorted(
        r["pin"]
        for r in results
        if r.get("pin_verified") is True
        and r.get("successful_load_with_incorrect_raw_slot_ownership") is True
    )
    report = {
        "schema_version": 1,
        "issue": "https://github.com/pytorch/pytorch/issues/198694",
        "pinned_releases": list(PINNED_RELEASES),
        "results": results,
        "successful_loads": successful_loads,
        "successful_loads_with_incorrect_raw_slot_ownership": successful_wrong_loads,
        "pins_with_verified_wrong_ownership": pins_verified,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    try:
        shown = report_path.resolve().relative_to(ROOT)
    except ValueError:
        shown = report_path
    print(
        f"wrote {shown}: pins={PINNED_RELEASES} "
        f"successful_loads={successful_loads} "
        f"wrong_ownership_loads={successful_wrong_loads}"
    )
    if successful_wrong_loads != len(PINNED_RELEASES) or len(pins_verified) != len(
        PINNED_RELEASES
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
