#!/usr/bin/env python3
"""Generate reports/cases.json deterministically."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

from casegen import generate_cases  # noqa: E402


def main() -> int:
    out = ROOT / "reports" / "cases.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = generate_cases()
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"wrote {out.relative_to(ROOT)}: total={payload['total_cases']} "
        f"counts={payload['counts']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
