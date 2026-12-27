"""Command-line interface for SlotGuard."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from . import __version__
from .compare import (
    VERDICT_AMBIGUOUS,
    VERDICT_SAFE,
    VERDICT_UNSAFE,
    compare_manifests,
    format_diagnostic,
)
from .manifest import ManifestError, load_manifest, summarize_manifest
from .plan import plan_repair


def _parse_rename(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("rename must have the form OLD=NEW")
    old, new = value.split("=", 1)
    if not old or not new:
        raise argparse.ArgumentTypeError("rename must have non-empty OLD and NEW names")
    return old, new


def _renames_to_dict(pairs: list[tuple[str, str]] | None) -> dict[str, str]:
    result: dict[str, str] = {}
    for old, new in pairs or []:
        result[old] = new
    return result


def _write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def _cmd_inspect(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    summary = summarize_manifest(manifest)
    if args.json_out:
        _write_json(args.json_out, summary)
    if args.json:
        _print_json(summary)
    else:
        opt = summary["optimizer"]
        print(f"Manifest: {args.manifest}")
        print(f"Optimizer: {opt['type']}")
        print(f"Parameters: {summary['parameter_count']}")
        print(f"Groups: {summary['group_count']} sizes={summary['group_sizes']}")
        print(f"State slots: {summary['state_slot_count']}")
        print(f"State keys: {', '.join(opt['state_keys']) or '(none)'}")
        print(f"Total numel: {summary['total_numel']}")
        print(f"Declared aliases: {summary['declared_alias_count']}")
        print(f"Declared renames: {summary['declared_rename_count']}")
        print(f"Shapes: {json.dumps(summary['shape_histogram'], sort_keys=True)}")
        print(f"Dtypes: {json.dumps(summary['dtype_histogram'], sort_keys=True)}")
    return 0


def _should_fail(verdict: str, fail_on: str) -> bool:
    if fail_on == "never":
        return False
    if fail_on == "any":
        return verdict != VERDICT_SAFE
    if fail_on == "unsafe":
        return verdict == VERDICT_UNSAFE
    if fail_on == "ambiguous":
        return verdict == VERDICT_AMBIGUOUS
    return False


def _cmd_compare(args: argparse.Namespace) -> int:
    saved = load_manifest(args.saved, role="saved manifest")
    proposed = load_manifest(args.proposed, role="proposed manifest")
    report = compare_manifests(saved, proposed, renames=_renames_to_dict(args.rename))
    if args.json_out:
        _write_json(args.json_out, report)
    if args.json:
        _print_json(report)
    else:
        print(format_diagnostic(report))
    return 2 if _should_fail(report["verdict"], args.fail_on) else 0


def _cmd_plan(args: argparse.Namespace) -> int:
    saved = load_manifest(args.saved, role="saved manifest")
    proposed = load_manifest(args.proposed, role="proposed manifest")
    plan = plan_repair(saved, proposed, renames=_renames_to_dict(args.rename))
    if args.json_out:
        _write_json(args.json_out, plan)
    _print_json(plan)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="slotguard",
        description=(
            "Metadata-only preflight detection and verified repair of PyTorch "
            "optimizer-state misassignment after model refactoring."
        ),
    )
    parser.add_argument("--version", action="version", version=f"slotguard {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    inspect_p = sub.add_parser("inspect", help="summarize a captured manifest")
    inspect_p.add_argument("manifest")
    inspect_p.add_argument("--json", action="store_true", help="print JSON summary")
    inspect_p.add_argument("--json-out", metavar="PATH", help="write JSON summary to PATH")
    inspect_p.set_defaults(func=_cmd_inspect)

    compare_p = sub.add_parser(
        "compare", help="compare saved and proposed optimizer layouts"
    )
    compare_p.add_argument("saved")
    compare_p.add_argument("proposed")
    compare_p.add_argument(
        "--rename",
        action="append",
        type=_parse_rename,
        default=[],
        metavar="OLD=NEW",
        help="declare a saved-to-proposed parameter rename (repeatable)",
    )
    compare_p.add_argument("--json", action="store_true", help="print JSON report")
    compare_p.add_argument("--json-out", metavar="PATH", help="write JSON report to PATH")
    compare_p.add_argument(
        "--fail-on",
        choices=["never", "unsafe", "ambiguous", "any"],
        default="never",
        help="return exit code 2 when the verdict matches (default: never)",
    )
    compare_p.set_defaults(func=_cmd_compare)

    plan_p = sub.add_parser(
        "plan", help="generate a verified repair plan or explicitly abstain"
    )
    plan_p.add_argument("saved")
    plan_p.add_argument("proposed")
    plan_p.add_argument(
        "--rename",
        action="append",
        type=_parse_rename,
        default=[],
        metavar="OLD=NEW",
        help="declare a saved-to-proposed parameter rename (repeatable)",
    )
    plan_p.add_argument("--json-out", metavar="PATH", help="write JSON plan to PATH")
    plan_p.set_defaults(func=_cmd_plan)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ManifestError as exc:
        print(f"slotguard: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
