from __future__ import annotations

import json

import pytest

from helpers import manifest, param
from slotguard.cli import main


def _write(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def test_cli_inspect_human_json_and_json_out(tmp_path, capsys):
    path = _write(
        tmp_path / "m.json",
        manifest("AdamW", [param("a", [2, 2]), param("b", [2])], [2]),
    )
    assert main(["inspect", path]) == 0
    out = capsys.readouterr().out
    assert "Optimizer: AdamW" in out
    assert "Parameters: 2" in out
    assert "Groups: 1 sizes=[2]" in out

    assert main(["inspect", path, "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["optimizer"]["type"] == "AdamW"
    assert summary["parameter_count"] == 2

    json_out = tmp_path / "summary.json"
    assert main(["inspect", path, "--json-out", str(json_out)]) == 0
    assert json.loads(json_out.read_text(encoding="utf-8"))["total_numel"] == 6


def test_cli_compare_json_human_and_fail_on(tmp_path, capsys):
    saved = _write(
        tmp_path / "saved.json",
        manifest("AdamW", [param("a", [2, 2]), param("b", [2, 2])], [2]),
    )
    proposed = _write(
        tmp_path / "proposed.json",
        manifest("AdamW", [param("b", [2, 2]), param("a", [2, 2])], [2]),
    )
    assert main(["compare", saved, proposed, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["verdict"] == "UNSAFE_RESUME"
    assert len(report["misassigned_slots"]) == 2

    assert main(["compare", saved, proposed]) == 0
    text = capsys.readouterr().out
    assert "UNSAFE RESUME" in text
    assert "Verified permutation available." in text

    assert main(["compare", saved, proposed, "--fail-on", "unsafe"]) == 2
    capsys.readouterr()
    assert main(["compare", saved, proposed, "--fail-on", "ambiguous"]) == 0
    capsys.readouterr()

    report_path = tmp_path / "report.json"
    assert main(["compare", saved, proposed, "--json", "--json-out", str(report_path)]) == 0
    capsys.readouterr()
    assert json.loads(report_path.read_text(encoding="utf-8"))["verdict"] == "UNSAFE_RESUME"


def test_cli_compare_rename_flags_resolve_identity(tmp_path, capsys):
    saved = _write(
        tmp_path / "saved.json",
        manifest("Adam", [param("a", [2]), param("b", [2])], [2]),
    )
    proposed = _write(
        tmp_path / "proposed.json",
        manifest("Adam", [param("y", [2]), param("x", [2])], [2]),
    )
    assert main(["compare", saved, proposed, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "AMBIGUOUS"

    argv = ["compare", saved, proposed, "--json", "--rename", "a=x", "--rename", "b=y"]
    assert main(argv) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["verdict"] == "UNSAFE_RESUME"
    assert report["misassigned_slots"][0]["proposed_owner"] == "y"


def test_cli_plan_abstains_on_ambiguous_input(tmp_path, capsys):
    saved = _write(
        tmp_path / "saved.json",
        manifest("SGD", [param("a", [2])], [1]),
    )
    proposed = _write(
        tmp_path / "proposed.json",
        manifest("SGD", [param("new_name", [2])], [1]),
    )
    plan_path = tmp_path / "plan.json"
    assert main(["plan", saved, proposed, "--json-out", str(plan_path)]) == 0
    printed = json.loads(capsys.readouterr().out)
    written = json.loads(plan_path.read_text(encoding="utf-8"))
    assert printed == written
    assert printed["status"] == "abstained"
    for field in ("slot_map", "permutation", "param_groups"):
        assert field not in printed


def test_cli_reports_invalid_manifest_from_stdin_style_errors(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text("{broken", encoding="utf-8")
    assert main(["inspect", str(bad)]) == 1
    captured = capsys.readouterr()
    assert "slotguard:" in captured.err
    assert "invalid JSON" in captured.err


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "slotguard 0.1.0" in capsys.readouterr().out
