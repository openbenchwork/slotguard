# Changelog

All notable changes are documented here.

## v0.1.0 — 2026-12-27

Initial public release after passing the pre-registered gate in `GATE.md`.

### Added

- Metadata-only manifest schema v1 for optimizer layouts: parameter names,
  aliases, shapes, dtypes, numel, group membership, hyperparameters, state
  slots and declared renames.
- Pure-Python detection (`slotguard.compare_manifests`) with three verdicts:
  `UNSAFE_RESUME`, `SAFE`, `AMBIGUOUS`; reports misassigned slots, affected
  state keys, shape/group blockers and ambiguity reasons.
- Repair planner (`slotguard.plan_repair`) with verified bijective permutations,
  group reconstruction and explicit abstention on ambiguous layouts.
- `build_repaired_state_dict` (pure Python) and optional PyTorch helpers
  `capture_manifest` / `apply_plan` using native `Optimizer.load_state_dict`.
- CLI: `slotguard inspect`, `slotguard compare`, `slotguard plan`, plus
  `--rename`, JSON output and `--fail-on`.
- Deterministic synthetic corpus of 360 layouts across Adam, AdamW and SGD
  (180 unsafe, 120 safe, 60 ambiguous).
- Experiments generating checked-in evidence in `reports/`:
  - reproduction of the PyTorch #198694 mechanism on pinned CPU PyTorch
    `2.9.1+cpu` and `2.10.0+cpu`;
  - detection accuracy (`unsafe_detected=180`, `safe_flagged=0`,
    `ambiguous_abstained=60`);
  - 180/180 verified repairs with exact synthetic slot-to-owner equality after
    native `load_state_dict`;
  - 100,000-parameter-record benchmark at 0.91 s and 337.2 MiB additional RSS.
- Automated gate check (`experiments/check_gate.py` → `reports/gate.json`) with
  `gate_passed=true`, no kill criteria triggered, and freshness checks for
  generated evidence.
- Test suite (43 tests, unit + live PyTorch), Ruff linting, pinned `uv.lock`,
  Apache-2.0 license and GitHub Actions CI.

### Known limitations

- Metadata-only and synthetic-layout validation only; no real checkpoint files,
  model weights, GPUs, DCP integration or convergence experiments.
- Renames require explicit declarations or aliases; ambiguous layouts abstain.
- Tested optimizer support is Adam, AdamW and momentum SGD.
