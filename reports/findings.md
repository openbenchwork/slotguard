# SlotGuard findings

Snapshot from the pre-registered experiments on 2026-12-27 (CPU-only, synthetic
layouts and tiny marker tensors). Canonical numbers and evidence digests are in
`reports/gate.json`; raw per-case evidence is in `cases.json`, `accuracy.json`,
`repair.json`, `reproduction.json` and `benchmark.json`.

## Gate result

All five pre-registered success criteria passed and none of the kill criteria
triggered (`gate_passed=true`, `all_success_passed=true`,
`kill_triggered=false`).

| Criterion | Threshold | Observed |
|---|---|---|
| S1 | Reproduce PyTorch #198694 mechanism on 2 pinned CPU PyTorch releases (2 successful loads with incorrect raw slot ownership) | 2/2 releases (`2.9.1+cpu`, `2.10.0+cpu`); both native loads succeeded with 4/4 raw slots carrying another layer's state |
| S2 | 360 layouts across 3 optimizers, exactly 180 unsafe, 120 safe, 60 ambiguous | 360 layouts (120 per Adam/AdamW/SGD): 180 unsafe, 120 safe, 60 ambiguous |
| S3 | `unsafe_detected=180`, `safe_flagged=0`, `ambiguous_abstained=60` | `unsafe_detected=180`, `safe_flagged=0`, `ambiguous_abstained=60`, `unsafe_missed=0`; 0 ambiguous cases auto-repaired |
| S4 | >=120 unambiguous repairs with exact synthetic slot-to-owner equality after native `load_state_dict` | 180/180 repair attempts verified; 180/180 exact slot-to-owner equality; 0 plan/truth mismatches; 0 native load failures; 0 misassigned slots |
| S5 | 100,000 parameter records <=10 s and <=512 MiB additional RSS | 0.91 s and 337.2 MiB additional RSS (352.7 MiB peak, 15.5 MiB baseline; 1.00 s process wall), 100,000 records per manifest and 4 detected misassigned slots |

Kill criteria: K1 reproduction failure — not triggered; K2 ambiguous
auto-repair — not triggered (0/60); K3 any repair misassigning a slot — not
triggered (0/180); K4 thresholds missed — not triggered.

## What the reproduction shows

On both pinned CPU releases, reordering two identically shaped `Linear(3, 3)`
blocks changed optimizer parameter order while keeping model parameter names and
shapes valid. A fresh AdamW optimizer loaded the saved optimizer state dict
without raising any exception, yet every raw slot (0–3) carried optimizer state
belonging to the other block's corresponding parameter (for example raw slot 0
was current owner `block_b.weight` but its `exp_avg`/`exp_avg_sq`/`step` tensors
were exactly the saved state of `block_a.weight`). This is the silent
misassignment mechanism described in PyTorch issue #198694, which is open
(created 2026-09-25, labeled optimizer/correctness-silent) as checked via the
GitHub API on 2026-12-27. This project does not claim maintainer confirmation or
an upstream fix.

## Detection and abstention behavior

- Same-shaped and mixed-shape reorders, declared-rename reorders, and group
  reconstruction layouts were all classified `UNSAFE_RESUME` (180/180).
- Unchanged layouts, declared renames preserving order, alias-preserved
  identities, and hyperparameter-only changes were all classified `SAFE`
  (120/120, zero false flags).
- Undeclared renames, alias/rename conflicts and unmatched members were all
  classified `AMBIGUOUS` (60/60) and their plans were `abstained` with no slot
  map, permutation or rebuilt groups.
- Every unsafe layout had a verified bijective permutation. The 180 verified
  repairs covered all three optimizers (60 each), including group-only changes
  where native `load_state_dict` rejects mismatched group sizes and the rebuilt
  plan restores successful loading.

## Remediation behavior

The planner's permutation maps each proposed slot to the saved slot holding the
state for its logical owner. After rewriting the saved state dict and loading it
through native PyTorch `Optimizer.load_state_dict` on a fresh proposed optimizer,
all 180 repairs placed every synthetic marker tensor on the exact parameter
identity given by generator-side ground truth. Input state dicts were not
mutated. For compatible group structure the plan preserves saved group
hyperparameters; for changed group structure it builds groups from the proposed
manifest.

## Large-manifest behavior

Both benchmark manifests contain 100,000 parameter records plus 100,000
state-slot records (AdamW, two 50,000-parameter groups). Parsing both JSON files,
resolving 100,000 identities, comparing shapes/groups and serializing the report
took 0.91 s in the measured worker with 337.2 MiB additional RSS above the
post-import baseline (352.7 MiB peak). This is comfortably within the 10 s /
512 MiB thresholds on this CPU-only host.

## Limitations and prior-art status

- Scope is metadata-only and synthetic: no real model weights, GPU, DCP, or
  training-convergence experiment was run.
- Ambiguity handling is conservative: undeclared renames and identity
  conflicts abstain rather than guessing from shape/order.
- Supported/tested repair paths cover Adam, AdamW and momentum SGD; matched
  shape changes are reported unsafe but not auto-repaired.
- Prior art checked: PyTorch issues #198694 and #1489, PyTorch optimizer
  documentation on positional parameter IDs/`param_names`/hooks, Distributed
  Checkpoint, and TrainParity 0.1.0 (PyPI: "Explicit differential tests for
  PyTorch training semantics"). No mature equivalent metadata-only checker was
  found in the bounded search, but that is not proof none exists; native PyTorch
  name-based loading could absorb much of this scope.
