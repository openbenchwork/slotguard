# SlotGuard methodology

This document records the pre-registered criteria, experiment design,
definitions, and exact scope of what was run. The criteria in [`GATE.md`](../GATE.md)
were copied from `proposals/batch-06-selected.md` before the implementation was
built and were not weakened.

## Environment and reproducibility

- Python 3.12.13 (project pins `3.12` in `.python-version`).
- Main project environment: `torch==2.9.1+cpu` from the PyTorch CPU wheel index,
  Python stdlib-only metadata core, optional torch helpers.
- Reproduction environment: `torch==2.10.0+cpu` in an ignored
  `.runtime/venvs/torch-2.10.0` virtual environment created by
  `experiments/reproduce_198694.py` with `uv`.
- CPU only; no GPUs, no model weights, no checkpoint binaries, no network API
  calls or paid services. Tiny synthetic tensors and marker values live only in
  memory or under ignored `.runtime/`.
- Each experiment script writes deterministic JSON reports under `reports/`
  (timing/memory fields in `benchmark.json` naturally vary between runs). The
  360-case corpus is regenerated deterministically from seed `20261227`; the
  checked-in `reports/cases.json` SHA-256 is cross-checked by
  `experiments/check_gate.py` against `accuracy.json` and `repair.json`.

Regeneration commands:

```bash
make reproduce-198694   # reports/reproduction.json
make layouts            # reports/cases.json
make accuracy           # reports/accuracy.json
make repair             # reports/repair.json
make benchmark          # reports/benchmark.json
make gate               # all of the above + reports/gate.json
```

## Manifest model

A manifest is metadata only. Parameters are ordered in flattened optimizer order
(the concatenation of the optimizer's parameter groups, which is the order
PyTorch assigns integer slot IDs in `Optimizer.state_dict()`). Each parameter
records `index`, `name`, `aliases`, `shape`, `dtype`, `numel`, `group`,
`requires_grad` and `state_keys`. Groups record `param_indices` and JSON
hyperparameters. `state_slots` (optional) mirrors the saved slot layout.
`renames` maps saved names to proposed names.

`slotguard.torch_api.capture_manifest(model, optimizer)` builds this document
from a live PyTorch model and optimizer. It reads names with
`model.named_parameters(remove_duplicate=False)` so tied parameters keep their
secondary names as aliases, and reads optimizer ordering from
`optimizer.param_groups`. It captures no tensor values.

## Verdict definitions

- **unsafe**: parameter identity is uniquely resolved between saved and proposed
  manifests, and at least one of the following holds:
  - at least one positional slot would attach saved state to a different logical
    parameter under native positional `load_state_dict` (a misassigned slot);
  - group count or per-group parameter sizes differ from the saved layout, which
    makes native `load_state_dict` fail loudly (a load blocker);
  - a shape differs at the same positional slot (native load either fails or
    would attach incompatible state), or a matched logical parameter changed
    shape (reported unsafe but not auto-repaired).
- **safe**: identity is uniquely resolved, every positional slot already belongs
  to the same logical parameter, all positional shapes match, and parameter-group
  structure is native-compatible. Hyperparameter-only differences are recorded as
  warnings, not unsafe flags.
- **ambiguous**: identity is not uniquely resolved. Causes include undeclared
  renames, unmatched saved/proposed parameters, duplicate saved identity tokens,
  conflicting candidates, rename target/source conflicts, parameter count
  mismatch, conflicting rename declarations, or optimizer type mismatch. The
  detector abstains and the planner emits no repair payload.

Identity resolution uses saved names and aliases as tokens, adds declared rename
targets as tokens on their saved source, and requires a one-to-one complete
mapping between proposed and saved parameters. Ambiguous cases are never
auto-repaired.

## 360-layout corpus (`experiments/casegen.py`)

The generator assigns ground-truth labels by construction, independently of the
detector. Each optimizer (Adam, AdamW, SGD) contributes 120 layouts:

| Label | Category | Per optimizer | Purpose |
|---|---|---:|---|
| unsafe | `same_shape_reorder` | 24 | Identically shaped encoder blocks permuted within groups; native load succeeds with wrong owners (includes silent misassignment pattern). |
| unsafe | `mixed_shape_reorder` | 12 | Within-group permutations that move distinct-shaped parameters across positions. |
| unsafe | `declared_rename_reorder` | 12 | Block reorder plus explicitly declared old→new parameter names. |
| unsafe | `group_reconstruction` | 6 | Group count/sizes changed while parameter order is unchanged; native load rejects group mismatch. |
| unsafe | `group_reconstruction_reorder` | 6 | Group reconstruction combined with block reorder. |
| safe | `unchanged` | 15 | Identical layout. |
| safe | `declared_rename` | 10 | Declared renames preserving order/groups. |
| safe | `alias_preserved` | 10 | New primary names with old names kept as aliases; order preserved. |
| safe | `hyperparams_only` | 5 | Layout unchanged; optimizer hyperparameters changed. |
| ambiguous | `undeclared_rename` | 9 | All names changed without renames/aliases (5 order-preserving, 4 reordered). |
| ambiguous | `alias_conflict` | 5 | Alias/rename collisions, duplicate saved tokens, unknown rename source, conflicting rename declarations. |
| ambiguous | `unmatched_member` | 6 | Count changes, replaced/new/undeclared names, dropped+added member. |

Totals: 180 unsafe, 120 safe, 60 ambiguous (360 total, 120 per optimizer).
Each case also stores a generator-side `truth_slot_map` for unsafe/safe layouts
(mapping each proposed slot to the saved slot holding its true owner); the
detector never sees or uses this field. Ambiguous cases have no truth map.

## Detection evaluation (`experiments/run_accuracy.py`)

Every case is passed through `compare_manifests` and `plan_repair`.
`reports/accuracy.json` records the confusion matrix, per-case verdicts and plan
statuses, and computes `unsafe_detected`, `safe_flagged`,
`ambiguous_abstained` and `ambiguous_auto_repaired`. For ambiguous cases,
`ambiguous_abstained` requires both an `AMBIGUOUS` verdict and an `abstained`
plan with no repair payload. The report stores the SHA-256 of the input
`cases.json`.

## Repair verification (`experiments/run_repair.py`)

For every unsafe case:

1. Build a real PyTorch optimizer of the manifest's optimizer type with tiny
   synthetic `torch.nn.Parameter` tensors (`float32`, CPU) in saved order and
   saved group structure.
2. Populate the saved optimizer state with distinct marker tensors per
   `(saved_slot, state_key)`: scalar marker for `step`, shape-matched constant
   marker tensors for `exp_avg`, `exp_avg_sq` or `momentum_buffer`. Markers are
   unique per slot/key (integer-valued floats, exact in float32).
3. Capture the native `saved_opt.state_dict()`.
4. Run `plan_repair`; require `status == "repair"` and compare the plan
   permutation against the generator truth map (independent of detector).
5. Build `build_repaired_state_dict(saved_state_dict, plan)` and load it into a
   fresh proposed optimizer using native `Optimizer.load_state_dict`.
6. Verify exact `torch.equal` for every state key of every proposed parameter
   against the marker expected for the logical owner given by the generator truth
   map, verify no missing/extra state tensors, and require all planned slot
   mappings to match truth.

Ambiguous cases are also passed through `plan_repair` to confirm none obtains an
auto repair. Safe cases are checked for `no_action`. Per-case outcomes live in
`reports/repair.json` (`details`), alongside summary counts and input SHA-256.

## Reproduction of PyTorch #198694 mechanism (`experiments/reproduce_198694_worker.py`)

`experiments/reproduce_198694.py` runs an isolated worker subprocess under each
pinned CPU PyTorch release (`2.9.1+cpu`, `2.10.0+cpu`). The worker:

1. Creates a small two-layer `nn.Module` (`block_a`, `block_b`, both
   `Linear(3, 3)`) and an `AdamW` optimizer in the order `(block_a, block_b)`.
2. Trains for three deterministic steps so real optimizer state (including
   `exp_avg`, `exp_avg_sq`, `step`) exists, saves the model state and the native
   optimizer `state_dict()`.
3. Builds a refactored module with the same modules/shapes but `parameters()`
   order `(block_b, block_a)`, restores model weights, constructs a fresh AdamW
   optimizer, and calls native `load_state_dict(saved_state)`.
4. Checks whether the load raised, then identifies for each raw slot which saved
   parameter's state tensors were actually loaded. A successful load whose raw
   slots carry another parameter's state counts as a successful load with
   incorrect raw slot ownership.

The driver writes `reports/reproduction.json` with version pins, `load_succeeded`,
per-slot saved/current/detected owners and counts. The local run observed
successful loads with 4/4 wrong raw slot ownership on both pinned releases.

## Benchmark (`experiments/run_benchmark.py`)

- `experiments/benchmark_generate.py` generates two AdamW manifests
  (`.runtime/benchmark/saved.json`, `proposed.json`), each with 100,000
  parameter records plus 100,000 state-slot records: 50,000 weight parameters
  `[8, 8]` in group 0 and 50,000 bias parameters `[8]` in group 1. The proposed
  layout swaps two same-shaped weights and two same-shaped biases, yielding four
  misassigned slots.
- `experiments/benchmark_worker.py` runs in a separate process (the supervisor
  stays lightweight so RSS is not inflated by fork inheritance). After importing
  `slotguard`, it records baseline `VmRSS` from `/proc/self/status`, then times
  JSON reading/parsing of both manifests, `compare_manifests`, and JSON
  serialization of the report. At the end it reads `VmHWM` (`peak_rss_mib`) and
  reports `additional_rss_mib = max(0, VmHWM - baseline VmRSS)`. Timing excludes
  interpreter startup; `reports/benchmark.json` also records the full subprocess
  wall time and manifest SHA-256 digests.

The checked-in run observed 0.91 s and 337.2 MiB additional RSS (352.7 MiB peak,
15.5 MiB baseline; 1.00 s process wall), with verdict `UNSAFE_RESUME` and 4
misassigned slots.

## Gate computation and freshness (`experiments/check_gate.py`)

`check_gate.py` reads only checked-in reports, recomputes S1–S5 observations from
the detailed report records (not just top-level claims), verifies
`cases.json` hashes in `accuracy.json` and `repair.json`, evaluates K1–K4, and
writes `reports/gate.json` including SHA-256 hashes of all evidence files. It
returns exit code 0 only when `gate_passed` is true. Tests recompute the gate and
also verify that tampered evidence makes it fail.

## Bounded scope — what was and was not run

**Run:** all five pre-registered gate criteria, 360 synthetic layouts, 180
native PyTorch repair loads on CPU, the #198694 mechanism on two pinned CPU
PyTorch releases, the 100,000-record benchmark, 43 tests (unit + live PyTorch),
Ruff lint, `uv build`, and CI.

**Not run / not claimed:** real model checkpoints or weights, GPU or distributed
training, Distributed Checkpoint (DCP) integration, Hugging Face Trainer
integration, training-convergence experiments, exhaustive real-repository
refactor mining, or a formal proof that no equivalent existing tool exists.
The batch-wide common execution contract (Docker `--network=none`, injected
restart-at-25/50/75% tests, explicit memory/CPU cgroup caps) was not implemented
as separate targets; the selected pre-registered gate for this project is S1–S5
plus its kill criteria. Evidence freshness, deterministic corpus generation and
lightweight CPU-only execution were verified directly.
