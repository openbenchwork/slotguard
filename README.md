# SlotGuard

[![CI](https://github.com/openbenchwork/slotguard/actions/workflows/ci.yml/badge.svg)](https://github.com/openbenchwork/slotguard/actions/workflows/ci.yml)

**Metadata-only preflight detection and verified repair of PyTorch optimizer-state
misassignment after model refactoring.**

A model refactor can reorder identically shaped parameters, rebuild optimizer
parameter groups, or reorganize modules. Model weights may load correctly while
saved optimizer state (`exp_avg`, `exp_avg_sq`, momentum buffers, step counters)
attaches to the wrong parameters. PyTorch's native
`Optimizer.load_state_dict()` zips saved and current flattened parameter lists by
position without checking parameter identity, so training can resume without an
exception while silently optimizing with another parameter's state.

SlotGuard compares **metadata-only manifests** (names, aliases, shapes, dtypes,
parameter-group membership, optimizer-state layout) before training resumes. It
reports whether a layout is `UNSAFE_RESUME`, `SAFE`, or `AMBIGUOUS`, and emits a
verified slot permutation or an explicit abstention. It never reads model
weights in the `inspect`, `compare`, or `plan` CLI paths.

## Snapshot (pre-registered gate passed)

Canonical observed values live in [`reports/gate.json`](reports/gate.json);
criteria were registered in [`GATE.md`](GATE.md) before implementation.

| Criterion | Threshold | Observed |
|---|---|---|
| S1 reproduce PyTorch #198694 mechanism | 2 pinned CPU PyTorch releases, 2 successful loads with incorrect raw slot ownership | 2/2 releases (`2.9.1+cpu`, `2.10.0+cpu`), 4/4 slots misassigned per release, both loads succeeded |
| S2 layout corpus | 360 layouts across Adam/AdamW/SGD: exactly 180 unsafe, 120 safe, 60 ambiguous | 360 total (120 per optimizer): 180 unsafe, 120 safe, 60 ambiguous |
| S3 detection accuracy | `unsafe_detected=180`, `safe_flagged=0`, `ambiguous_abstained=60` | `180 / 0 / 60` |
| S4 verified repair | >=120 unambiguous repairs with exact synthetic slot-to-owner equality after native `load_state_dict` | 180/180 plans verified; 180/180 exact equality; 0 misassigned slots |
| S5 large manifests | 100,000 parameter records <=10 s and <=512 MiB additional RSS | 0.91 s, 337.2 MiB additional RSS (~352.7 MiB peak, 15.5 MiB baseline) |
| Kill criteria K1–K4 | none triggered | none triggered; `gate_passed=true` |

Benchmark and timing values vary slightly per run; see
[`reports/gate.json`](reports/gate.json) for the checked-in evidence. The
benchmark compares two manifests with 100,000 parameter records each (AdamW,
two groups, four swapped same-shaped slots) using CPU only.

## Quick start

Requirements: Python >=3.10 (project pins 3.12 via `.python-version`) and
[`uv`](https://docs.astral.sh/uv/). The metadata-only CLI uses only the Python
standard library; PyTorch `2.9.1+cpu` is a development/live-test dependency
(declared as an optional `torch` extra and dev group).

```bash
uv sync
uv run pytest              # 43 tests (unit + live PyTorch tests)
uv run ruff check .
make gate                  # regenerate all reports and reports/gate.json
```

Try the CLI on the checked-in swapped-layer example:

```bash
uv run slotguard inspect examples/swap/saved.json
uv run slotguard compare examples/swap/saved.json examples/swap/proposed.json
uv run slotguard plan examples/swap/saved.json examples/swap/proposed.json --json-out /tmp/plan.json
```

Example diagnostic:

```text
UNSAFE RESUME
AdamW group 0, slot 0

Saved owner     encoder.layer1.weight
Proposed owner  encoder.layer2.weight
Shape           identical
Affected state  exp_avg, exp_avg_sq, step

Verified permutation available.
```

## CLI

| Command | Purpose |
|---|---|
| `slotguard inspect MANIFEST [--json] [--json-out PATH]` | Summarize optimizer type, groups, shapes, dtypes, aliases, state slots. |
| `slotguard compare SAVED PROPOSED [--rename OLD=NEW ...] [--json] [--json-out PATH] [--fail-on never\|unsafe\|ambiguous\|any]` | Classify the proposed layout and list misassigned slots, shape blockers, group blockers, or ambiguity reasons. `--fail-on` exits with code 2 on a matching verdict. |
| `slotguard plan SAVED PROPOSED [--rename OLD=NEW ...] [--json-out PATH]` | Print a JSON plan: `repair` with a verified permutation and rebuilt parameter groups, `no_action` for safe layouts, or `abstained` for ambiguous/unrepairable layouts. Ambiguous plans never contain a slot map or permutation. |

`--rename OLD=NEW` declares that saved parameter `OLD` is the same logical
parameter as proposed `NEW` (repeatable). Renames and aliases can also be
declared inside manifests via the top-level `renames` mapping or per-parameter
`aliases`. Undeclared renames are intentionally reported as `AMBIGUOUS`.

Human-readable `compare` uses exit code 0 unless `--fail-on` matches; malformed
manifests exit 1 with an error on stderr.

## Python API

### Metadata-only comparison and planning (no PyTorch import)

```python
from slotguard import compare_manifests, plan_repair, load_manifest

saved = load_manifest("examples/swap/saved.json")
proposed = load_manifest("examples/swap/proposed.json")
report = compare_manifests(saved, proposed)
plan = plan_repair(saved, proposed)
assert report["verdict"] == "UNSAFE_RESUME"
assert plan["status"] == "repair"
assert sorted(plan["permutation"]) == list(range(len(proposed["parameters"])))
```

### Capturing manifests and applying a plan with PyTorch

```python
import torch
from slotguard import build_repaired_state_dict, plan_repair
from slotguard.torch_api import apply_plan, capture_manifest

saved_manifest = capture_manifest(model, optimizer)  # after loading checkpoint
# ... refactor model / rebuild optimizer ...
proposed_manifest = capture_manifest(refactored_model, new_optimizer)
plan = plan_repair(saved_manifest, proposed_manifest, renames={"old.name": "new.name"})

if plan["status"] == "repair":
    apply_plan(new_optimizer, saved_optimizer_state_dict, plan)
elif plan["status"] == "abstained":
    raise RuntimeError(f"SlotGuard abstained: {plan['reasons']}")
```

`build_repaired_state_dict(saved_state_dict, plan)` is pure Python and rewrites
native optimizer state keys and parameter groups without mutating the input;
`slotguard.torch_api.apply_plan` loads the result through native
`optimizer.load_state_dict(...)`. Hyperparameter policy: when saved and proposed
group structure is compatible, the plan keeps saved group hyperparameters (the
native load semantics); when groups are rebuilt, it uses proposed hyperparameters
for the rebuilt groups.

## Manifest format (schema v1)

Manifests are JSON objects containing no tensors or weights:

- `schema_version`: `1`.
- `optimizer`: `{"type": "Adam" | "AdamW" | "SGD" | ..., "state_keys": [...]}`.
- `groups`: ordered optimizer parameter groups with `param_indices` (partitioning
  `0..N-1` in flattened optimizer order) and JSON-compatible `hyperparameters`.
- `parameters`: ordered records `{index, name, aliases, shape, dtype, numel, group, requires_grad, state_keys}`.
- `state_slots` (optional): saved slot layout `{slot, param_index, param_name, state_keys, state_initialized}`;
  slot indices match flattened parameter order.
- `renames` (optional): `{saved_name: proposed_name}` declarations.

See [`docs/methodology.md`](docs/methodology.md) for definitions, experiment
design and verification details, and [`reports/findings.md`](reports/findings.md)
for the experiment narrative.

## Prior art and limitations

**Prior art (verified during implementation):**

- [PyTorch issue #198694](https://github.com/pytorch/pytorch/issues/198694),
  opened 2026-09-25, is open and titled "`Optimizer.load_state_dict` ignores the
  saved `param_names`, so a model whose same-shape parameters were reordered
  silently gets the wrong optimizer state". SlotGuard locally reproduces the
  described mechanism on pinned CPU PyTorch `2.9.1+cpu` and `2.10.0+cpu`.
- [PyTorch issue #1489](https://github.com/pytorch/pytorch/issues/1489),
  opened 2017-05-05, is open and titled "Optimizer should track parameter names
  and not id".
- PyTorch optimizer documentation describes positional parameter IDs, optional
  `param_names` in state dicts, and custom load-state-dict hooks as the existing
  extension points. Distributed Checkpoint (DCP) supports canonical names.
- [TrainParity](https://pypi.org/project/trainparity/0.1.0/) ("Explicit
  differential tests for PyTorch training semantics") is adjacent work that
  compares uninterrupted and resumed training executions; SlotGuard instead
  works from metadata alone and does not require a runnable training project.

**Honest novelty caveat:** this is a bounded implementation and search, not a
proof that no equivalent mature metadata-only checkpoint-migration checker
exists. Native PyTorch support for name-based optimizer loading could absorb part
of SlotGuard's scope. Issue #198694 was cited by the proposal and verified via
the GitHub API; SlotGuard does not claim upstream maintainer endorsement or an
upstream fix.

**Limitations:**

- Renamed parameters require declared renames or aliases; undeclared renames,
  conflicting aliases/renames, unmatched members, count mismatches, or optimizer
  type changes produce `AMBIGUOUS` and are never auto-repaired.
- Unknown/new parameter identities are not guessed by shape or order.
- Matched parameters whose shapes differ are reported unsafe but not auto-repaired.
- Fully exercised on Adam, AdamW and momentum SGD, CPU, single-process synthetic
  layouts. Generic metadata comparison may work for other optimizers, but group
  rebuild and repair verification were only tested for those three.
- Metadata-only: does not read real checkpoint files, model weights, DCP stores,
  or GPU tensors, and does not verify training convergence. Validation uses tiny
  synthetic tensors and marker values under ignored `.runtime/`.
- The 360-layout corpus is synthetic and generator-labelled; it tests the
  declared refactor patterns, not arbitrary real-world repositories.
- No upstream PR/issue was filed. Distribution/PyPI publication is post-release.
