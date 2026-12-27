# Gate — slotguard (pre-registered, copied from `proposals/batch-06-selected.md`)

Source: `proposals/batch-06-selected.md`, section `### slotguard` (batch-06, Codex #1).
Recorded before building. Criteria are not weakened. No criterion depends on
maintainers, upstream PRs/issues, stars, downloads, external users, or
third-party adoption; distribution/adoption is post-release only and is not
part of this gate.

## Success criteria

- **S1**: reproduce PyTorch #198694 mechanism on 2 pinned CPU PyTorch releases (2 successful loads with incorrect raw slot ownership).
  - Automated check: `make reproduce-198694` → `reports/reproduction.json` contains two successful loads with incorrect raw slot ownership, one per pinned CPU PyTorch release (`2.9.1+cpu`, `2.10.0+cpu`).
- **S2**: 360 layouts across 3 optimizers: exactly 180 unsafe, 120 safe, 60 ambiguous.
  - Automated check: `make layouts` → `reports/cases.json` contains exactly 360 generated layouts across Adam, AdamW and SGD with `unsafe=180`, `safe=120`, `ambiguous=60` (labels assigned by the layout generator, independently of the detector).
- **S3**: unsafe_detected=180, safe_flagged=0, ambiguous_abstained=60.
  - Automated check: `make accuracy` → `reports/accuracy.json` reports `unsafe_detected=180`, `safe_flagged=0`, `ambiguous_abstained=60` over the 360 layouts from `reports/cases.json`.
- **S4**: >=120 unambiguous repairs with exact synthetic slot-to-owner equality after native load_state_dict.
  - Automated check: `make repair` → `reports/repair.json` reports at least 120 unambiguous repairs, each applied to a proposed optimizer through native `torch.optim.Optimizer.load_state_dict` and verified for exact slot-to-owner equality on synthetic state tensors.
- **S5**: 100,000-parameter-record benchmark <=10 s and <=512 MiB additional RSS.
  - Automated check: `make benchmark` → `reports/benchmark.json` compares 100,000 parameter records in `<=10.0` seconds and `<=512.0` MiB additional RSS.

## Kill criteria

- **K1**: pinned reproduction fails.
- **K2**: any ambiguous case auto-repaired.
- **K3**: any repair misassigns a slot.
- **K4**: thresholds missed.

## Automated gate check

```bash
uv run python experiments/check_gate.py
```

Reads the checked-in reports under `reports/` produced by real executions of the
`experiments/` scripts and writes `reports/gate.json` with per-criterion
observed values, kill criteria, `all_success_passed`, `kill_triggered` and
`gate_passed`. All observed values come from real runs; none are hardcoded.

Regenerate all evidence deterministically with `make gate` (runs the four
experiment scripts and `experiments/check_gate.py`). Tiny synthetic tensors and
temporary environments live only under ignored `.runtime/`.

## Post-release (not gate criteria)

Distribution, adoption, PyPI publication, GitHub Action recipes, maintainer
response and public repo visibility are post-release only and do not affect
`gate_passed`.
