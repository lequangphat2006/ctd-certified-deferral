# Results provenance

`phase0/` and `phase0_pre_A004/` are the synthetic Phase 0 record (unchanged; they reproduce bit-for-bit, `run.ps1 verify` / `make verify`).
Seeds derive from `MASTER_SEED = 20261204`. Checksums: `cd results && sha256sum -c MANIFEST.sha256` (Linux) or `Get-FileHash` on Windows.

All real-data results of the earlier pipeline were deleted (A-006). The folders below appear only after you run the corresponding step:

| Folder | Produced by | Eval-pool |
|---|---|---|
| `p07/` (json, csv, RUN_INFO.json) | `scripts/p07_feasibility.py` | not used |
| `p07b_pool_sweep/` | `scripts/p07b_pool_sweep.py` (sensitivity, A-009) | not used |
| `freeze/FREEZE.json` | `scripts/p08_freeze.py --confirm` | not used |
| `phase2/`, `eval_pool_log.json` | `scripts/p2_baseline_comparison.py --open-eval-pool` | opened, logged |

Synthetic smoke-test output goes to `smoke/` (git-ignored) and must never be reported.

## Pilot folders (A-011)
`pilot_seed0/` and `pilot_phase2_seed0_EXPLORATORY/` hold one-seed outputs. They are not results. Official outputs: `p07/` (10 seeds), `p07c/`, `p07b_pool_sweep/` (sensitivity only), `phase2/` (once, after a valid freeze).
