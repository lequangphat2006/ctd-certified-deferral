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

## v3 exploratory results (A-014; no Eval-pool contact)
* `lsppi_sim/` coverage simulation of the LS-PPI certificate (scripts/p09a).
* `p09/` GoEmotions 10 seeds, LS-PPI vs IW at U=1000 and U=2590 (pool 2590). Negative/neutral result: no meaningful gain on K=7.
* `p10/` LoRA-rank bridge on UIT-VSFC logits: `bridge_*.json`, `rank_equivalence.txt/json`, `positive_control_r8.*`, `iw_vs_lsppi_xlmr_r8.*`.
All of these are post-hoc / exploratory (see AMENDMENTS A-014).
* `p11/` two-tier guarantees on GoEmotions (A-015 draft): `tiers_goemotions*.json`, `summary_standard.txt`, `summary_pac0.1.txt`.

## v4 (PhishVN, exploratory, A-016 draft)
| Folder | Produced by | Contains | Final rows |
|---|---|---|---|
| `p12_phishvn/partition_audit.json` | `scripts/p12_phishvn_prepare.py` | counts per role, leakage check, roles.csv sha256 (no URL text) | not touched |
| `p13_phishvn/` (`tiers_*.json`, `strata_*.json`, `diagnostics_*.json`, `summary_dev.txt`) | `scripts/p13_phishvn_tiers.py --bronze` | Tier S/E, baselines, strata, KS diagnostics on **dev** rows | closed |
| `p14_phishvn/` | `scripts/p14_phishvn_final.py` | appears only after the one-time opening (`EVAL_LOG.json`) | opened once |
Splits: `splits/phishvn/roles.csv` + `SHA256`. They change whenever the adapter code or the config changes: rerun p12 and compare the hash before any commit.

