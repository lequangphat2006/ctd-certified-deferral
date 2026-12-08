# Phase 0 pre-registration (synthetic demo)

Phase 0 is a cheap, synthetic gate that decides whether the project's core machinery works **before** any
GPU hours or real data are spent. The criteria below are the `CRITERIA` dictionary in
`src/ctd/phase0.py`; they were fixed before the first run and were not edited afterwards.

## Setting

Gaussian-mixture worlds with calibrated posteriors and pure label shift. K=7 (stand-in for GoEmotions-7 / HAM10000)
and K=77 (stand-in for Banking77 with a sparse U-pool of 1,000). Split sizes follow `configs/ctd_config_v2.0.yaml`.
Cells: cost matrix (C0, C1, C2) x shift shape (random, tail_boost) x TVD x r* rule. Replicates: 100 per K=7 cell,
40 per K=77 cell. delta = 0.10 (delta_s = 0.04, delta_m = 0.02, delta_eps = 0.04). Primary budget uses adaptive kappa.

## Hypotheses and pass criteria

| ID | Hypothesis | Pass criterion (fixed in advance) |
|---|---|---|
| S | Implementation sanity (S1 loss bounds, S2 TVD generator, S3 order/selection independent of D_cert, S4 unbiased Z with true w) | All four pass |
| H1 | Budget lemma: R_true <= E_src[Z] + B*beta + kappa*eps | 0 violations in 200,000 random algebraic draws; <= 0.5% (tolerance 0.003) in simulation |
| H2 | Empirical-Bernstein bound covers the mean | For every (n, tau*B, distribution), miscoverage <= 0.04 with Clopper-Pearson upper bound <= 0.04 |
| H3 | End-to-end validity | Violation rate among certified runs <= 0.10 in every cell: PASS if the CP 95% upper bound <= 0.10, INCONCLUSIVE if only the point estimate is, FAIL otherwise |
| H4 | Adaptive kappa is useful | NC_adapt <= NC_half + 0.02 in every cell, and kappa helps (NC drops >= 0.10 or defer rate drops >= 5% relative) in >= 1/3 of cells; H3 still holds for `adapt` |
| H5 | Feasibility gate (per K, cells at TVD 0.2) | Fraction of certifiable cells (certified in >= 50% of replicates, dropped cells excluded): >= 2/3 GO; 1/3 to 2/3 NARROW; < 1/3 NO-GO |

## What was NOT pre-registered (exploratory, added after seeing results)

- Coverage of eps_hat (assumption A3), the cluster-bootstrap change (A-004), and the K=77 bottleneck analysis.
- The finer scaling study over K and the cost-effect diagnostic (`src/ctd/scaling.py`).
- Median R_true / r* (how conservative certificates are).

These are reported with that label everywhere. Any decision that depends on them goes through AMENDMENTS.md.

## Outcome

See `results/phase0/PHASE0_REPORT.md` and `docs/PHASE0_FINDINGS.md`.
