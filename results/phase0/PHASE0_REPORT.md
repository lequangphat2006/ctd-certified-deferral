# CTD Phase 0 - hypothesis-testing report (synthetic demo)

Synthetic data (Gaussian mixture, calibrated posterior, pure label shift). K=7: 100 replicates per cell; K=77: 40 replicates per cell. Pass/fail criteria were fixed in `CRITERIA` before the first run. delta_s=0.04, delta_m=0.02, delta_eps=0.04; bootstrap size 100 (official runs: 500). The eps_hat procedure is the cluster bootstrap (amendment A-004).

## 1. Verdicts

| Hypothesis | Verdict | Notes |
| --- | --- | --- |
| S1-S4 unit checks | PASS | order/selection independent of D_cert; Z unbiased with true w |
| H1 budget lemma | PASS | algebra: 0 violations in 200000 draws; simulation: 0 violations in 1124 certified runs |
| H2 EB coverage | PASS | worst miscoverage 0.0003, worst CP 95% upper bound 0.0007 (limit 0.04) |
| H3 end-to-end validity | PASS (some cells inconclusive) | 14 cells PASS, 5 inconclusive (few certified runs), 0 FAIL |
| H4 adaptive kappa helps | PASS | helps in 17 of 48 cells, worse in 0 |
| H5 feasibility: K=7, r* = 2.0x R_oracle | NARROW | 2 of 6 cells certifiable (adapt) |
| H5 feasibility: K=7, fallback r* (gamma=0.5) | GO | 5 of 6 cells certifiable (adapt) |
| H5 feasibility: K=77, r* = 2.0x R_oracle | NO-GO | 0 of 6 cells certifiable (adapt) |
| H5 feasibility: K=77, fallback r* (gamma=0.5) | NO-GO | 0 of 6 cells certifiable (adapt) |

**Proposed decision.** K=7 -> **NARROW** under r* = 2.0x R_oracle and **GO** under the gamma=0.5 fallback rule (Certificate A with adaptive kappa). K=77 -> **NO-GO**; treat Banking77 as a secondary dataset with a negative result, or use class grouping / Certificate B.

Note: the K=7 gate with r* = 2.0x is borderline; which r* rule is primary must be locked at P0.7 on D_grid.

## 2. Key findings

1. **The B/2 factor kills certification.** With `half` (B/2 * eps_hat) the NC rate is close to 100% in most cells; `adapt` (adaptive kappa) brings it down at K=7. This is empirical support for Lemma 2.
2. **r* = 1.5x / 2.0x R_oracle is often infeasible** because R_oracle is small (e.g. C2: ~0.02 so r* ~ 0.04, below the EB width). The fallback r* = R_oracle + 0.5 (c_d - R_oracle) is feasible at K=7.
3. **No violations among certified runs** (K=7). Median R_true / r* = 0.53 (max 0.75): the guarantee holds but is loose.
4. **Coverage of eps_hat (exploratory, added after seeing results).** Fraction of replicates with eps_hat >= true eps (assumption A3 needs >= 0.96) under the cluster bootstrap: K=7: 0.957; K=77: 0.571. Before A-004 (row bootstrap) the separate `epscov` run gave about 0.76 (K=7) and 0.00 (K=77).
5. **K=77 is not certifiable with Certificate A** although the oracle weights certify in many cells: the shift-estimation term (not the EB width) is the bottleneck. (B/2)*eps_hat >= r* in every K=77 replicate.

## 3. Limitations

- Synthetic data, calibrated posteriors, pure label shift: **not a substitute** for P0.7 on real logits.
- Reduced grid (tau in {3, 10}, lambda in {0, 0.5, 1}, 40 q-points), bootstrap size 100, 40 replicates per K=77 cell.
- K=77: U is sampled with replacement from a 1,000-example pool; the 3x per-class quota cap (C-06) is NOT applied here.
- Violations are only observed when a certificate is issued.
- Diagnostics in finding 3-4 were added after seeing the results and are exploratory.

## 4. Next steps

1. Record the Phase 0 outcome in AMENDMENTS.md (A-004, A-005).
2. P0.1/P0.2 on real data; P0.4 train one seed; rerun the feasibility check (NC rate only, no Eval-pool) on real logits.
3. For large K, study class grouping or Certificate B before investing in Banking77.
