# Phase 0 findings

Everything here comes from **synthetic** data (Gaussian mixture, calibrated posterior, pure label shift).
It supports go/no-go decisions about the method; it does not say anything yet about real classifiers.
Raw evidence: `results/phase0/` (see `results/README.md` for provenance and how to reproduce).

## 1. Verdicts against the pre-registered criteria

| Item | Verdict | Evidence |
|---|---|---|
| S1-S4 unit checks | PASS | `results/phase0/sanity.json` |
| H1 budget lemma | PASS | 0 / 200,000 algebraic violations; 0 / 1,124 certified runs in simulation |
| H2 EB coverage | PASS | worst miscoverage 0.0003 (limit 0.04) |
| H3 validity | PASS, some cells inconclusive | 14 cells PASS, 5 inconclusive (few certified runs), 0 FAIL |
| H4 adaptive kappa | PASS | helps in 17 of 48 cells, worse in none |
| H5, K=7, r* = 2.0x R_oracle | NARROW | 2 of 6 cells certifiable |
| H5, K=7, fallback r* (gamma = 0.5) | GO | 5 of 6 cells certifiable |
| H5, K=77 (either r* rule) | NO-GO | 0 of 6 cells certifiable |

## 2. What the numbers mean

1. **The B/2 factor of the first design makes certification nearly impossible; adaptive kappa fixes it at small K.**
   With `half` (B/2) the not-certifiable (NC) rate is close to 100% in most K=7 cells.
2. **The 1.5x / 2.0x R_oracle rule for r* is often infeasible.** R_oracle is small, so r* falls below the
   concentration width (for example C2: R_oracle about 0.02, r* about 0.04). The fallback rule
   r* = R_oracle + gamma (c_d - R_oracle) is feasible at K=7. The primary rule must be locked at P0.7 on D_grid.
3. **No violations were observed**, and certificates are loose: median R_true / r* = 0.53 (max 0.75) at K=7.
   "The guarantee holds" and "the guarantee is tight" are different claims; the paper should report both.
4. **Assumption A3 (eps_hat >= true eps with probability >= 0.96) is not automatically true.**
   Coverage of eps_hat over replicates, K=7: row bootstrap about 0.76 (200 replicates), cluster bootstrap about 0.96
   (0.965 in the dedicated study, 0.957 in the main cells). K=77: row 0.00, cluster 0.57-0.65.
   The cluster bootstrap (A-004) is therefore required. Zero violations is mostly explained by other conservative
   layers, not by A3 holding, so the formal guarantee stays conditional on A3.
5. **K=77 is structurally not certifiable with Certificate A at U-pool = 1,000.** The median eps_hat is 0.403, so
   (B/2) eps_hat = 0.222 exceeds the median r* (0.106 to 0.127) in every one of the 480 replicates. Oracle weights
   certify in 201 of 240 gamma-rule runs, so the bottleneck is shift estimation, not the EB bound or the fixed-sequence logic.
   The quota cap, the tau grid, WSR, the bootstrap size and c_d cannot touch this term.

## 3. How the feasible region changes with K and cost (exploratory)

NC rate of the `adapt` certificate (TVD 0.2, random shape, gamma = 0.5 rule; 25 replicates per point, so about +-0.1;
fixed sizes D_w 2000 / D_grid 2000 / D_cert 3000 / U-pool 1000; `results/phase0/scaling.json`):

| K | C1 | C0 | C2 | median eps_hat (C1) |
|---|---|---|---|---|
| 7 | 0.04 | | | 0.162 |
| 10 | 0.20 | | | 0.187 |
| 14 | 0.16 | 0.84 | 0.04 | 0.204 |
| 16 | 0.28 | | | 0.216 |
| 20 | 0.48 | 1.00 | 0.04 | 0.234 |
| 24 | 0.72 | | | 0.250 |
| 28 | 1.00 | 1.00 | 0.64 | 0.268 |
| 50 | 1.00 | | | 0.336 |
| 77 | 1.00 | | | 0.402 |

Oracle-weight NC is at most 0.04 at every point and no violation occurred anywhere. Reading:

- Feasibility degrades **gradually** with K and depends on the cost matrix; it is not a single threshold in K.
  We make no claim about a K threshold for real data. GoEmotions-28 and 20NG are the real tests (P0.7, NC rate only).
- At intermediate K the budget is consumed by kappa_hat * eps_hat plus the EB width (C0, K=14: (B/2) eps_hat
  is still below r* but NC is 0.84), at large K by eps_hat alone.

### Why is C2 easier than C0? (tested, mechanism from an external review rejected)

An external reviewer proposed that the asymmetric cost makes the policy defer more, which lowers the variance of Z.
We measured it (K=14, oracle weights, certified runs only; `results/phase0/cost_effect.json`):

| Cost | NC (adapt) | median r* | median E[Z] | slack r* - E[Z] (diff. of medians) | sd(Z) | EB excess | true defer rate |
|---|---|---|---|---|---|---|---|
| C0 | 0.925 | 0.134 | 0.095 | 0.039 | 0.283 | 0.025 | 0.0004 |
| C1 | 0.075 | 0.122 | 0.052 | 0.069 | 0.118 | 0.016 | 0.005 |
| C2 | 0.025 | 0.108 | 0.027 | 0.081 | 0.063 | 0.013 | 0.022 |

The true defer rate is tiny under every cost matrix, so "defers more" is not the mechanism. What differs is the slack
r* - E[Z]: with Lbar = L / max(L) and a fixed c_d = 0.2, ordinary errors under C2 cost only 1/10, so the achievable
weighted risk is small relative to a target anchored on c_d. This is a consequence of the normalisation, which means
**comparisons across cost matrices at equal c_d are not like-for-like**. The paper should either rescale c_d with the
cost scale or present results within each cost matrix. (One K, 40 replicates, one setting: indicative only.)

## 4. Limits of this evidence

Synthetic data with calibrated posteriors and pure label shift; reduced grid (tau in {3, 10}, lambda in {0, 0.5, 1});
bootstrap size 100 (official 500); 40 replicates per K=77 cell; the 3x quota cap of C-06 is not applied; violations
are observable only when a certificate is issued; the diagnostics in items 3-5 and the scaling study were added after
seeing results.

## 5. Decisions this supports

- Proceed with **K=7 datasets as the core** (GoEmotions-7, HAM10000), using adaptive kappa and the cluster bootstrap.
- Treat **Banking77 (K=77) as a negative-result / secondary dataset**; do not spend compute to rescue it with
  Certificate A. Class grouping is possible but changes the problem (see AMENDMENTS.md, planned A-008).
- Predict GoEmotions-28 and 20NG in the intermediate regime and test the prediction on real logits using NC rate only.
- Lock the primary r* rule and the eps_hat multiplier m on real D_grid before opening the Eval-pool (A-006, A-007).
