# CTD specification v2.0 (consolidated)

Machine-readable counterpart: `configs/ctd_config_v2.0.yaml`. Change log: `AMENDMENTS.md`.
When this document and the YAML disagree, resolve the disagreement and record it. Notation: x input, y true class,
y' candidate class, K classes, Lbar = L / max(L) in [0, 1], B = 1 + c_s.

## 1. Governance

Three tiers (details in `AMENDMENTS.md`): Tier 0 hard (datasets, splits, seeds, H and L, loss, primary human model,
delta, endpoints, baselines, theta-selection rule, statistics, eps_hat procedure, r* rule); Tier 1 soft (training
hyper-parameters, grid density, bootstrap size, replicates, calibration choice, tau grid); Tier 2 free. The Eval-pool is
opened at most once, after the preregistration tag. Any decision informed by the Eval-pool makes later analyses exploratory.

## 2. Data and splits

Splits are stratified by class and by near-duplicate group (char TF-IDF cosine >= 0.95, connected components,
StratifiedGroupKFold). Each model is trained once per seed; the held-out source part is re-split R times on stored logits.
Sets: Train, Train_val (early stopping only), D_w (calibration and weights), D_grid (policy selection and ordering),
D_cert (certification only), U-pool (unlabeled target, sampled with replacement with a per-class cap of 3x the pool
count), Eval-pool (true risk, Phase 2 only). All sets are pairwise disjoint and no duplicate group straddles two sets
(U-pool and Eval-pool both come from the official test set and are checked separately). `w_hat` never uses D_cert.

| Dataset | K | Train / Train_val | D_w / D_grid / D_cert | U-pool / Eval-pool |
|---|---|---|---|---|
| Banking77 | 77 | 5,500 / 500 | 1,000 / 1,000 / 2,003 | 1,000 / 2,080 |
| GoEmotions single-label (K=7 Ekman; K=28 secondary) | 7, 28 | rest of train+val after D_*, 8% of it as Train_val | 2,000 / 2,000 / 3,000 (official train+validation) | U 1,000 / Eval 2,000 (+ U_ext about 1,590) from the official test only |
| 20 Newsgroups (bydate, no headers/footers/quotes) | 20 | 7,700 / 800 | 800 / 800 / 1,214 | 2,500 / 5,032 |
| HAM10000 -> BCN20000 | 7 | about 6,000 / 500 (lesion-grouped) | about 800 / 800 / 1,900 | U 1,000 / rest of BCN20000 (confirm at P0.1b) |
| CIFAR-100 (optional) | 100 | 38,000 / 2,000 | 2,500 / 2,500 / 5,000 | 2,000 / 8,000 |

**Provenance rule (A-006).** Source sets (Train, Train_val, D_w, D_grid, D_cert) come only from the official train (+ validation) data; U-pool, Eval-pool
and U_ext come only from the official test data. Near-duplicate groups are computed over all examples jointly and are never cut between sets; source
members of a group that also occurs in the test data are removed. `scripts/p02b_verify_splits.py` must pass before any training. U_ext is used only by the
P0.7b sensitivity sweep.

## 3. Models and training

DeBERTa-v3-base (10 seeds), RoBERTa-base (5 seeds, 10 if needed for inference), ModernBERT-base (optional), ViT-B/16
(8 seeds HAM10000, 5 CIFAR-100). Batch 32, warm-up 0.1, weight decay 0.01, linear schedule, fp16 AMP (fall back to fp32 on NaN),
checkpoint by Train_val NLL with patience 2; learning-rate probe {1e-5, 2e-5, 3e-5} on one seed by Train_val NLL.
Saved per run: logits and labels and ids and group ids for the source hold-out and the target pool (format in `DATA_FORMAT.md`); Eval-pool logits go to a separate file that P0.7 never opens. GoEmotions-7 uses the class order anger, disgust, fear, sadness, joy, surprise, neutral (H = first four). The export refuses to write logits below an accuracy floor (Banking77 0.90).

## 4. Calibration and shift estimation

1. Calibrate on D_w: temperature scaling or BCTS (L2 1e-2 on bias), chosen by 5-fold NLL on D_w.
2. `w_hat` = MLLS (EM) on the calibrated probabilities and U, normalised so that sum_y P_cal(y) w_hat(y) = 1. BBSE is a control.
3. `eps_hat` = the (1 - delta_eps) percentile of ||P*_test - P_test||_1 over B bootstrap draws. **Cluster bootstrap**
   (A-004): resample D_w rows and resample the distinct U-pool members with their multiplicities, rerun MLLS.
   B = 500 officially (Phase 0 used 100). The row bootstrap under-covers because U contains duplicated pool members.
4. **Multiplier** m = max(1, q_0.96(eps_true / eps_hat_cluster)), calibrated per K on semi-synthetic resampling of the
   real D_grid logits across the whole scenario grid and locked before official runs (planned A-006). Report results with raw and with
   calibrated eps_hat. Coverage with m is empirical, not a theorem.

## 5. Policy and losses

- Clipped weights w_tau = min(w_hat, tau); posterior p~(y|x) proportional to p_hat(y|x) w_tau(y).
- Score s_lambda(x, y') = (1 - p~(y'|x)) / g(y') + lambda R(y'|x); g(y') = 1 + c(y'), c(y') = max_z Lbar(y', z)
  (cost of missing class y'); R(y'|x) = sum_y p~(y|x) Lbar(y, y').
- C_q(x) = {y' : s_lambda(x, y') <= q}. Auto if |C| = 1, Shortlist if 2 <= |C| <= k_max, Defer otherwise (including |C| = 0).
- Loss: Auto Lbar(y, yhat); Shortlist c_s + [1{y not in C} + eps_s 1{y in C}] Lbar(y, yhat_s) with yhat_s = argmax_{y' in C} p~;
  Defer c_d + eps_d Lbar_h(y), Lbar_h(y) = mean over y' != y of Lbar(y, y'). All losses lie in [0, B].
- Primary human model c_d = 0.2, c_s = 0.1, eps_s = eps_d = 0; sensitivity c_d in {0.1, 0.3}, c_s = c_d/4, eps_s = 0.1, eps_d = 0.05.
  c_d is never tuned per dataset.
- Grid: lambda in {0, 0.25, 0.5, 1, 2}; k_max in {3, 5, 10} (K=7: {2, 3, 4}); q: 40 points from the weighted (1 - alpha)-quantile of
  s_lambda(x_i, y_i) on D_grid, alpha geometric in [0.01, 0.5], weights w_tau(y_i); tau in {2, 3, 5, 10, 20}.

## 6. Cost matrices (locked)

C0: 0/1. C1 (rho = 3) and C2 (rho = 10): ordinary error 1; y in H predicted outside H costs rho; y not in H predicted in H costs 0.5; then
divide by the maximum. 20NG and CIFAR-100: C_hier (same parent 0.25, different parent 1) and C2_hier (rho = 10 on H). High-risk sets are listed in the YAML.
Because Lbar = L / max(L) and c_d is fixed, ordinary errors are cheap under C2: do not compare absolute risks across cost matrices.

## 7. Certification

Z_i(theta) = w_tau(y_i) * loss_i(theta) in [0, tau B]. beta_tau = sum_y P_cal(y) (w_hat(y) - tau)_+.

**Lemma 1 (budget).** With sum_y P_src(y) w_hat(y) = sum_y P_src(y) w(y) = 1, m_theta(y) = E[loss | y] in [0, B], eps = ||P_src w_hat - pi_t||_1:
R_true(theta) <= E_src[Z(theta)] + B beta_tau + kappa_theta eps with kappa_theta = (max_y m_theta(y) - min_y m_theta(y)) / 2 <= B/2.
*Proof.* Write w = w_tau + (w_hat - w_tau) + (w - w_hat). The first term gives E_src[Z]. The second is sum_y P_src (w_hat - tau)_+ m <= B beta_tau.
For the third let a_y = P_src(y) (w - w_hat)(y); sum_y a_y = 0, so sum_y a_y m(y) = sum_y a_y (m(y) - c) for any c; with c the mid-range of m,
|m(y) - c| <= kappa, and sum_y |a_y| = eps. QED. (Checked numerically in Phase 0: 0 violations in 200,000 draws.)

**kappa_hat.** From D_cert class-conditional means m_hat_y and Hoeffding half-widths h_y = B sqrt(ln(2K / delta_m) / (2 n_y)) (h_y = B if n_y = 0):
kappa_hat = min(B/2, (max_y (m_hat_y + h_y) - min_y (m_hat_y - h_y)) / 2). Valid with probability >= 1 - delta_m. With about 26 samples per class
(K=77) it saturates at B/2.

**Empirical Bernstein (Maurer-Pontil, one-sided).** U_hat = mean(Z) + sqrt(2 V_n ln(2/delta_s) / n) + 7 tau B ln(2/delta_s) / (3 (n - 1)), V_n the unbiased sample variance.
Alternative: a betting bound; the one with the lower NC rate on D_grid is used (ties to EB). Hoeffding is an ablation.

**Theorem 1.** Assume A1 (pure label shift), A2 (normalisation), A3 (eps_hat >= eps with probability >= 1 - delta_eps), A4 (D_cert i.i.d., independent of D_w, D_grid, U).
For a sequence theta_1..theta_M fixed before looking at D_cert, with thresholds r'_j = r* - B beta_tau - kappa_hat_j eps_hat (times m) and stopping at the first failure
(U_hat_j > r'_j), the probability that some certified theta_j has R_true(theta_j) > r* is <= delta_s + delta_m + delta_eps = delta = 0.10.
*Sketch.* Let j* be the first index with R_true > r*; later indices can only be certified after j*. If the EB bound, kappa_hat and eps_hat all hold for theta_j*,
Lemma 1 gives R_true(theta_j*) <= U_hat + B beta + kappa_hat eps_hat <= r*, a contradiction. Union bound. Thresholds depending on D_cert through kappa_hat do not
matter because the events are defined per fixed theta_j.

**Proposition 2 (feasibility).** theta is certifiable only if Delta = r* - B beta - kappa eps - E[Z] > 0 and sqrt(2 sigma^2 L / n) + 7 tau B L / (3 (n - 1)) <= Delta,
L = ln(2/delta_s). Roughly n >= 2 sigma^2 L / Delta^2 when the variance term dominates. Since eps scales roughly like the L1 error of a K-class
estimate, n_U must grow with K; the Phase 0 scaling study (`results/phase0/scaling.json`) shows the NC rate rising with K and depending on the cost matrix.

**Procedure.**

```
input: logits, D_w, D_grid, D_cert, U_pool, Lbar, delta_s, delta_m, delta_eps, r*
 1  p_hat <- calibrate(D_w);  w_hat, P_cal <- MLLS(p_hat, D_w, U);  eps_hat <- m * cluster_bootstrap(D_w, U_pool_original, B=500)
 2  for tau in T:  beta_tau <- sum P_cal (w_hat - tau)_+
 3    for lambda in Lambda, k_max in Kmax:
 4      p_tilde <- normalise(p_hat * min(w_hat, tau));  s <- score(p_tilde, lambda)
 5      Theta <- grid_q(D_grid, s, 40);  order <- sort(Theta by weighted D_grid risk ascending)        # C-01
 6      certify on D_grid with the same procedure (kappa_hat from D_grid) -> defer_rate(tau, lambda, k_max)
 7  (tau*, lambda*, k*) <- argmin defer_rate (ties: smaller lambda, then smaller tau)                   # D_grid only
 8  on D_cert: Z_i(theta) = w_tau*(y_i) * loss_i(theta);  kappa_hat_j, U_hat_j from D_cert
 9  certified <- []; for theta_j in order*: if U_hat_j <= r* - B beta - kappa_hat_j eps_hat then append else break
10  return theta_hat = argmin_{certified} defer_rate  |  NC
```

**Certificate B (reference, K <= 20).** With C_hat the source confusion matrix of hard predictions from D_w and mu_hat the predicted-label distribution on U, under pure label shift
mu_test = C pi. By Weissman's L1 inequality and ||(C_hat - C) pi||_1 <= max_j ||C_hat_j - C_j||_1, the set
Pi = { pi in simplex : ||C_hat pi - mu_hat||_1 <= eps_mu + eps_C } contains pi_t with probability >= 1 - delta_C - delta_mu (split 0.03 / 0.03).
With per-class upper bounds M_theta(y) for m_theta(y) on D_cert (delta_M = 0.04, union over classes), certify when max_{pi in Pi} sum_y pi(y) M_theta(y) <= r*.
A linear program; no weights, no clipping, no bootstrap. Expected to be loose, especially with rare classes.

**r* rule.** r* = k x R_oracle with k in {1.5, 2.0} (sensitivity 1.2), R_oracle the D_grid risk of the Bayes plug-in policy with the true w; cells with r* >= c_d are dropped.
If more than one third of cells are dropped, the fallback r* = R_oracle + gamma (c_d - R_oracle), gamma in {0.25, 0.5}, applies (always < c_d); decided on D_grid at P0.7 (planned A-008; the earlier lock is void, see A-006).

## 8. Baselines

Each baseline has `naive`, `certified` (same D_cert, weights, budget and grid) and `oracle_w` versions: MSP two-regime, LAC, RAPS, weighted CP without cost, Mondrian CP,
Bayes plug-in three-way with prior correction, cost-sensitive LAC, **LTT with weights** (closest competitor), conformal risk control with weights, SGR (selective guaranteed risk),
learning-to-defer on logits. RCPS is excluded (non-monotone loss). Internal controls: CTD with lambda = 0 and g = 1; with source posterior; with B/2 instead of kappa_hat.
The E2 comparator is the best certified baseline **selected on D_grid**.

## 9. Scenarios

S0 (TVD 0), S1 (TVD 0.2 and 0.4 x random / tail_boost, n_target 1,000), S2 (20NG natural shift), S4 (HAM10000 -> BCN20000 natural site shift: label plus covariate shift, a stress test).
Sensitivity: TVD 0.1 and 0.3, n_target 200 and 3,000, S3 noise (typos, word swaps), c_d 0.1 and 0.3, r* 1.2x. R = 100 re-splits (200 if CPU allows).
Target prior pi_t = (1 - eta) P_cal + eta nu; TV(pi_t, P_cal) = eta TV(nu, P_cal) exactly; max w <= 20.

## 10. Endpoints and statistics

Unit of analysis: model seed. **E1** per-seed violation rate among certified runs (R_true > r*), mean over seeds, bootstrap-over-seeds CI; never a pooled Clopper-Pearson over replicates.
Report three violation rules (point estimate, R_eval - 1.96 se, R_eval + 1.96 se) to expose Eval-noise. **E2** defer rate at fixed r* versus the best certified baseline (chosen on D_grid),
Wilcoxon exact signed-rank paired by seed (two-sided p is at least 2 / 2^n: n = 5 cannot reach 0.05; use n >= 8), Hodges-Lehmann effect, NC rule: primary uses pairs where both are
certified in at least half of the replicates, sensitivity imputes defer rate 1; always report NC rates. **E3** high-risk miss rate. Holm over {E1, E2, E3} within each dataset and model family.
Coverage of the guarantee is evidenced mainly by the synthetic validity study (K in {7, 20, 77}, n_U in {200, 1000, 3000}, n_cert in {1000, 2000, 3000}, >= 5,000 independent trials per cell, covariate-shift stress gamma in {0, 0.1, 0.3}).
Ablations A1 score, A2 structure, A3 shift handling, A4 tau, A5 estimator (MLLS, BBSE, RLLS/ridge), A6 bound (EB, WSR, Hoeffding), A7 eps_hat (0, bootstrap, with multiplier), A8 human parameters, A9 calibration, A10 kappa.

## 11. Phase protocol

| Step | Output | Pass when |
|---|---|---|
| P0.1 / P0.1b data checks, label names, GoEmotions single-label counts, per-class U-pool counts, near-duplicates (including U vs Eval), HAM/ISIC licences and lesion groups | `data_manifest.json` | all H names exist; no duplicate group across sets |
| P0.2 splits and ids | `splits/*/split_ids.json` | disjointness tests |
| P0.3 timing (GPU and CPU) | hours per run, seconds per certification | GPU total <= 40 h |
| P0.4 one-seed training on Banking77, GoEmotions-7, 20NG, HAM10000 | logits | sane accuracy (Banking77 >= 0.90) |
| P0.5 core library and unit tests | `src/ctd/*` | tests green |
| P0.6c large synthetic validity study | violation plots | violation <= delta at gamma = 0 |
| P0.7 feasibility on real logits: **NC rate, eps_hat, eps_star, no Eval-pool** (`p07_feasibility.py`; sweep `p07b` is sensitivity only) | certifiable-cell table, feasibility map | per-dataset GO >= 2/3, NARROW 1/3-2/3, NO-GO < 1/3 |
| P0.8 literature check (to be done and documented by the authors in `docs/LITERATURE_CHECK.md`), preregistration, `p08_freeze.py`, git tag v2.0 | `results/freeze/FREEZE.json` | freeze before any Eval-pool contact; Phase 2 script enforces it |
| Phase 1 training; Phase 2 certification matrix; Phase 3 ablations and statistics; Phase 4 writing and release | logits, `results/raw`, tables, paper | |

## 12. Required unit tests

Loss bounds; unbiased Z with true w; EB coverage Monte Carlo (n in {200, 500, 1000, 2000}, several tau B); TVD generator (error < 0.01, max w <= 20);
split disjointness including duplicate groups; order and (tau*, lambda*, k*) independent of D_cert; Lemma 1 numeric check; kappa_hat coverage; Certificate B LP feasibility and coverage;
LTT baseline against a reference implementation; lesion-group disjointness; synthetic end-to-end validity (P0.6c). Implemented so far: the first four and the order-invariance test (see `tests/`).

## 13. Limitations to state in the paper

Pure label shift is assumed; eps_hat is a bootstrap estimate (A3 is not proved for Certificate A) and its multiplier is empirical; certificates are loose; the human is a cost model; K = 77 with a small pool is not certifiable;
HAM10000 natural shift violates A1; ViT and text results use different cost scales (see section 6); LLMs are excluded because of compute constraints.
