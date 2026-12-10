# CTD v3 — LS-PPI certificate (EXPLORATORY redesign, A-014)

Status: post-hoc redesign made AFTER the v2 protocol returned NC on every cell (A-011). Everything here is labelled
exploratory until it is (i) recorded as A-014, (ii) frozen, and (iii) confirmed on data not used to design it.
The Eval-pool is NOT used by any script in this document.

## 1. Why a redesign
The IW-EB certificate pays three costs: importance-weight variance (tau-clipping bias beta_tau), the A3 term kappa*eps_hat
(about 0.1 at U=1000, larger than most r* margins), and an empirical-Bernstein width on a heavy-tailed weighted loss.
Result (10 GoEmotions seeds, U=1000): 0/600 certified; even the oracle without eps fails under shift.

## 2. Key identity (exact)
Label shift: Q(x,y)=Q(y)P(x|y). Class-conditional risks R_k(theta)=E_P[l_theta(x,y)|y=k] do not depend on the target prior, so
R_Q(theta)=sum_k pi_k R_k(theta). For ANY fixed h_theta(x) in [0,B]:

    R_Q(theta) = E_Q[h_theta(x)]  +  sum_k pi_k * Delta_k(theta),   Delta_k = E_P[ l_theta(x,k) - h_theta(x) | y=k ].

Proof. E_Q[h] = sum_k pi_k E_P[h | y=k] (label shift) and R_Q = sum_k pi_k E_P[l(x,k)|y=k]; subtract. QED
(tested in tests/test_lsppi.py::test_identity_exact_in_population).

Choice h_theta(x)=sum_y p~(y|x) l_theta(x,y): the model's own expected loss under the prior-corrected posterior.
If the model is calibrated under Q, Delta_k = 0 and the certificate collapses to the unlabeled estimate of E_Q[h].

## 3. Certificate
For a fixed theta (after conditioning on U_A, D_w, D_grid):
* T1 = B * WSR-UCB of E_Q[h/B] from the unlabeled sample U_B, level delta_u.
* UCB_k = 2B * WSR-UCB of (l(x,k)-h(x)+B)/(2B) on D_cert rows of class k, minus B, level delta_c/K.
* T2 = max over {pi in simplex : ||pi - pi_hat||_1 <= eps_hat} of sum_k pi_k UCB_k (exact greedy, `sup_l1_ball`).
* UB(theta) = T1 + T2.

Theorem (conditional validity). Assume A3: ||pi_Q - pi_hat||_1 <= eps_hat, where pi_hat, eps_hat are functions of U_A only.
Conditional on (U_A, D_w, D_grid), U_B ~ Q iid, and the D_cert rows of each class are iid P(x|y=k) given the class counts. Then for each fixed theta,
P( R_Q(theta) > UB(theta) ) <= delta_u + delta_c (union of T1 and the K class events; T2 is monotone in the UCBs, and
pi_Q is in the ball by A3, so sum_k pi_Q,k Delta_k <= T2 whenever all UCB_k hold).
The betting bound (Waudby-Smith and Ramdas) is valid via Ville's inequality for predictable bets lambda_t in [0, c/(1-m)].

Fixed-sequence selection (Learn-then-Test; Pareto Testing). The candidate set (tau, lambda, alpha) is ordered by the Pareto frontier of
(D_grid plug-in risk, D_grid deferral rate), from safest to most aggressive, using only D_grid and U_A. Walk the sequence and certify
while UB < r*; stop at the first failure. The certified prefix has total error <= delta_u + delta_c (no multiplicity correction because the order
is independent of the testing data). Default budget: delta_u=0.03, delta_c=0.03, plus delta_eps=0.04 for A3 (same total 0.10 as v2).

What is proved vs assumed vs empirical
* proved: the identity, the conditional validity above, the exactness of the L1-ball supremum.
* assumed: label shift (A1), A3 coverage of eps_hat (A3, calibrated by p07c; not proved), iid sampling of U_B and D_cert.
* empirical: coverage in simulation (scripts/p09a_lsppi_simulation.py), tightness on real logits (p09, p10).

## 4. Differences to existing work (to be verified by the author, see docs/LITERATURE_CHECK.md, status PENDING)
* Prediction-powered inference (Angelopoulos et al. 2023) and its risk-control version (Einbinder et al. 2024) are iid; label shift is listed as future work there.
* Conformal under label shift (Podkopaev and Ramdas 2021) gives coverage, not three-way cost-sensitive risk with a shift-estimation region.
* Our contribution candidates: (i) the label-shift rectified identity with class-wise rectifiers and an L1-ball over the ESTIMATED prior;
  (ii) Pareto fixed-sequence certification of a three-way (auto/shortlist/defer) policy; (iii) the rank-invariance audit below. Novelty is NOT established until the literature check is done.

## 5. Limits found so far (honest)
* GoEmotions K=7 with accuracy about 0.69: the rectifier T2 is dominated by within-class label noise at small n_k and by the eps/2 x range(Delta) term;
  at U=1000 almost nothing certifies (see results/p09). More labeled D_cert (stratified, not proportional) is the main lever.
* On VSFC (K=3, accuracy about 0.94) the certificate is tight enough to certify risks around 0.04-0.06 (see results/p10).
* A3 coverage was 0.884 at m=1, 0.96 at m=1.107 (p07c), with a weak cell at TVD 0.4.

## 6. Bridge to the MJCS LoRA-rank audit
Question: two LoRA ranks that are *accuracy-equivalent* (TOST, margin 0.01) — are they *decision-equivalent*, i.e. is the certified
risk floor min_ub (or the certified deferral rate at a fixed r*) also equivalent? Protocol copied from the MJCS study:
paired seeds, bootstrap over seeds, TOST with pre-declared margins, Holm across ranks (scripts/p10_lora_rank_bridge.py, p10b_rank_equivalence.py).
Caveats: seeds 200-215 (XLM-R) and 300-315 (PhoBERT) reused from the audit; r* grid was chosen after a 2-file pilot (post-hoc); the VSFC target shift is simulated
(label shift imposed by resampling the test split), not natural.

## 7. Two-tier reframe (A-015, EXPLORATORY)
Who provides which guarantee:

| Tier | Claim | Data it needs | Needs prior estimate / A3? |
|---|---|---|---|
| S safety | P(y in C(x) | y=k) >= 1-beta_k; hence P(auto wrong | y=k) <= beta_k | source labels (D_cal) | no |
| E efficiency | UCB of target workload E_Q[cost(x)] | unlabeled target sample U | no |
| C aggregate | UCB of R_Q(theta) (LS-PPI, section 3) | source labels + U | yes (A3) |

Why Tier S transfers: under label shift P(x|y) is the same in source and target, and the set C(x) is a function of x only, so the class-conditional event
{y in C(x)} has the same probability in both. The split-conformal order-statistic argument gives >= 1-beta_k for exchangeable class-k calibration scores (exact, marginal over the calibration draw).
An auto action is a singleton set; it is wrong only if y is outside the set, so auto-error <= miscoverage.
Tier E: the action depends on x only, so the target workload is an ordinary mean over U; a betting bound (wsr_upper) applies without labels or A3.
Calibration-conditional variant: `mondrian_thresholds_pac` (Beta order-statistic argument, per-class delta).
Limits: marginal-over-calibration guarantee (use the PAC variant for calibration-conditional); rare classes need enough labeled rows; independence of D_cal from model training is assumed
(true by construction of the splits); the label-shift assumption itself is not tested here.
