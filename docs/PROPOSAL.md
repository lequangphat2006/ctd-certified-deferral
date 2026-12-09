# Research proposal: Certified Three-Way Deferral under Estimated Label Shift (CTD)

> Status note 2026-12-09: all real-data results obtained before this date are void (leaky splits, mismatched logits; see AMENDMENTS.md A-006). Statements below about real data are plans, not findings.

Status: v2.0 draft, revised after Phase 0 (synthetic gate). Eval-pool not opened.
Companion documents: `SPEC.md` (frozen protocol), `PHASE0_PREREG.md`, `PHASE0_FINDINGS.md`, `../AMENDMENTS.md`.

## 1. Summary

A text or image classifier is deployed where the label distribution has shifted and is only known through a small
unlabeled sample. The system may **Auto**-label, offer a **Shortlist** to a human, or **Defer** entirely; each mode has
a cost, and errors on high-risk classes cost more. We ask: *when can the deployment risk of such a policy be certified
with finite-sample guarantees under an estimated label shift, and what does the guarantee cost?*

We propose CTD: a cost-sensitive three-way policy with a certification procedure whose failure probability is split
across three explicit sources (sampling error of the risk estimate, uncertainty about the loss range, and error of the
estimated shift). The empirical focus is a **feasibility analysis**: where certification is possible (number of
classes, size of the unlabeled sample, cost structure, risk target), where it is not, and which term is the bottleneck.

## 2. Motivation and gap

- Selective prediction, learning-to-defer and conformal methods give guarantees on coverage or selective risk, but
  mostly under i.i.d. data; weighted conformal methods handle label shift but control coverage, not the cost of a
  three-way human-AI workflow.
- Learn-then-Test (LTT) and conformal risk control give risk guarantees for general losses; they need labeled
  calibration data from the *deployment* distribution or exact importance weights.
- Estimated weights (BBSE, MLLS) introduce an error that is rarely propagated into a finite-sample risk certificate
  for a *decision policy* with human costs.

Gap: a certificate for a three-way, cost-sensitive policy that propagates weight-estimation error explicitly and reports
honestly when no certificate is possible (NC).

Related work to position against (citations written from memory; **verify authors, years and theorem numbers at P0.8**):
Chow (reject option); Geifman and El-Yaniv (selective guaranteed risk); Mozannar and Sontag, Verma and Nalisnick
(learning to defer); Angelopoulos et al. (Learn-then-Test, conformal risk control); Bates et al. (RCPS);
Tibshirani et al. (weighted conformal); Podkopaev and Ramdas (conformal under label shift); Lipton et al. (BBSE);
Alexandari et al. and Garg et al. (calibrated EM / MLLS); Azizzadenesheli et al. (RLLS); Maurer and Pontil
(empirical Bernstein); Waudby-Smith and Ramdas (betting bounds); Weissman et al. (L1 deviation of empirical distributions).
Also search 2025-2026 literature for an overlapping paper before locking the preregistration.

## 3. Setting and assumptions

- K classes; source distribution P_src (labeled data D_w, D_grid, D_cert, all i.i.d.); target prior pi_t unknown; unlabeled
  target sample U drawn from a finite pool. **A1** pure label shift: p(x|y) is unchanged. **A2** weights normalised
  under P_src. **A3** the bootstrap estimate eps_hat bounds the L1 error of the estimated target prior with probability
  >= 1 - delta_eps (the only assumption not proved; Certificate B removes it for small K). **A4** D_cert is independent of
  everything used to build the policy, the order and eps_hat.
- Human model: Auto cost Lbar(y, yhat); Shortlist cost c_s + [1{y not in C} + eps_s 1{y in C}] Lbar(y, yhat_s);
  Defer cost c_d + eps_d Lbar_h(y). Primary: c_d = 0.2, c_s = 0.1, eps = 0. The human is a parametric cost model, not a real person.

## 4. Method

1. Calibrate the classifier on D_w; estimate weights w_hat with MLLS (BBSE as control); estimate eps_hat by a **cluster
   bootstrap** over the original U-pool (resample distinct pool members, keep multiplicities).
2. Posterior p~(y|x) proportional to p_hat(y|x) * w_hat_tau(y) with clipped weights w_hat_tau = min(w_hat, tau).
3. Score s_lambda(x, y') = (1 - p~(y'|x)) / g(y') + lambda R(y'|x), with g(y') = 1 + max_z Lbar(y', z) and
   R(y'|x) = sum_y p~(y|x) Lbar(y, y'). Candidate set C_q(x) = {y' : s <= q}; |C| = 1 is Auto, 2..k_max is Shortlist,
   otherwise Defer. Policy parameters theta = (tau, lambda, k_max, q).
4. Select (tau, lambda, k_max) and the order of q-values on D_grid; certify on D_cert with a fixed sequence at
   budget r'_j = r* - B beta_tau - kappa_hat_j * eps_hat (times the calibrated multiplier m), using an
   empirical-Bernstein (or betting) upper bound on the weighted loss Z = w_hat_tau(y) * loss.
5. Return the certified theta with the lowest defer rate, or NC.

## 5. Theory (to be written up; proofs sketched in `SPEC.md`)

- **Lemma 1/2 (budget decomposition).** R_true(theta) <= E_src[Z(theta)] + B beta_tau + kappa_theta eps with
  kappa_theta = (max_y m_theta(y) - min_y m_theta(y)) / 2 <= B/2. The kappa factor is what makes certification possible
  at small K (Phase 0: H4).
- **Theorem 1.** Under A1-A4, a fixed-sequence certificate has failure probability <= delta_s + delta_m + delta_eps = 0.10.
- **Proposition 2 (feasibility).** theta is certifiable only if the slack r* - B beta - kappa eps - E[Z] exceeds the EB width,
  which gives required sample sizes for D_cert and U. This yields a **feasibility map** in (K, n_U, n_cert, cost, r*).
- **Certificate B (reference).** A finite-sample set-based certificate through the confusion matrix and L1 deviation bounds,
  solved by a linear program; no bootstrap. Expected to be loose; used to measure the price of full rigour at K <= 20.

## 6. Research questions

| ID | Question | Evidence plan |
|---|---|---|
| RQ1 | Does the guarantee hold with estimated weights? | Synthetic validity study (independent trials, Clopper-Pearson) + per-seed violation rate on real logits |
| RQ2 | At the same certified risk target, does CTD defer less than the best certified baseline? | E2, Wilcoxon exact over >= 8 seeds, comparator chosen on D_grid |
| RQ3 | Are high-risk classes missed less often? | E3 under C1, C2 |
| RQ4 | What does the guarantee cost and where does it fail? | NC rate, feasibility map, scaling in K and cost, Certificate A vs B |

Results are reported even when negative (high NC, violations, natural-shift failures).

## 7. Phase 0 evidence so far (synthetic; see `PHASE0_FINDINGS.md`)

- Budget lemma, EB coverage and unit checks pass; no violation among certified runs; certificates are loose (median R_true / r* = 0.53).
- Adaptive kappa is necessary: with the B/2 factor almost nothing certifies at K=7.
- The cluster bootstrap is necessary: the row bootstrap under-covers eps (0.76 at K=7).
- K=7: feasible with the fallback r* rule (5 of 6 cells), borderline with r* = 2.0x R_oracle (2 of 6).
- K=77 with a 1,000-example pool: structurally not certifiable (the eps term alone exceeds r* in 480 of 480 replicates).
- Feasibility degrades gradually with K and depends on the cost matrix; a normalisation effect, not defer behaviour,
  explains why C2 is easier than C0 at equal c_d.

**What we may claim now:** the method is implemented, internally consistent and conservative on synthetic data; K=7 is a
credible core regime. **What we may not claim:** anything about real classifiers, a universal K threshold, or tightness.

## 8. Experimental design

| Dataset | K | Role | Notes |
|---|---|---|---|
| GoEmotions (single label), K=7 Ekman | 7 | Primary | high-risk H = anger, disgust, fear, sadness |
| HAM10000 -> BCN20000 (ISIC 2019) | 7 | Primary, out of domain | lesion-grouped splits; (a) semi-synthetic label shift, (b) natural site shift as a stress test of A1; H = mel, bcc, akiec; check licence |
| 20 Newsgroups (bydate) | 20 | Secondary | hierarchy cost C_hier; natural shift S2; intermediate regime |
| GoEmotions K=28 | 28 | Secondary | prediction: mostly NC at U = 1,000; test with NC rate only |
| Banking77 | 77 | Secondary, negative-result | sparse U-pool; grouping variant only if A-010 is recorded |
| CIFAR-100 | 100 | Optional | hierarchical cost; proxy H |

Models: DeBERTa-v3-base (10 seeds), RoBERTa-base (5, raise to 10 where Wilcoxon needs it), ViT-B/16 (8 seeds for HAM,
5 for CIFAR-100). Cost matrices C0, C1 (rho 3), C2 (rho 10); hierarchical for 20NG and CIFAR-100. Shifts: S0, S1 (TVD
0.2 and 0.4, random / tail_boost, n_target 1,000), S2 (natural), S4 (HAM natural site shift); sensitivity S3 (noise), TVD 0.1/0.3, n_target 200/3,000.

Baselines (naive, certified, oracle-w variants): MSP two-regime, LAC, RAPS, weighted CP, Mondrian CP, Bayes plug-in
three-way with prior correction, cost-sensitive LAC, **LTT with weights**, CRC with weights, SGR, L2D on logits.
RCPS is excluded because the loss is not monotone in the parameter.

Endpoints: E1 violation rate (per model seed, bootstrap over seeds, never pooled replicates); E2 defer rate at the same
certified r*; E3 high-risk miss rate; Holm within each dataset and model family. Ablations A1-A10 (score, structure,
shift handling, tau, estimator, bound, eps_hat, human parameters, calibration, kappa).

## 9. Work plan and gates

| Stage | Content | Gate |
|---|---|---|
| Phase 0 (synthetic) | done; see findings | K=7 GO (fallback rule), K=77 NO-GO |
| P0.1-P0.2 | data manifests, split ids, near-duplicate groups, label checks, licences | all H names exist; no duplicate group across sets |
| P0.3-P0.5 | GPU timing, one-seed training, core library and tests | tests green; certification time measured |
| P0.6c | large synthetic validity study (K in {7, 20, 77}, >= 5,000 independent trials per cell, covariate-shift stress) | violation <= delta at gamma = 0 |
| P0.7 | feasibility on real logits, **NC rate only, Eval-pool untouched**; calibrate the eps_hat multiplier and lock the r* rule (A-007, A-008) | per-dataset GO / NARROW / NO-GO |
| P0.8 | literature check, preregistration, git tag v2.0 | tag exists before the Eval-pool is touched |
| Phases 1-4 | training, certification matrix, ablations, writing | as in `SPEC.md` |

Indicative timeline: 16 weeks. Scope packages: **Core** (GoEmotions-7, HAM10000, 20NG; DeBERTa 10 seeds, ViT 8 seeds;
Certificate A; six baselines incl. LTT), **Full** (+ Banking77, GoEmotions-28, RoBERTa, remaining baselines,
Certificate B, A1-A10), **Stretch** (+ CIFAR-100, ModernBERT, a small human pilot to estimate c_d and eps_d, which needs ethics review).

## 10. Risks

| Risk | Mitigation |
|---|---|
| High NC on real logits | feasibility map, fallback r* rule, WSR bound, honest reframing as a feasibility analysis |
| eps_hat under-covers on real logits | multiplier m calibrated on D_grid real logits, report raw and calibrated results, Certificate B at small K |
| Pure label shift fails in practice (HAM natural shift) | report as a stress test, never as validation |
| Scope too large | three scope packages; Core stands alone |
| Overlap with 2025-2026 literature | literature check at P0.8, reposition if needed |
| Medical data, licences, ethics | verify licences, use public data only, state that nothing here is a clinical tool |

## 11. Venues (decide after the gates, not before)

If Core is feasible on at least two datasets, the validity study holds and CTD beats LTT with weights: a top ML venue
or JMLR is plausible but not assured. If the guarantee is valid but feasibility is limited: TMLR, AISTATS or UAI with the
feasibility map as the main contribution. If text results are strong and the medical set shows clear limits: an NLP venue
or an applied ML-for-health journal. No outcome is guaranteed.

## 12. Ethics, data and reproducibility

Public datasets only; check each licence (HAM10000 / ISIC terms are non-commercial). The human is a cost model. Release code,
configuration, logits, split ids, the amendment log and the Phase 0 evidence. Every number in the paper should trace to a file
in `results/` and a commit.
