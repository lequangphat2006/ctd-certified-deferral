# AMENDMENTS.md: change log of the CTD project

Every change to the frozen configuration must be recorded here **before** results are rerun.

## Quick rules

| Tier | Contents | When it may change |
|---|---|---|
| 0 | Datasets, splits, seeds, high-risk sets H and cost matrices, loss, primary human model, delta, endpoints, baselines, theta-selection rule, statistics, eps_hat procedure, r* rule | Only before the Eval-pool is opened; rerun everything downstream |
| 1 | Training hyper-parameters, grid density, bootstrap size, replicates R, TS/BCTS, tau grid | Chosen on Train_val or D_grid, never on the Eval-pool |
| 2 | Logging, plots, infrastructure | Free, as long as numbers do not change |

Bugs may always be fixed; rerun every affected result. If a decision relies on the Eval-pool, every later analysis is labelled *exploratory*.

## Template

```
### A-xxx  (YYYY-MM-DD)
- Tier: 0 | 1 | 2 | bugfix
- Change: <config key, old value -> new value>
- Reason: <why>
- Data used to decide: Train_val | D_grid | Eval-pool | synthetic Phase 0 | none
- Eval-pool opened: yes | no
- Steps to rerun: <list>
- Config version: v2.x, git tag: <tag>
- Result status: official | exploratory
```

## Log

### A-000  (2026-12-04)
- Tier: 0 (initialisation)
- Change: freeze configuration v1.0 (`ctd_config_v1.0.yaml`)
- Reason: reference starting point
- Data used to decide: none
- Eval-pool opened: no
- Steps to rerun: none
- Config version: v1.0, git tag: `v1.0` (to be created at P0.8)
- Result status: not applicable

### A-001  (2026-12-04)
- Tier: 0 (clarifications relative to proposal v2; codes C-01 to C-08)
- Change: C-01 fixed-sequence order by ascending D_grid risk; C-02 prior-corrected posterior in the score; C-03 add Train_val; C-04 main bound is empirical Bernstein; C-05 narrower main matrix; C-06 U sampled with replacement; C-07 lock Banking77 high-risk set H; C-08 report NC separately
- Reason: design bug found while writing the configuration (C-01) and clarification of v2 ambiguities
- Data used to decide: none (design argument)
- Eval-pool opened: no
- Steps to rerun: none (no results yet)
- Config version: v1.0
- Result status: not applicable

### A-002  (2026-12-04)
- Tier: 0 (D-01 to D-09), 1 (D-11), 2 (D-10)
- Change: score notation with candidate variable y' and explicit R(y'|x); Lemma 1 for the B/2 factor; pseudocode "select on D_grid, certify on D_cert"; E1 per model seed; NC rule for E2; eps_hat bootstrap from the original U-pool; human model (yhat_s, eps_s, Lbar_h) made explicit; add `cost_sensitive_lac`; P0.6b with estimated w and K=77; RLLS/ridge as ablation A5
- Reason: tighten statistics and notation after internal review; no result affected
- Data used to decide: none (design argument)
- Eval-pool opened: no
- Steps to rerun: none
- Config version: v1.1 (adopted into v2.0)
- Result status: not applicable

### A-003  (2026-12-04)
- Tier: 0 (all items except notes), 1 (ViT hyper-parameters)
- Change: delta split (delta_s 0.05->0.04, delta_eps 0.05->0.04, add delta_m = 0.02); B/2 -> adaptive kappa_hat (Lemma 2); add Certificate B (K <= 20); EB or WSR chosen on D_grid; add baselines `ltt_weighted`, `crc_weighted`, `sgr_selective`, `l2d_logits`; add datasets HAM10000->BCN20000 and CIFAR-100; add ViT-B/16; E1 Eval-noise margin; E2 comparator chosen on D_grid with minimum seeds for inference; fallback r* rule; P0.6c and P0.7b
- Reason: raise theoretical contribution, add closest competitors and out-of-domain evidence
- Data used to decide: none (design argument)
- Eval-pool opened: no
- Steps to rerun: none
- Config version: v2.0 (draft), git tag: `v2.0` (to be created at P0.8)
- Result status: not applicable

### A-004  (2026-12-07)
- Tier: 0 (eps_hat procedure), bugfix-level implementation detail
- Change: eps_hat bootstrap changes from a row bootstrap of D_w and U to a **cluster bootstrap** that resamples the distinct U-pool members and keeps their multiplicities (this is the intent of D-06). The row version is kept in the code (`--eps-method row`) for comparison.
- Reason: Phase 0 showed the row bootstrap under-covers the true epsilon (about 0.76 at K=7, 0.00 at K=77 on 200/60 synthetic replicates) because U contains duplicated pool members.
- Data used to decide: synthetic Phase 0
- Eval-pool opened: no
- Steps to rerun: all 48 Phase 0 cells (done: `results/phase0`); pre-A-004 results kept in `results/phase0_pre_A004`
- Config version: v2.0, git tag: not yet
- Result status: official (Phase 0 demo is synthetic and exploratory with respect to real data)
- Also recorded here: the fallback rule r* = R_oracle + gamma (c_d - R_oracle) was introduced as a *candidate*; it is not locked until P0.7 on real D_grid (see planned amendments).

### A-005  (2026-12-07)
- Tier: 0 (record of a negative result; no parameter changed)
- Change: none. Record the Phase 0 outcome for K=77 and the synthetic scaling study.
- Measured results (synthetic, cluster bootstrap, bootstrap size 100, c_d = 0.2, B = 1.1; 12 cells x 40 replicates = 480 replicates for K=77):
  - median R_oracle: C0 0.054, C1 0.034, C2 0.013 (all cells pooled: 0.034)
  - median r* (gamma = 0.5 rule): C0 0.127, C1 0.117, C2 0.106
  - median eps_hat = 0.403, so median (B/2) * eps_hat = 0.222
  - (B/2) * eps_hat >= r* in 480 of 480 replicates (240 of 240 under the gamma rule)
  - certificate A (`adapt`): NC = 1.0 in 12 of 12 cells (6 cells with r* = 2.0x R_oracle, 6 with the gamma rule)
  - oracle weights, gamma rule: certified in C0 41/80, C1 80/80, C2 80/80 runs; r* = 2.0x rule: C0 7/80, C1 0/80, C2 0/80
  - coverage P(eps_hat >= true eps) = 0.571 over the 480 replicates (assumption A3 needs >= 0.96); separate study with 60 replicates: 0.65, multiplier needed for 0.96 about 1.21
- Scaling study (synthetic, fixed sizes D_w 2000 / D_grid 2000 / D_cert 3000 / U-pool 1000, 25 replicates per point, bootstrap size 60, TVD 0.2, gamma rule; deterministic seeds; `results/phase0/scaling.json`):
  - C1, NC of `adapt`: K=7 0.04, 10 0.20, 14 0.16, 16 0.28, 20 0.48, 24 0.72, 28 1.00, 50 1.00, 77 1.00
  - C0: K=14 0.84, 20 1.00, 28 1.00. C2: K=14 0.04, 20 0.04, 28 0.64
  - oracle NC <= 0.04 at every point; no violations anywhere
  - Standard error per point is about 0.1; this is one setting on synthetic data: **no threshold in K is claimed for real data**.
- Interpretation recorded: the shift-estimation term (B/2) eps_hat (or kappa_hat eps_hat) is the bottleneck at large K; the EB width and the kappa term also matter at intermediate K (C0, K=14). Quota cap C-06, tau grid, WSR, bootstrap size and c_d changes cannot touch the dominant term at K=77, so no rerun was done to "rescue" K=77.
- A mechanism proposed in an external review ("C2 defers more, so the variance of Z is smaller") was tested (`results/phase0/cost_effect.json`) and **not supported**: the true defer rate of certified policies is tiny in every cost setting (C0 0.0004, C1 0.005, C2 0.022). The measured difference is the slack r* - E[Z] (C0 0.039, C1 0.069, C2 0.081 (differences of medians)), which comes from the normalisation Lbar = L / max(L) with a fixed c_d: ordinary errors are cheap under C2.
- Data used to decide: synthetic Phase 0 (no real data, Eval-pool not touched)
- Eval-pool opened: no
- Steps to rerun: none for K=77 (kept as a negative result)
- Config version: v2.0
- Result status: official for the synthetic record; exploratory for any claim about real data

### A-006  (2026-12-09)
- Tier: bugfix (retraction of every real-data result) + Tier 0 (split and export procedure)
- Findings (external review + code audit of the archive):
  1. **Train/test leak.** `get_goemotions` took `train_pool = texts[7000:]` and `test_pool = texts[-3000:]` from ONE concatenated list
     (train + validation + test), so the pool that supplied U-pool and Eval-pool lay inside the training pool. The archived
     `split_ids.json` had no `Train` key, so the overlap could not be measured on data; it is certain at code level.
  2. **Training/inference mismatch.** The training script used K = 28 raw labels, while the stored GoEmotions logits had K = 7: the stored logits
     were not produced by the code in the repository.
  3. **Banking77 logits were untrained** (accuracy 0.36, floor 0.90): the Banking77 "NO-GO" is uninterpretable.
  4. Near-duplicate groups could be cut between sets (slices taken in the middle of a fold).
  5. P0.7 and the baseline comparison read the Eval-pool (R_true), against the P0.7 protocol (NC rate only).
  6. `k_max = 5` was used for K = 7 (config: {2, 3, 4}; Phase 0 K7 world: 3). The Banking77 high-risk set was taken by position (`arange(8)`) instead of by label name.
- Claims withdrawn:
  - "10/10 seeds CERTIFIED under C2 at U = 5000" and "Proposition 2 validated" (the 5000-pool was a resample of 1000 rows; and the leak).
  - "Oracle certificate is a smoking gun that the algorithm is exact": at TVD = 0 the true weights are all 1, so the oracle certificate is the unweighted certificate and does not test shift handling. At TVD 0.2 / 0.4 the oracle also failed in most cells, so eps_hat is not the only bottleneck.
  - "argmax 0.102 vs r* 0.114, so no method can certify": argmax has no guarantee and is not a barrier; policies with defer / shortlist get close to the Bayes risk.
  - "U = 4000 will be CERTIFIED": unsupported. An eps probe on seed 0 suggested eps_hat would have to shrink about 2.8x at TVD 0 (C2) and that nothing certifies at TVD >= 0.2 even with eps = 0. Changing U after seeing NC is post-hoc and may only appear as a sensitivity analysis (A-009).
  - "P0.8 literature check done" (no verifiable search was performed; the cited papers are unverified) and "r* rule locked" (it rested on the retracted results). Both are open again.
  - The LTT-style comparison of the earlier version (C0 loss judged against a C2 budget) was not like-for-like.
- Change (all implemented in this archive):
  - `scripts/p02_make_splits.py`: source sets only from official train + validation, target sets (U_pool, Eval, U_ext) only from official test; groups computed jointly and never cut; source members of a group that also appears in the test data are removed; exact sizes; `verify_splits` runs automatically; `scripts/p02b_verify_splits.py` audits offline; split seed 20261209.
  - `scripts/train_and_export_logits.py`: K = 7 Ekman label space with fixed class order (H = first four), ids from the same function as the splits, config-v2.0 training recipe, accuracy health floor, Eval logits in a separate file, split hash in the metadata.
  - `scripts/p07_feasibility.py`: no Eval-pool; k_max by K; Banking77 H by name; reports eps_true, A3, oracle status with a `oracle_trivial` flag at TVD 0, **eps_star** (largest eps that still certifies, with eps_hat / eps_star), NC stage and budget split, all four r* rules, and the P0.7 gate per rule.
  - `scripts/p07b_pool_sweep.py` (sensitivity, distinct real rows only), `scripts/p08_freeze.py` (hash freeze), `scripts/p2_baseline_comparison.py` (renamed from `p08_baseline_comparison.py`; opens the Eval-pool only after a valid freeze, logs the opening).
  - Deleted: all real-data logits, splits, `results/p07_real_data`, `results/p08_baseline_comparison*`, `docs/P07_FINDINGS.md`, `docs/P0.8_AMENDMENTS.md`, the duplicate `docs/AMENDMENTS.md`.
  - Planned amendments renumbered (later A-007/A-008 were VOIDed by A-011 and became A-012/A-013), A-009 (pool sweep), A-010 (class grouping).
- Data used to decide: code audit and external review; no real result was used.
- Eval-pool opened: **yes in the retracted pipeline** (R_true / violation / baseline comparison were computed on its Eval ids; the new Eval-pool is built differently but is drawn from the same official test data, so partial overlap is likely). No threshold, rule or hyper-parameter was chosen on those numbers (r* is computed from D_grid), but any Phase 2 result must state this contact and is therefore labelled *exploratory with respect to Eval contact* unless the authors record a different decision here. The Eval-pool of the corrected pipeline itself has not been opened.
- Steps to rerun: P0.2 -> P0.2b -> P0.4 (1 seed, check accuracy) -> Phase 1 (10 seeds) -> P0.7 -> P0.7b -> A-007 / A-008 -> literature check -> P0.8 freeze -> Phase 2. Phase 0 synthetic results are unaffected (`make verify` / `run.ps1 verify` reproduce them bit-for-bit).
- Config version: v2.0 remains a *draft*; no tag `v2.0` until `p08_freeze.py --confirm` succeeds.
- Result status: every real-data result of the previous pipeline is void; Phase 0 synthetic record stays official.

## Planned amendments (not yet recorded; each needs its own `### A-xxx` entry before use)

- **A-012 (Tier 1; replaces the VOID A-007):** official bootstrap size 500 and the eps_hat multiplier m = max(1, q_0.96(eps_true / eps_hat_cluster)), calibrated **per K** on D_grid-based semi-synthetic resampling of real logits over the whole scenario grid (TVD x shape x cost); lock m before any official run. Phase 0 synthetic hint: m ~ 0.95 (so 1) at K=7 and ~ 1.2 at K=77 (60 replicates only).
- **A-013 (Tier 0; replaces the VOID A-008):** lock the primary r* rule (multipliers vs gamma fallback) from the P0.7 output on corrected logits, using D_grid only.
- **A-009 (sensitivity, post-hoc by definition):** pool-size sweep `p07b_pool_sweep.py` over distinct real target rows (1000 ... 2590). Reported as the feasibility curve of Proposition 2, never as the main result.
- **A-010 (Tier 0, only if class grouping is pursued):** grouping rule, K_g, and the level (group vs class) of policy, loss and w; Banking77 has no official hierarchy and no label descriptions. The rule must be independent of certification results.
- **P0.7 protocol note:** P0.7 reports NC / certifiable cells, eps_hat, eps_star and diagnostics only. It must not read the Eval-pool.

## To do at P0.1 / P0.2 (may generate new entries)

- [x] Banking77 high-risk label names exist (manifest of the earlier run: all 8 present)
- [x] GoEmotions single-label counts: train 36,308, validation 4,548, test 4,590 (manifest)
- [ ] Rerun P0.2 with the corrected procedure and record the printed set sizes and the number of source rows removed for crossing groups
- [ ] Near-duplicate distribution including source-vs-test overlap (printed by `p02_make_splits.py`)
- [ ] HAM10000 / ISIC 2019 (P0.1b): confirm class counts, remove HAM-origin images from the target, group by lesion_id, check the licence

### A-007 (2026-12-09)  [VOID: superseded by A-011; do not use]
- Tier: 1 (eps multiplier and bootstrap size)
- Change: Lock the eps_hat multiplier to m = 1.0. Set official bootstrap size to 500.
- Reason: In P0.7 (seed 0, U=1000), the cluster bootstrap already yielded eps_hat (0.219) larger than the true eps_true (0.107), achieving >100% coverage. Applying a multiplier > 1.0 would inflate the budget penalty artificially and worsen the NC rate without theoretical justification. The bootstrap is already conservative.
- Data used to decide: D_grid and D_cert (P0.7 diagnostics, not Eval-pool).
- Eval-pool opened: recorded as 'No' but WRONG (see A-006 / A-011).
- Steps to rerun: None (P0.7 was run with m=1.0).
- Config version: v2.1
- Result status: VOID (was recorded from one seed with a false coverage claim; see A-011).

### A-008 (2026-12-09)  [VOID: superseded by A-011; do not use]
- Tier: 0 (Risk budget r* rule)
- Change: Lock the primary r* rule to the fallback gamma rule with gamma = 0.5: r* = R_oracle + 0.5 * (c_d - R_oracle). The multiplier rules (mult1.5, mult2) and gamma=0.25 remain as sensitivity analyses in the appendix.
- Reason: In the P0.7 and P0.7b sweeps, multiplier rules resulted in r* values that were either dropped (r* >= c_d) or mathematically impossible to satisfy given the EB width. The gamma=0.5 rule was the only one that allowed certification at the maximum available real U-pool size (2590) under the asymmetric cost matrix (C2). 
- Data used to decide: D_grid (P0.7 feasibility map).
- Eval-pool opened: recorded as 'No' but WRONG (see A-006 / A-011).
- Steps to rerun: Phase 2 baseline comparison will use gamma=0.5.
- Config version: v2.1
- Result status: VOID (was recorded from one seed with a false coverage claim; see A-011).

### A-011  (2026-12-09)
- Tier: bugfix (procedure) + Tier 0 (re-opens the locks of A-007 / A-008)
- Findings (review of the freeze and Phase 2 run done on 2026-12-09 with ONE model seed):
  1. A-007 and A-008 were recorded from seed 0 only (U = 1000). Seeds 1-9 did not exist yet.
  2. The A-007 reason ("coverage > 100%") is false. It compared eps_hat with eps_true in one cell. The measured A3 coverage on seed 0 was 48/60 = 0.80, below the 0.96 the theory needs; the TVD 0.4 random cells under-cover. So m = 1.0 is NOT justified.
  3. The A-008 reason rested on one cell of the pool-size sweep (C2, TVD 0, pool 2590, one seed). The sweep is a post-hoc sensitivity analysis (A-009) and cannot choose a primary rule.
  4. Both entries said "Eval-pool opened: No", which contradicts A-006 (Eval contact in the retracted pipeline).
  5. The freeze (2026-12-09T06:04:44Z) covered seed 0 and a stray `logits/goemotions/synthetic` folder only; `LITERATURE_CHECK.md` was marked DONE without verified sources.
  6. Phase 2 was run at 06:04:51Z (seed 0, rule gamma0.5, U 1000, n_boot 500, m 1.0). Every CTD / LTT row was NC; only the uncertified reference risks were printed.
- Decisions:
  - A-007 and A-008 are VOID. Replacements are A-012 (eps multiplier) and A-013 (r* rule), recorded only after P0.7 and `p07c_calibrate_eps.py` on all 10 seeds.
  - The freeze is VOID (`results/freeze/FREEZE.json` deleted). `p08_freeze.py` now also requires: >= 10 real seeds, no synthetic logits, a P0.7 result covering >= 10 seeds, a `p07c` calibration file, A-011 / A-012 / A-013, no VOID marker in A-012 / A-013, and a literature file with `STATUS: DONE` plus `VERIFIED_BY_AUTHOR: yes`.
  - The seed-0 Phase 2 run is a **pilot, exploratory, non-informative** run. Its files live in `results/pilot_phase2_seed0_EXPLORATORY/`; its log entry is `pilot_exploratory` and does NOT count as the official opening. No threshold, rule or hyper-parameter may be chosen from it.
  - Pre-committed procedures (written BEFORE the 10-seed results are seen):
    * A-012: m = max(1, q_0.96 of eps_true / eps_raw) pooled over all seeds, TVDs, shapes and replicates (`p07c_calibrate_eps.py`, D_grid and U only, no Eval). Per-cell coverage is reported; if any cell stays below 0.90 after applying m, that is stated as a limitation.
    * A-013: the primary r* rule is the rule with the highest certifiable-cell fraction in the P0.7 gate at TVD 0.2 over 10 seeds; ties go to gamma0.5. If every rule is NO-GO, the headline is the negative feasibility result, and gamma0.5 is kept only as a convention for Phase 2.
    * The pool-size sweep is never used to select a rule or a parameter.
  - Eval contact: stays *exploratory with respect to Eval contact* (default of A-006). Any Phase 2 report must disclose (i) the retracted pipeline and (ii) this pilot. The authors may record a different decision in a later amendment.
- Data used to decide: none new (review of existing logs).
- Eval-pool opened: yes (retracted pipeline; pilot Phase 2 run on seed 0, all NC; no decision taken from the numbers).
- Steps to rerun: delete synthetic logits -> train seeds 1-9 -> `run.ps1 p07` (10 seeds) -> `run.ps1 p07c` -> A-012 -> A-013 -> verify literature -> `run.ps1 freeze --confirm` -> Phase 2 once.
- Config version: v2.0 remains a draft.
- Result status: pilot exploratory; nothing official yet.


## A-014 — CTD v3 redesign: LS-PPI certificate and LoRA-rank bridge (EXPLORATORY, post-hoc)
- Date: 2026-12-10. Tier: 0 (changes the certificate). Status: **DRAFT, exploratory, not frozen, not adopted.**
- Trigger: A-011 left the v2 protocol with 0/600 certified cells on 10 real seeds (GoEmotions, U=1000).
- Change proposed: replace the importance-weighted EB certificate by the label-shift rectified (LS-PPI) certificate of `docs/CTD_V3_METHOD.md`
  (`src/ctd/lsppi.py`), with a rigorous U split (A: w_hat, pi_hat, eps_hat; B: mean of h), betting bounds, Pareto fixed-sequence testing.
- Everything below was designed AFTER seeing the NC results and the seed-0 pilot; it is post-hoc. Post-hoc choices to disclose: the r* grid of
  `p10` (0.04-0.06, picked after a 2-file pilot), eps_mult (1.107 for GoEmotions from p07c; 1.0 for VSFC, NOT calibrated), delta split (0.03/0.03/0.04), primary scenario of p10b.
- Evidence so far (no Eval-pool contact):
  * simulation (p09a, 3 x 200 replicates): 0 violations of UB >= true risk (conservative);
  * GoEmotions K=7, 10 seeds: U=1000 LS-PPI 2/393 vs IW 1/393; U=2590 12/391 vs 12/391 -> **no gain, still essentially infeasible under shift**;
  * VSFC K=3 XLM-R rank 8, 16 seeds: LS-PPI 183/640 vs IW 19/640;
  * positive control: logit noise sigma=1,2,3 lowers accuracy 0.4/2.8/9.0 points and raises min_ub 0.0039/0.024/0.053 -> min_ub reacts to degradation;
  * rank bridge: min_ub and accuracy TOST-equivalent (margin 0.01) across ranks 1,4,16,32 vs 8 for XLM-R and PhoBERT; certification rates at r* in {0.045, 0.05} are not shown equivalent (discreteness, 16 seeds).
- Required before adoption: (1) literature check completed by the author (STATUS: DONE); (2) A3 coverage study for VSFC and for the v3 eps usage; (3) confirmation on data not used in design
  (fresh dataset such as Banking77 or a second Vietnamese set) under a frozen design; (4) decision by the supervisor. The Eval-pool stays closed.
- Result status: exploratory.


## A-015 — CTD two-tier guarantees (Tier S safety / Tier E efficiency / Tier C aggregate) (EXPLORATORY, post-hoc, DRAFT)
- Date: 2026-12-10. Tier: 0 (changes the headline claim). Status: draft, not frozen, not adopted. Supersedes the headline of A-014 if adopted (A-014 becomes Tier C).
- Motivation: the aggregate-risk certificate needs the target prior (eps, A3) and is infeasible on GoEmotions-7 (A-014 results). Class-conditional quantities are invariant under label shift.
- Design (src/ctd/tiers.py; docs/CTD_V3_METHOD.md section 7): Tier S = Mondrian conformal sets, P(y in C(x)|y=k) >= 1-beta_k, hence P(auto wrong | y=k) <= beta_k, no prior estimate; Tier E = betting UCB of the target workload from the unlabeled sample.
- Model: variant A only (GoEmotions training data only; user decision 2026-12-10). External emotion datasets are NOT used. D_w, D_grid, D_cert, Eval-pool unchanged. For Tier S thresholds D_grid and D_cert are pooled (D_cal).
- Post-hoc choices to disclose: beta_H grid {0.05, 0.10, 0.20}, beta_other = 0.20, shortlist size kmax=3, baselines chosen after seeing A-014, ensemble of the 10 seeds as an extra model.
- Results (10 seeds, target = U-pool rows, Eval-pool closed; results/p11): see results/p11/summary_*.txt.
  * Worst H-class auto-error at TVD 0: Mondrian 0.037 / 0.090 / 0.172 for beta_H 0.05 / 0.10 / 0.20 (within the nominal levels on average; single seeds exceed in 1/10, 2/10, 0/10 because the smallest target class has 31 rows);
    marginal conformal 0.383 at beta_H=0.20 (violates), weighted conformal violates for the ensemble at 0.20 under shift; softmax threshold has no guarantee and 40-70% more workload.
  * Workload (C_S=0.1, C_D=0.2): Mondrian 0.091 / 0.058 / 0.035 versus softmax threshold 0.127 / 0.106 / 0.076 at TVD 0; the 10-seed ensemble lowers it by about 9-18%.
  * Marginal conformal is NOT dominated at beta_H 0.05-0.10 (similar workload, also within nominal there); the benefit of Mondrian is the guarantee for rare classes, not lower workload in every cell.
  * Calibration-conditional (PAC, delta=0.1) variant: valid by construction, but with about 70 labeled disgust/fear rows it costs workload 0.160 at beta_H=0.05 (defer 60%), 0.086 at 0.10, 0.050 at 0.20 -> the labeled budget of rare classes is the practical lever.
  * Tier E: the upper bound covers the true workload in 131/132 cells (132/132 with PAC thresholds); mean gap 0.008.
- Not yet done: A3-free check of the label-shift assumption on real data, a labeled-budget curve for rare classes, stratified re-split with more disgust/fear rows (needs retraining), confirmation on a second dataset (UIT-VSMEC proposed), literature check.
- Eval-pool opened: no. Result status: exploratory.


### A-012  (2026-12-11)
- Tier: 1 (replaces the VOID A-007).
- Decision: eps_hat multiplier m = 1.107, from `p07c` on 10 real seeds (D_grid and U only; 250 independent draws). Coverage of eps_true was 0.884 at m = 1 and 0.960 after applying m.
- Limitation (stated, not hidden): the cell TVD 0.4 / random stays at 0.88 after m, below the 0.90 floor.
- Scope: m is used by the aggregate-risk certificate only (IW-EB, and Tier C of A-014/A-015). The two-tier guarantees S and E of A-015 do not use eps.
- Eval-pool opened: no.
- Result status: recorded.

### A-013  (2026-12-11)
- Tier: 0 (replaces the VOID A-008).
- Evidence: P0.7 on 10 real seeds, GoEmotions K=7, U=1000, n_boot 500, m=1.0: 0/600 CTD rows certified; all four r* rules are NO-GO (certifiable cells 0/6, 0/6, 0/5, 0/4, as in the P0.7 log).
- Applying the pre-committed procedure of A-011: ties go to gamma0.5 by convention, and because every rule is NO-GO the headline of the v2 aggregate-risk design is the negative feasibility result.
- Consequence: no Phase 2 is run under the v2 certificate. Phase 2 will be defined by a later, pre-registered amendment (A-016).
- Eval-pool opened: no.
- Result status: negative result.

## A-016 — Reframing to a security pilot (PhishVN) and module layout (EXPLORATORY, post-hoc, DRAFT)
- Date: 2026-12-14. Tier: 0 (changes the primary dataset and the headline). Status: DRAFT, not frozen, not adopted. Does not modify A-001..A-015.
- Reason: GoEmotions has too few rare-class rows for per-class certificates (disgust 635, fear 658; A-015, p12a). This is a data limit, not a failure of the method. The author wants a security application (filtering listed/fraud URLs for users). Decided AFTER seeing the GoEmotions results.
- Design: (1) repository reorganised as module M07 (adapters / scorers / contract+m07 / experiments / scripts; docs/ARCHITECTURE.md); no existing file moved or edited in meaning. (2) Primary benchmark = PhishVN v3.1.1 core (gold+silver, deduplicated with the dataset's url_duplicates.csv); bronze only as a source-shift stress test after removing bronze rows whose registrable domain is in the core. (3) Class 1 is called `listed` (domain listed by an anti-fraud feed), never "phishing". (4) Roles by registrable-domain group with deterministic SHA-256 hashing: official test -> dev/final (fixed salt), official train+val -> fit/cal/sel 60/25/15 (per-seed salt), overlap rows excluded. (5) Tier S and Tier E only; Tier C dropped for PhishVN (its label-shift assumption fails). (6) Primary analysis in configs/ctd_config_v4_phishvn.yaml.
- Post-hoc disclosures: aggregate AUC of a char TF-IDF logistic regression on the official PhishVN val/test (0.905 / 0.976) was seen before the design; MeAJOR aggregate statistics were seen and MeAJOR was set aside (label = TREC spam, source shortcut, unreliable dates); all GoEmotions results were seen; the dev results in docs/PHISHVN_PROTOCOL.md section 5 were seen before this text was written; the primary beta pair (0.05 / 0.10) and the scorer grid were chosen by the author/assistant before the 10-seed run but after a one-seed timing run. A bug in the first mask_tld implementation (no-op) was found and fixed before the reported run.
- Results so far (dev rows only; `final` and the GoEmotions Eval-pool unopened): the class-conditional guarantee holds in a same-distribution control (listed coverage 0.949 at 0.95) but fails for `listed` under the dataset's natural temporal shift (calibration listed rows 2020-2022, dev 2023-2025): auto-error 0.187 +- 0.031 vs 0.05, 10/10 seeds; softmax threshold 0.193; marginal conformal 0.591. Bronze source-shift coverage 0.789 at 0.95. Tier E covers 0.790 of cells. See docs/PHISHVN_PROTOCOL.md.
- Claims restricted to natural source/temporal shift. No claim about adaptive attackers, concept drift in general, fraud detection in general, or phishing detection. Novelty is NOT established (docs/LITERATURE_CHECK.md STATUS: PENDING).
- Required before freezing: (1) literature check DONE and VERIFIED_BY_AUTHOR (author reads every source); (2) author decides the headline (negative result on drift vs a shift-aware extension chosen on dev only); (3) remove "DRAFT" from this heading in a commit that is pushed; (4) run scripts/p13b_freeze_phishvn.py --confirm, commit and push the freeze. Only then may scripts/p14_phishvn_final.py open the `final` rows, once.
- Eval-pool (GoEmotions) opened: no. PhishVN final rows opened: no. Result status: exploratory.
- Correction (2026-12-15): the Tier E figure (0.790) and its explanation, and the 0.187 headline (scheme leak, mixed label quality), are corrected in A-017. A-016 stays DRAFT.

## A-017 — Corrections after an external review of the A-016 draft (EXPLORATORY, DRAFT)
- Date: 2026-12-15. Tier: 0 (changes the model input, the Tier E procedure and the primary endpoint reporting). Status: DRAFT, not frozen. Does not modify A-001..A-015; amends A-016.
- Trigger: a reviewer re-ran the repository (53 tests passed, headline 0.187 +- 0.031 reproduced) and found two defects and one confound. The `final` rows were NOT used by the reviewer or by this amendment (`final_opened: false`).
- Defects fixed in code (each has a regression test in tests/test_module_v4.py):
  1. Tier E simulation: the unlabeled sample was built as [all benign, then all listed] and fed in that order to the sequential betting bound (`lsppi.wsr_upper` requires an exchangeable order). Coverage of the true deferral rate was 0.797 (A-016 text: 0.790), nominal 0.95. With `rng.shuffle` it is 0.992. The A-016 explanation "class rates inherit the same drift" is WRONG: the sample is drawn from the target rows themselves. Tier E is valid (`draw_unlabeled_sample`).
  2. Scheme leak: in the core no `listed` row is https, 12% of benign rows are, and `www.` is far more frequent among listed rows; the dataset authors ask to leave `is_https` out of models. New config key `data.input_normalization: strip_scheme_www` (scheme and leading `www.` removed after the optional TLD mask). `none` reproduces A-016.
  3. `lex_gbm` read `http:` as the host, so every host feature was wrong. `lexical_features` now ignores the scheme. Effect on results is small.
- Result changes (dev rows, 10 seeds, char_lr, beta_L 0.05 / beta_B 0.10; results/p13_phishvn, results/p15_phishvn; A-016 files kept in results/p13_phishvn_A016_legacy):
  * A-016 as published: listed auto-error 0.187 (exact 95% CI 0.141-0.242, n = 245 dev listed rows), Tier E cover 0.797. Shuffle only: 0.187 / 0.992. Shuffle + no scheme/www (new primary): **0.218 (CI 0.166-0.273) / 0.992**. mask_tld: 0.181. lex_gbm: 0.139 with 48% of listed deferred.
  * The conclusion (the class-conditional guarantee does not transfer to 2023-2025) is unchanged and slightly stronger.
- Confounds and caveats now stated:
  * "10/10 seeds exceed the target" is not ten independent confirmations: every seed re-scores the same 245 dev listed rows. Use the interval above.
  * Time and label quality are confounded in the A-016 contrast. Gold = verified record, silver = in process (dataset paper). Silver is 23% of calibration listed rows and 84% of dev listed rows. Listed auto-error, same distribution (sel): gold 0.036, silver 0.091; dev: gold 0.153 (n = 38), silver 0.229 (n = 207). Benign silver auto-error on dev is 0.170 (target 0.10), so "the benign side is met" holds only through the gold/registry mix.
  * Cleaner evidence of temporal drift, inside train+val only (listed rows <= 2021 for fit/cal; scripts/p15): same period 0.043 (gold 0.034); year 2022 0.108 (gold 0.104, n = 423). Gold alone still rises about threefold, so the drift is real and not only a label-quality artefact.
  * The status string CERTIFIED only means enough calibration labels. It stays (other code uses it) but certificates now carry `status_meaning` and `scope`, and `m07.drift_report()` gives per-class KS. It is a diagnostic, not a guarantee.
- Information seen before this text was written (to be treated as prior knowledge in any claim): the reviewer's extra dev numbers (tier split, scheme removal, calibration on 2022 gives 0.220 on dev, only 15 listed train+val rows in 2023-2024); everything in A-016 section "Post-hoc disclosures". Rows of `final` were excluded before any computation.
- Proposed decisions, NOT yet taken by the author (all post-hoc; each must be confirmed here before A-016/A-017 lose the word DRAFT):
  * Headline: (a) a negative-result paper with a diagnosis ("how much of the failure is time, how much is label quality") and a recalibration-with-few-new-labels experiment (how many recent labels restore the guarantee; beta_L = 0.05 needs at least 19 listed rows mathematically, in practice many more).
  * Primary endpoint reported separately for gold and silver (`primary.endpoints_by_tier` in the config).
  * Recency-calibrated variant (b): not feasible with the current data (15 listed train+val rows in 2023-2024); drop. GoEmotions as second domain: appendix at most. LoRA-rank bridge (A-014): separate piece of work, based on simulated shift. CTD v2 / LS-PPI: history only.
  * Venue: applied security venue or workshop; Tier S is standard Mondrian conformal and Tier E a standard betting bound, so the contribution is empirical.
  * Stop redesigning: A-014, A-015, A-016 were three designs in five days.
- Required before freezing: literature check DONE and verified by the author (docs/LITERATURE_CHECK.md has new candidates, all UNVERIFIED except where marked); author decisions above; remove DRAFT from A-016 and A-017 headings in a pushed commit; then `run.ps1 p13b --confirm`.
- Eval-pool (GoEmotions) opened: no. PhishVN final rows opened: no. Result status: exploratory.
