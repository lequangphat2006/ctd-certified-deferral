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

## Planned amendments (not yet recorded; each needs its own entry before use)

- **A-006 (Tier 1):** official bootstrap size 500 and the eps_hat multiplier m = max(1, q_0.96(eps_true / eps_hat_cluster)), calibrated **per K** on D_grid-based semi-synthetic resampling of real logits over the whole scenario grid (TVD x shape x cost); lock m before any official run. Phase 0 synthetic hint: m ~ 0.95 (so 1) at K=7 and ~ 1.2 at K=77 (60 replicates only).
- **A-007 (Tier 0):** lock the primary r* rule (multipliers vs gamma fallback) at P0.7 using D_grid only.
- **A-008 (Tier 0, only if class grouping is pursued):** grouping rule, K_g, and the level (group vs class) of policy, loss and w; Banking77 has no official hierarchy and (to be confirmed at P0.1) no label descriptions. The rule must be independent of certification results. If the candidate K_g set is narrowed using the scaling study, say so explicitly.
- **P0.7 protocol note:** P0.7 on real logits reports the NC rate and the certifiable-cell fraction only. It must not compute R_true, which needs the Eval-pool and belongs to Phase 2.

## To do at P0.1 (may generate new entries)

- [ ] Confirm every Banking77 high-risk label name exists in the data
- [ ] Count single-label GoEmotions examples and check the split sizes
- [ ] Check the distribution of near-duplicate group sizes, including U-pool vs Eval-pool overlap
- [ ] HAM10000 / ISIC 2019 (P0.1b): confirm class counts, remove HAM-origin images from the target, group by lesion_id, check the licence
