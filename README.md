# CTD: Certified Three-Way Deferral under Estimated Label Shift
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24962942.svg)](https://doi.org/10.5281/zenodo.24962942)
[![OSF Preregistration](https://img.shields.io/badge/OSF-Preregistration-blue)](https://doi.org/10.17605/OSF.IO/4C59A)

A research repository for a cost-sensitive **Auto / Shortlist / Defer** policy whose deployment risk is **certified with
finite-sample guarantees** when the label distribution has shifted and is only known through a small unlabeled sample.
The empirical focus is a *feasibility analysis*: where certification is possible, where it is not (NC = not certifiable), and
which error term is the bottleneck.

> **Status (2026-12-07): Phase 0 complete on synthetic data; no real data, no GPU training, Eval-pool not opened.**
> The method is implemented and internally consistent on synthetic data. Nothing in this repository yet says anything about real classifiers.
> Configuration v2.0 is a *draft-freeze*: the git tag `v2.0` is created at step P0.8, before any contact with the Eval-pool.

## What is in the box

| Path | Content |
|---|---|
| `docs/PROPOSAL.md` | The research proposal (problem, method, theory, experiments, gates, risks, venues) |
| `docs/SPEC.md` | Consolidated protocol: splits, policy, losses, certification, baselines, statistics, phases |
| `docs/PHASE0_PREREG.md` | The five hypotheses and pass criteria that were fixed before the first run |
| `docs/PHASE0_FINDINGS.md` | What Phase 0 showed, including negative results and corrections |
| `docs/DATA_FORMAT.md` | Logits / split / manifest formats for the real-data phases |
| `configs/ctd_config_v2.0.yaml` | Machine-readable configuration (tiers T0/T1/T2) |
| `AMENDMENTS.md` | Change log, with planned amendments A-006 to A-008 |
| `src/ctd/phase0.py` | Synthetic world, policy, certification, hypotheses H1-H5, report, `verify` |
| `src/ctd/scaling.py` | Exploratory scaling-in-K study and cost-effect diagnostic |
| `scripts/p01_check_data.py` | P0.1 real-data checks (written, **not yet run**: needs internet and HuggingFace) |
| `tests/` | Unit tests, including bit-for-bit reproduction of stored Phase 0 cells |
| `results/` | Phase 0 evidence with provenance (`results/README.md`) and checksums |

## Phase 0 in five lines (synthetic data only)

- Budget lemma, empirical-Bernstein coverage and all unit checks pass; no violation among certified runs; certificates are loose (median R_true / r* = 0.53).
- The original B/2 factor makes almost nothing certifiable; the adaptive range factor kappa makes K=7 feasible.
- eps_hat from a **row** bootstrap under-covers (about 0.76 at K=7); the **cluster** bootstrap (amendment A-004) is required.
- K=7: GO with the fallback r* rule (5 of 6 cells), NARROW with r* = 2.0x R_oracle (2 of 6). K=77 with a 1,000-example pool: NO-GO
  (the shift-estimation term alone exceeds r* in 480 of 480 replicates; oracle weights certify, so the certification logic is sound).
- Feasibility degrades gradually with K and depends on the cost matrix; one external explanation for why C2 is easier than C0
  (more deferral) was tested and rejected (see `docs/PHASE0_FINDINGS.md`).

![Phase 0 summary](results/phase0/phase0_summary.png)

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # datasets is only needed for P0.1
make test                                # unit tests, ~3 s
make verify                              # recompute stored cells and compare bit-for-bit
make report                              # rebuild report + figure from results/phase0
```

Rerunning everything (about 25 min on one CPU for the 48 cells, written to `results/phase0_rerun`): `make phase0-cells`.
Individual commands: `PYTHONPATH=src python -m ctd.phase0 --help`.

## What to do next (real work)

1. **P0.1 / P0.1b** on a machine with internet: `python scripts/p01_check_data.py` (Banking77, GoEmotions, 20NG; download HAM10000 and
   ISIC 2019 manually and check their licences). Confirm all high-risk label names, count single-label GoEmotions examples, inspect near-duplicate groups.
   If anything differs from the configuration, write an amendment first.
2. **P0.2 to P0.4**: build splits and ids, time training, train one DeBERTa seed on GoEmotions-7 and one ViT seed on HAM10000 (Kaggle 2x T4), save logits in the `DATA_FORMAT.md` layout.
3. **P0.7 on real logits**: rerun the cell grid on real logits and report **NC rate only** (do not compute R_true: that needs the Eval-pool).
   Calibrate the eps_hat multiplier m per K on D_grid (A-006); lock the r* rule (A-007).
4. **P0.8**: literature check (2025-2026), preregistration, tag `v2.0`; only then open the Eval-pool.

The Phase 0 code works on arrays of calibrated probabilities, so adapting it to real logits means writing a loader that produces
`(P_hat, y)` arrays for D_w, D_grid, D_cert and a U sample, plus the true-risk evaluation on the Eval-pool in Phase 2.

## Governance

Three change tiers (see `AMENDMENTS.md`). Tier 0 items change only before the Eval-pool is opened, with an amendment and a full rerun downstream.
Do not rerun cells repeatedly and keep the best run: every rerun needs a recorded reason that is not "to make a gate turn green".

## Limitations

Pure label shift is assumed; the bootstrap-based eps_hat is not covered by a theorem (and its multiplier is empirical); certificates are loose;
the human is a parametric cost model; K=77 with a 1,000-example pool is not certifiable; the HAM10000 natural shift violates the label-shift assumption by design;
literature citations in the proposal were written from memory and must be verified.

## Licence and citation

No licence has been chosen yet: add a `LICENSE` file before publishing. Dataset licences are separate (HAM10000 / ISIC data are non-commercial). Citation information will be added with the preregistration.
