# CTD: Certified Three-Way Deferral under Estimated Label Shift
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24962942.svg)](https://doi.org/10.5281/zenodo.24962942)
[![OSF Preregistration](https://img.shields.io/badge/OSF-Preregistration-blue)](https://doi.org/10.17605/OSF.IO/4C59A)

A research repository for a cost-sensitive **Auto / Shortlist / Defer** policy whose deployment risk is **certified with
finite-sample guarantees** when the label distribution has shifted and is only known through a small unlabeled sample.
The empirical focus is a *feasibility analysis*: where certification is possible, where it is not (NC = not certifiable), and
which error term is the bottleneck.

> **Status (2026-12-09): corrected after an external review (AMENDMENTS.md A-006).** Phase 0 on synthetic data is intact. **All earlier real-data results were
> deleted** (leaky GoEmotions split, logits that did not match the training code, untrained Banking77 model). The real-data pipeline has been rewritten and tested on
> synthetic logits only; **no real logits exist in this archive yet**. Nothing here says anything about real classifiers until you rerun P0.2 -> P0.7.
> Configuration v2.0 is a draft: the freeze (`scripts/p08_freeze.py`) has not been made and the Eval-pool of the corrected pipeline is closed.

## What is in the box

| Path | Content |
|---|---|
| `docs/` | PROPOSAL, SPEC (consolidated protocol), PHASE0 prereg and findings, DATA_FORMAT, ENVIRONMENT, `LITERATURE_CHECK.md` (template, not done), `P07_FINDINGS_TEMPLATE.md` |
| `configs/ctd_config_v2.0.yaml` | machine-readable configuration |
| `AMENDMENTS.md` | change log incl. A-006 (retractions) and planned A-007 to A-010 |
| `src/ctd/phase0.py`, `scaling.py` | synthetic world, policy, certificate, H1-H5 (unchanged logic) |
| `src/ctd/realdata.py` | leak-free splits and their audit, logits loading, scenarios, eps threshold probe, NC diagnostics |
| `scripts/` | p00 smoke test, p01, p02, p02b, training export, p07, p07b, p08 freeze, p2 Eval-pool comparison; `scripts/windows/` PowerShell helpers |
| `kaggle_code/` | notebooks 00-06 for Kaggle (setup, data+splits, training, P0.7, sweep, Phase 2) |
| `results/phase0*` | Phase 0 synthetic evidence with checksums |
| `logits/`, `splits/` | empty until you run the phases |

## Order of work

| Step | Where | Command / notebook | Eval-pool |
|---|---|---|---|
| install, tests, smoke | Windows | `scripts\windows\setup_env.ps1`, `run.ps1 test`, `run.ps1 smoke` | closed |
| P0.1 + P0.2 (+ audit) | Kaggle (internet) | `kaggle_code/01_data_and_splits.ipynb` | closed |
| P0.4 one seed, then Phase 1 (10 seeds) | Kaggle GPU | `02_train_goemotions_k7.ipynb` | closed (eval logits in a separate file) |
| P0.7, P0.7b | Windows or Kaggle CPU | `run.ps1 p07`, `run.ps1 p07b` | closed |
| A-007, A-008, literature check, freeze | by hand + `run.ps1 freeze` | edit `AMENDMENTS.md`, `docs/LITERATURE_CHECK.md` | closed |
| Phase 2 | Windows | `run.ps1 phase2 --open-eval-pool` | opened once, logged |

The full step-by-step guide (Vietnamese) is the Word file delivered with this archive.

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

Windows (PowerShell in the repo folder):
```powershell
powershell -ExecutionPolicy Bypass -File scripts\windows\setup_env.ps1
powershell -ExecutionPolicy Bypass -File scripts\windows\run.ps1 test      # unit tests
powershell -ExecutionPolicy Bypass -File scripts\windows\run.ps1 smoke     # whole pipeline on synthetic logits
powershell -ExecutionPolicy Bypass -File scripts\windows\run.ps1 verify    # Phase 0 cells reproduce bit-for-bit
```
Linux / Kaggle: `pip install -r requirements.txt; make test; make smoke; make verify`.

## Governance

Three change tiers (see `AMENDMENTS.md`). Tier 0 items change only before the Eval-pool is opened, with an amendment and a full rerun downstream.
Do not rerun cells repeatedly and keep the best run: every rerun needs a recorded reason that is not "to make a gate turn green".

## Limitations

Pure label shift is assumed; the bootstrap-based eps_hat is not covered by a theorem (and its multiplier is empirical); certificates are loose;
the human is a parametric cost model; K=77 with a 1,000-example pool is not certifiable; the HAM10000 natural shift violates the label-shift assumption by design;
literature citations in the proposal were written from memory and the P0.8 literature check has NOT been done (template in `docs/LITERATURE_CHECK.md`); the Eval-pool of the retracted pipeline was seen (A-006), so Phase 2 results are labelled exploratory with respect to that contact unless a different decision is recorded.

## Licence and citation

No licence has been chosen yet: add a `LICENSE` file before publishing. Dataset licences are separate (HAM10000 / ISIC data are non-commercial). Citation information will be added with the preregistration.
