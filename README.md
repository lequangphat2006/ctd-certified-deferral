# CTD: Certified Three-Way Deferral (module M07 of an adaptive modular system)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24962942.svg)](https://doi.org/10.5281/zenodo.24962942)
[![OSF Preregistration](https://img.shields.io/badge/OSF-Preregistration-blue)](https://doi.org/10.17605/OSF.IO/4C59A)

A research repository for a cost-sensitive **Auto / Shortlist / Defer** policy whose error is **certified with finite-sample guarantees**.
Since v4 the repository is organised as a *module* (`M07-CTD`): a guarantee layer that sees only calibrated probabilities, plus adapters (datasets) and scorers (models).
The security pilot is **PhishVN** (URLs listed by a Vietnamese anti-fraud feed); GoEmotions is the secondary domain of the v3 line.

> **Status (2026-12-14): v4 reframing, EXPLORATORY.** A-016 (DRAFT, appended to AMENDMENTS.md) is not frozen. The PhishVN `final` rows and the GoEmotions Eval-pool are **closed**.
> Literature check: **PENDING** (`docs/LITERATURE_CHECK.md`); novelty is not established.
> Headline exploratory result (dev rows only): the class-conditional guarantee holds under exchangeability (control 0.949 coverage at 0.95) but **fails for the `listed`
> class under the natural temporal shift of the dataset** (auto-error 0.187 vs target 0.05, 10/10 partition seeds). See `docs/PHISHVN_PROTOCOL.md` section 5.
> Claims are limited to natural source/temporal shift; nothing is claimed about adaptive attackers.
> The label means "listed by an anti-fraud feed", not "phishing".

## Where things live (one responsibility per folder; details in `docs/ARCHITECTURE.md`)

| Path | Responsibility |
|---|---|
| `src/ctd/contract.py`, `m07.py`, `tiers.py` | the module: `ScoreSet` in, certificate and decisions out; no data, no models |
| `src/ctd/adapters/` | dataset -> table, deterministic leak-free roles (PhishVN) |
| `src/ctd/scorers/` | URL string -> probabilities |
| `src/ctd/experiments/` | wiring of adapter + scorer + module, baselines, diagnostics, the guard on `final` |
| `src/ctd/phase0.py`, `scaling.py`, `realdata.py`, `lsppi.py`, ... | v1-v3 line (synthetic Phase 0, GoEmotions, aggregate certificate); files are not moved because AMENDMENTS cites them |
| `scripts/` | thin entry points: `p12` roles, `p13` dev analysis, `p13b` freeze, `p14` one-time final; older `p00..p11`; `windows/run.ps1` |
| `configs/` | `ctd_config_v4_phishvn.yaml` (draft), `ctd_config_v2.0.yaml` (v3 line) |
| `splits/` | role files with SHA256 (no URL text) |
| `data/` | `raw/` is git-ignored; see `data/README.md` for where to place PhishVN |
| `results/` | outputs + provenance (`results/README.md`); `p12_phishvn`, `p13_phishvn` are v4 |
| `docs/` | `ARCHITECTURE`, `PHISHVN_PROTOCOL`, `LITERATURE_CHECK`, `CTD_V3_METHOD`, `DATA_FORMAT`, ... |
| `AMENDMENTS.md` | immutable change log (append only) |
| `tests/` | unit tests (53) incl. `test_module_v4.py` |

## Quick start (v4, Windows PowerShell in the repo folder)
```powershell
.\scripts\windows\run.ps1 test                 # unit tests
.\scripts\windows\run.ps1 p12                  # roles + partition audit  (needs data\raw\phishvn)
.\scripts\windows\run.ps1 p13 --bronze         # dev-only Tier S/E analysis, about 6 minutes
.\scripts\windows\run.ps1 p13b                 # freeze dry run (refuses until A-016 and the literature check are done)
```
Linux: `python -m unittest discover -s tests`, then `python scripts/p12_phishvn_prepare.py` etc.

## Governance
Three change tiers (see `AMENDMENTS.md`). Nothing that opens `final` rows or the Eval-pool may run before A-016 is committed AND pushed and the freeze exists.
Every redesign after seeing results is labelled post-hoc and recorded in AMENDMENTS. Never reuse the tag `v2.0`.

## Phase 0 in five lines (synthetic data only)

- Budget lemma, empirical-Bernstein coverage and all unit checks pass; no violation among certified runs; certificates are loose (median R_true / r* = 0.53).
- The original B/2 factor makes almost nothing certifiable; the adaptive range factor kappa makes K=7 feasible.
- eps_hat from a **row** bootstrap under-covers (about 0.76 at K=7); the **cluster** bootstrap (amendment A-004) is required.
- K=7: GO with the fallback r* rule (5 of 6 cells), NARROW with r* = 2.0x R_oracle (2 of 6). K=77 with a 1,000-example pool: NO-GO
  (the shift-estimation term alone exceeds r* in 480 of 480 replicates; oracle weights certify, so the certification logic is sound).
- Feasibility degrades gradually with K and depends on the cost matrix; one external explanation for why C2 is easier than C0
  (more deferral) was tested and rejected (see `docs/PHASE0_FINDINGS.md`).

![Phase 0 summary](results/phase0/phase0_summary.png)

## Quick start (v1-v3 line)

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
