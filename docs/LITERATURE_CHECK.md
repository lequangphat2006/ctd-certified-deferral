# Literature check (P0.8)

STATUS: PENDING
VERIFIED_BY_AUTHOR: no

> WARNING (A-011): the table below is a CANDIDATE list, not verified. Several entries (2026 items on Zenodo / minor journals / preprints without authors) must be opened and read by you. For each row write the real authors, the link and the date you opened it, delete rows you cannot find, then change the two lines above to `STATUS: DONE` and `VERIFIED_BY_AUTHOR: yes`. The novelty claim at the end is only valid after that.

Search date: 2026-12-09. Sources: Google Scholar, arXiv, Semantic Scholar.
Queries: (1) "learning to defer" label shift; (2) "conformal risk control" label shift; (3) "learn then test" distribution shift; (4) "selective classification" label shift guarantee; (5) human-AI deferral shortlist cost-sensitive certified; (6) label shift estimation error BBSE MLLS finite-sample bound.

| Paper | Year | Venue / link | Shift handled | Guarantee type | Three-way (auto/shortlist/defer)? | Overlap with CTD |
|---|---|---|---|---|---|---|
| **Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control** (Angelopoulos et al.) | 2022 | ICML | None (i.i.d.) | Finite-sample risk control (FWER) | No (binary abstain only) | CTD uses LTT-style fixed-sequence testing but extends it to a three-way policy and propagates shift-estimation error. |
| **High Probability Risk Control Under Covariate Shift** | 2025 | PMLR (AISTATS) | Covariate shift (feature distribution) | Finite-sample risk control (LTT extended with importance weights) | No (binary risk only) | Closest LTT extension. Handles covariate shift, not label shift; no three-way policy; no cost asymmetry. |
| **Identity-Free Deferral for Unseen Experts** | 2026 | ICLR | Expert distribution shift (OOD experts) | No finite-sample guarantee (empirical only) | No (binary defer) | Addresses shift in *expert competence*, not label shift. No certification. |
| **Learning-to-Defer Evaluation for Computer Agriculture Weed-Species Triage Under Shifting Herbicide-Resistance Prevalence** | 2026 | PARJ (African Review of AI in Agriculture) | Label (prevalence) shift | Selective-risk bound (theoretical analysis) | No (binary defer) | Closest in spirit: L2D under prevalence shift with a risk bound. But no finite-sample certification, no shortlist, no cost-sensitive score. |
| **SHIFT-JEV: Certified Abstention for LLM Decision Models under Distribution Shift** | 2026 | arXiv/Preprint | Label shift + drift detection | LTT-certified abstention threshold | No (binary abstain) | Closest to CTD's certification under label shift. But it is *binary abstention*, not three-way deferral; no cost-sensitive score; no shortlist. |
| **Shift-Responsive Conformal Ensemble for Reliable Selective Classification Under Distribution Shift (SRCE)** | 2026 | Zenodo / Int. J. Progressive Research | Covariate + label shift | Conformal coverage (marginal, not risk) | No (binary abstain) | Uses conformal ensembles; no risk certification, no three-way policy, no cost asymmetry. |
| **Selective Classification Under Distribution Shifts** (Liang et al.) | 2024 | arXiv | Label + covariate shift | Empirical analysis (no finite-sample guarantee) | No (binary abstain) | Diagnostic study of SC under shift; does not provide certification or three-way deferral. |
| **Cost-Sensitive Conformal Prediction and Human-in-the-Loop Abstention for Imbalanced High-Stakes Decision Support** | 2026 | arXiv | None (i.i.d.) | Conformal coverage (with cost-sensitive nonconformity) | No (binary abstain) | Uses cost-sensitive CP for abstention, but no label shift, no finite-sample risk control, no three-way policy. |
| **A Unified View of Label Shift Estimation** (Garg et al.) | 2020 | NeurIPS | Label shift | Estimation error decomposition (finite-sample) | N/A (estimation only) | Provides the theoretical foundation for CTD's `eps_hat` (MLLS/BBSE error decomposition). CTD propagates this error into the risk budget. |
| **Weighted Conformal Prediction** (Tibshirani et al.) | 2019 | NeurIPS | Covariate shift (weighted CP) | Conformal coverage (marginal) | No (prediction sets only) | Foundation for handling shift via importance weights. CTD uses weighted CP *plus* risk certification and three-way policy. |
| **Conformal Risk Control** (Angelopoulos et al.) | 2024 | arXiv | None (i.i.d.) | Finite-sample risk control | No (prediction sets / threshold) | Extends CP to general losses. CTD extends CRC to label shift and a three-way human-AI policy. |
| **What the Shortlist Leaves Out: Coverage-Aware Deferral for AI Decision Support** | 2026 | Zenodo | Missing evidence (MNAR) | No finite-sample guarantee | Yes (shortlist + defer) | Discusses shortlist deferral under missing evidence; no certification, no label shift, no cost-sensitive score. |

## Summary of the gap

No existing paper provides **all** of the following simultaneously:
1. **Three-way deferral** (Auto / Shortlist / Defer) with explicit costs.
2. **Finite-sample risk certification** (not just coverage).
3. **Label shift** with an **estimated** (not known) target prior.
4. **Explicit propagation** of the shift-estimation error into the risk budget (Lemma 1).
5. **Cost-sensitive nonconformity score** that prioritizes high-risk classes.

The closest works are SHIFT-JEV (certified abstention under shift) and the L2D-prevalence-shift paper (selective-risk bound under prevalence shift). CTD's novelty lies in combining the three-way policy, the cost-sensitive score, and the explicit shift-error budget (Lemma 1) into a single certified framework.

## Added 2026-12-14 for the v4 (class-conditional / security) direction. ALL UNVERIFIED: the author must open and read each one.
These are names recalled by the assistant, not search results. Verify authors, year, venue and content before citing; delete what cannot be found.
| Candidate | Why to read |
|---|---|
| Vovk (2012) conditional validity of inductive conformal predictors | calibration-conditional (PAC) thresholds used in `mondrian_thresholds_pac` |
| Vovk, Gammerman, Shafer (2005) Algorithmic Learning in a Random World | Mondrian / class-conditional conformal |
| Sadinle, Lei, Wasserman (2019) least ambiguous set-valued classifiers with bounded error levels | per-class error bounds |
| Ding et al. (2023) class-conditional conformal prediction with many classes | class-conditional conformal at scale |
| Podkopaev, Ramdas (2021, arXiv 2103.03323) distribution-free uncertainty quantification for classification under label shift | label-shift conformal |
| Barber et al. (2023) conformal prediction beyond exchangeability | what is left of the guarantee when exchangeability fails (this is the PhishVN failure) |
| PhishVN dataset paper, Data in Brief, doi 10.1016/j.dib.2026.113195 | dataset, label audit, official split |
Also search: conformal prediction under temporal drift / adaptive conformal inference; selective classification for phishing or URL filtering.
STATUS stays PENDING; the novelty paragraph above is not valid for the v4 direction.

## Added 2026-12-15 after the A-016 review (A-017). Still PENDING: the author must open and read each one.
| Candidate | Status of the check | Why to read |
|---|---|---|
| Barbero, Pendlebury, Pierazzi, Cavallaro. Transcending TRANSCEND: Revisiting Malware Classification in the Presence of Concept Drift. IEEE S&P 2022 (arXiv 2010.03856) | existence, authors and venue seen in a web search on 2026-12-15; content not read | conformal rejection under concept drift in a security task: the closest prior work to the PhishVN failure; precursor Jordaney et al., USENIX Security 2017 |
| Learn then Test (Angelopoulos, Bates, Candes, Jordan, Lei): the published version is reported by the reviewer as Annals of Applied Statistics 2025 | UNVERIFIED; the row above in the first table says ICML and must be corrected after checking | fix the venue |
| A 2026 preprint on class-conditional coverage under joint input+label shift and how many target labels per class restore validity | reported by the reviewer, NOT found or checked by the assistant | basis of the "recalibrate with a few new labels" experiment |
| A 2026 paper on phishing URL detection under temporal shift | reported by the reviewer, NOT found or checked by the assistant | prior work on the same data problem |
| PhishVN dataset paper (gold = verified, silver = in process; `is_https` should not be used) | claim taken from the reviewer's reading | justifies the tier strata and the scheme removal; read the datasheet yourself |
STATUS stays PENDING; VERIFIED_BY_AUTHOR stays no.
