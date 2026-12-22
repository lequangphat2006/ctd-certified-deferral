# Literature check (P0.8)

STATUS: PENDING
VERIFIED_BY_AUTHOR: no

> WARNING (A-011): the table below is a CANDIDATE list, not verified. Several entries (2026 items on Zenodo / minor journals / preprints without authors) must be opened and read by you. For each row write the real authors, the link and the date you opened it, delete rows you cannot find, then change the two lines above to `STATUS: DONE` and `VERIFIED_BY_AUTHOR: yes`. The novelty claim at the end is only valid after that.

Search date: 2026-12-09. Sources: Google Scholar, arXiv, Semantic Scholar.
Queries: (1) "learning to defer" label shift; (2) "conformal risk control" label shift; (3) "learn then test" distribution shift; (4) "selective classification" label shift guarantee; (5) human-AI deferral shortlist cost-sensitive certified; (6) label shift estimation error BBSE MLLS finite-sample bound.

| Paper | Year | Venue / link | Shift handled | Guarantee type | Three-way (auto/shortlist/defer)? | Overlap with CTD |
|---|---|---|---|---|---|---|
| **Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control** (Angelopoulos et al.) | 2022 (preprint) / 2025 | Ann. Appl. Stat. 19(2):1641-1662, 2025 (author-supplied PDF; DOI 10.1214/24-AOAS1998; preprint arXiv:2110.01052); earlier cell said ICML, corrected 2026-12-22 | None (i.i.d.) | Finite-sample risk control (FWER) | No (binary abstain only) | CTD uses LTT-style fixed-sequence testing but extends it to a three-way policy and propagates shift-estimation error. |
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

## Added 2026-12-15 after the A-016 review (A-017); updated 2026-12-22. STATUS stays PENDING: the author must still read each one.
"Checked" below means only that the page was opened and the metadata matches; nobody has yet read the papers against the claims CTD makes about them.

| Candidate | What was checked | Why it matters / what to read |
|---|---|---|
| Barbero, Pendlebury, Pierazzi, Cavallaro. Transcending TRANSCEND: Revisiting Malware Classification in the Presence of Concept Drift. IEEE S&P 2022 (arXiv 2010.03856) | existence, authors, venue seen in a web search 2026-12-15; not read | conformal rejection under concept drift in a security task, the closest prior work to the PhishVN failure; precursor Jordaney et al., USENIX Security 2017 |
| Angelopoulos, Bates, Candes, Jordan, Lei. Learn then Test. Ann. Appl. Stat. 19(2):1641-1662, 2025, DOI 10.1214/24-AOAS1998 | taken from the PDF the author holds (author-supplied, 2026-12-22); the DOI not opened by the assistant | the venue cell in the first table is now corrected; confirm the DOI on Project Euclid |
| Han, Qu, Zhou, Li, Liang. The Label Complexity of Useful Class-Conditional Prediction Sets under Distribution Shift. arXiv 2607.18088 (submitted 2026-07-20, v3 2026-10-05) | abstract page fetched 2026-12-22: title, authors, dates and abstract confirmed | abstract: under unrestricted joint shift two target laws can give the same observable data but need different classwise thresholds, so a label-free rule cannot be both valid and efficient; a labelled target audit needs Theta(eps^-2 log K) labels per class (equal allocation). NOTE: the abstract does NOT state a "O(1/alpha) labels per class for validity" result; an earlier summary of the paper said so. Do not cite that figure until it is found in the full text. The finite-sample fact used in A-017 (beta_L = 0.05 needs at least 19 listed calibration rows for a finite threshold) is elementary conformal arithmetic, not a claim of this paper. Experiments there are on action recognition and image shifts, not URLs |
| Glazyrina et al. (9 authors). Robust Phishing URL Detection Under Cross-Dataset and Temporal Shifts Using Tail-Aware Residual Adaptation. Technologies 14(11):766, 18 Nov 2026, DOI 10.3390/technologies14110766 | publisher page fetched 2026-12-22: title, venue, date, abstract and most of the method section | not PhishVN (PhiUSIIL -> PhreshPhish; supervised adaptation with labelled target rows). Relevant: it says a nominal 0.1% FPR threshold gave an observed 0.3178% on the later period and that weekly recalibration did not fix it, and that the Neyman-Pearson umbrella guarantee needs exchangeability and may fail under temporal shift. Same message as A-017 in a different setting |
| PhishVN dataset paper, Data in Brief 68 (2026) 113195 (citation as supplied by the author) | author-supplied reading, not opened by the assistant. Reported: gold = handled/verified blacklist records (benign gold: tinnhiem_web, tinnhiem_org); silver = blacklist records "under processing" and, for benign, a Tranco sample; `is_https` kept only for CompPhish schema compatibility and to be excluded from models (section 3.2 and Limitations); core 1,688 + 899 phishing and 7,905 + 8,505 benign = 18,997 rows; about 99.5-100% of URLs are bare domains | read sections 3.2 and 4.4 and Table 3 yourself before citing. Two consequences for this repo: (1) for benign rows, silver is the Tranco source, so the benign gold/silver gap in `results/p13_phishvn/summary_dev.txt` (0.006 vs 0.170) is the same effect as the benign:tranco stratum (0.227), not an independent finding; (2) with bare domains the path and query carry almost no signal, so the character model essentially reads the host |
| Items that appeared in a search but are NOT used: a 2026 comparative robustness study of tree models on phishing URL concept drift (ResearchGate / Garuda links, not opened) and an Ethereum phishing temporal-graph preprint (arXiv 2605.01207, a different problem) | not checked | do not cite unless you read them |

STATUS: PENDING (unchanged). VERIFIED_BY_AUTHOR: no (unchanged). The two flags at the top of this file change only after you have read the sources.
