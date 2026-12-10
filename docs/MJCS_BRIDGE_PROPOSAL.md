# From the MJCS LoRA-rank audit to a certified-deferral paper (proposal, EXPLORATORY)

Working title: "Are accuracy-equivalent LoRA ranks decision-equivalent? A label-shift-robust certificate for three-way deferral in Vietnamese text classification".

Link to the MJCS paper (Dinh and Le): same data (UIT-VSFC), same models (XLM-R-base, PhoBERT-base), same ranks {1,4,8,16,32}, same 16 seeds, same statistics
(TOST, paired two-level bootstrap, Holm). New: instead of macro-F1 / NLL / ECE, the outcome is a *decision-level guarantee* — the certified risk floor
min_ub of an auto / shortlist / defer policy under an estimated label shift.

Research questions
* RQ1 Does the LS-PPI certificate give non-vacuous guarantees where importance-weighting does not (K=3, accuracy 0.94)? Pilot: 183/640 vs 19/640 cells.
* RQ2 Is min_ub invariant to rank when accuracy is? Pilot: yes within margin 0.01 for both backbones; positive control shows min_ub moves by about 0.85 per accuracy point.
* RQ3 (not yet run) Does the certified deferral rate at fixed r* differ by rank when the target prior shifts (e.g. a new faculty or semester with more negative feedback)?

What would make it publishable (not done yet)
1. A pre-registered protocol (margins, r* grid, scenarios, eps calibration) written BEFORE the confirmatory run; the current numbers are a pilot.
2. A3 coverage study on VSFC (p07c-style) and a natural shift (e.g. another Vietnamese review dataset) instead of only simulated prior shift.
3. Literature check (docs/LITERATURE_CHECK.md must reach STATUS: DONE) to settle novelty of the label-shift PPI risk-control identity.
4. Honest limit to state: on GoEmotions-7 (accuracy 0.69) the method does not certify under shift; scope is high-accuracy, small-K settings.
