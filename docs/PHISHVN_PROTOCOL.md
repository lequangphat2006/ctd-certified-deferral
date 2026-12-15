# PhishVN protocol (v4, A-016 + A-017 DRAFT: exploratory, post-hoc, not frozen)

> **CORRECTION (A-017, 2026-12-15).** Section 5 below was written before the review. Three of its statements are superseded: (1) Tier E coverage 0.790 was a simulation bug (unshuffled sample); the corrected coverage is 0.992, and the explanation "class rates inherit the same drift" is wrong; (2) the headline 0.187 used URLs with the scheme, which leaks the label (no listed row is https); the corrected primary figure is 0.218 (exact 95% CI 0.166-0.273, n = 245 dev listed rows; seeds are not independent); (3) "no drift" vs "drift" is confounded with label quality (silver 23% of calibration listed rows, 84% of dev). Clean temporal evidence inside train+val: listed auto-error 0.043 (same period) vs 0.108 (2022). See AMENDMENTS.md A-017, results/p15_phishvn/summary.txt, and the unchanged A-016 numbers in results/p13_phishvn_A016_legacy.

## 1. Why this dataset
The GoEmotions line is limited by data, not by the method: the two rare classes have 635 (disgust) and 658 (fear) rows, so the per-class certificate
is often NC (A-015, p12a). The project is moved to a security domain: the module M07 filters URLs for a user and certifies the error of automatic decisions.
This reframing was decided AFTER seeing GoEmotions results (disclosed in A-016).

## 2. Dataset facts (PhishVN v3.1.1, Mendeley b97hxbxtpd, doi 10.1016/j.dib.2026.113195, CC BY 4.0)
* 53,116 rows; core = gold + silver = 18,997 (after dedupe 18,911); bronze = 34,119 (community feeds, mostly undated), used only as a stress test.
* Class 1 means "domain listed by a Vietnamese anti-fraud feed". Credential phishing is only about 42.5% of defensible positives, therefore the class is
  named **`listed`** in this repository, never "phishing". Datasheet label audit: kappa = 0.609; positive-arm noise 12.1% (mostly bronze); benign noise 4.0%.
* Core `listed` rows are all from NCSC Tin Nhiem Mang and dated 2020-02 .. 2025-02; benign rows are mostly undated registry domains (tinnhiem_*, easy) plus tranco (hard).
* Shortcuts: `.vn` TLD (P(benign | .vn) = 0.991 in the core). Robustness arm `mask_tld` removes the TLD from the model input.
* `attacks/` (386 text lures with a simulated link) is NOT used: the scorer reads URLs only.

## 3. Model input and roles
The scorer reads one column: `url_norm`, after `data.input_normalization` (A-017: scheme and leading `www.` removed). Everything else is metadata for roles and audits.
Rows are grouped by registrable domain (heuristic public-suffix list; documented limitation). No group is split over two roles (asserted in p12 for all 10 seeds).

| Role | Rows | Used for | Salt |
|---|---|---|---|
| `fit` | 60% of official train+val groups | train the scorer | per seed |
| `sel` | 15% | choose the scorer hyper-parameter (log-loss) | per seed |
| `cal` | 25% | calibrate thresholds (Tier S) | per seed |
| `dev` | 50% of official test groups | exploration, ALL numbers in this document | fixed |
| `final` | other 50% of official test groups | **closed** until the freeze; opened once by `p14` | fixed |
| `excluded` | train/val groups whose registrable domain also occurs in test (44 rows) | nothing | |

Seed 0: fit 8,632; cal 3,448; sel 2,476; dev 2,820 (245 listed); final 1,491 (241 listed). Seeds 0-9 change only the pool partition.
**Temporal structure:** calibration `listed` rows are from 2020-2022 (official train/val); `dev`/`final` `listed` rows are from 2023-2025 (official test).
This is the dataset's own protocol, and it is a natural temporal shift.
Known imbalance: the benign halves of `dev` and `final` differ in source mix (huge registry groups); the listed halves are balanced. Report per-stratum.

## 4. Guarantees tested
* **Tier S** (class-conditional conformal): `P(auto wrong | y=k) <= beta_k` under exchangeability within class k. Needs no prior, no eps.
* **Tier E**: upper bound of the deferral rate from an unlabeled target sample (u_size 1000, 20 draws, delta_e 0.05).
* **Tier C is not used** (its label-shift assumption fails: the class-conditional distribution moves with time and source).
* Baselines: marginal conformal, softmax threshold (same risk target on cal), always-auto.

## 5. Exploratory results (dev rows only, 10 partition seeds, scorer char_lr, natural prior)
* Control inside the pool (same distribution, seed 0, `sel` as target): `listed` coverage 0.949 at beta_L = 0.05, i.e. the machinery is valid when exchangeability holds.
* On `dev` (temporal shift): at beta_L = 0.05, beta_B = 0.10 the listed auto-error is **0.187 +- 0.031** (target 0.05; exceeded in 10/10 seeds); defer of listed 0.042; benign auto-error 0.048;
  workload 0.016. At beta_L = 0.02 it is 0.082; at 0.10 it is 0.224-0.340. So the class-conditional guarantee does NOT transfer to the later period.
  The softmax threshold fails equally (0.193); marginal conformal fails worse (0.591). No method meets the target on `listed`; the benign side (beta_B) is met.
* Cause (diagnostics): KS(cal, dev) of P(listed) among listed rows = 0.488; mean P(listed | listed) 0.729 (cal) vs 0.376 (dev). Accuracy on dev 0.939 hides it because listed is 11% of dev.
* Hard negatives: benign:tranco auto-error 0.224; registry benign (tinnhiem_*) <= 0.008.
* `mask_tld = true`: listed auto-error 0.159, defer of listed 0.244, workload 0.142 (the `.vn` shortcut carries much of the signal). `lex_gbm` is worse in workload (0.215).
* Bronze stress (source shift; bronze rows whose registrable domain occurs in the core removed, n = 16,916, all `listed`): Mondrian coverage 0.789 at beta_L = 0.05 (target 0.95).
* [SUPERSEDED by A-017] Tier E covered the true deferral rate in 0.790 of 1,600 cells. This was a bug (unshuffled sample); corrected: 0.994 of 1,600 cells.
* A bug found and fixed during this work: the first `mask_tld` implementation was a no-op (scheme prefix); all numbers above use the fixed version.

## 6. What can and cannot be claimed
Allowed: under natural temporal and source shift, a calibrated class-conditional guarantee fails for the `listed` class, quantified; the module detects the failure
only through diagnostics (KS), and NC / fail-safe protects only against too few labels, not against drift.
Not allowed: any claim about adaptive attackers, concept drift in general, fraud detection in general, or "phishing" detection; any claim that CTD already repairs the failure; novelty (literature check pending).

## 7. Open decisions for the author (before A-016 is frozen)
1. Headline: (a) "certified deferral with diagnosed drift failure" (a negative-result paper) or (b) a shift-aware extension (e.g. calibrate on the most recent rows, recency-weighted conformal)
   chosen on `dev` only and then confirmed once on `final`. Any (b) is post-hoc and must be written into A-016 before `final` is opened.
2. Whether the second domain is GoEmotions (Tier S/E/C secondary) or nothing.
3. The primary endpoint set is in the config (`primary` block); changing it after the freeze is not allowed.

## 8. Pre-registration items (A-016 must state before any `final` row is read)
Dataset version and hash; roles.csv sha256; primary scorer/mask/beta pair; endpoints; seeds; the dev results above as disclosed prior information;
the fact that aggregate AUCs of a baseline on the official PhishVN test were seen (val 0.905, test 0.976), MeAJOR aggregate statistics were seen, and GoEmotions results were seen;
that the dataset's own test split is the source of `dev`/`final`.
