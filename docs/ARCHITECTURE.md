# Architecture of the repository (v4, module layout)

CTD is module **M07** of the Adaptive Modular Intelligence System (architecture v0.1, section 4.3). The repository is organised so that every
folder has ONE responsibility and the guarantee layer never sees a dataset or a model.

```
adapters/  dataset -> table + roles          (no models, no guarantees)
scorers/   strings/features -> probabilities (no guarantees, no roles)
contract + m07   ScoreSet -> certificate -> decisions   (the module; sees ONLY probabilities, labels, ids)
experiments/     wiring: adapter + scorer + m07 + metrics (the only place that mixes them)
scripts/         thin command-line entry points (arguments, file I/O, hash checks)
```

| Path | Responsibility | May import | Must NOT |
|---|---|---|---|
| `src/ctd/contract.py` | `MODULE_CONTRACT` (inputs, assumptions, failure modes) and `ScoreSet`, the only object that crosses into the module | numpy | import a scorer or adapter |
| `src/ctd/m07.py` | `certify` (class-conditional thresholds + status CERTIFIED/NC), `decide` (actions, Tier E workload bound, fail-safe), `audit_record` | contract, tiers | read data files, fit models |
| `src/ctd/tiers.py` | the statistics: Mondrian / PAC thresholds, prediction sets, actions, Tier E bound | numpy, scipy | know about datasets |
| `src/ctd/lsppi.py`, `ctd/shift.py`, `ctd/policy.py`, ... | v3 aggregate (Tier C) machinery, kept for GoEmotions | numpy | be used for PhishVN (its label-shift assumption fails there) |
| `src/ctd/adapters/phishvn.py` | read PhishVN, dedupe, registrable-domain groups, deterministic roles `fit/cal/sel/dev/final/excluded`, audits | pandas | import sklearn or `tiers` |
| `src/ctd/scorers/url_char.py` | URL-string models (char TF-IDF + LR, lexical + GBM), model selection on `sel` only | sklearn | see labels of `cal`/`dev`/`final` |
| `src/ctd/experiments/phishvn.py` | one partition x scorer x mask run; baselines (marginal conformal, softmax threshold, always-auto); strata; diagnostics; the guard that keeps `final` closed | all of the above | open `final` without `allow_final=True` |
| `src/ctd/realdata.py`, `ctd/data_*.py` | GoEmotions / UIT-VSFC logits (v3 line) | | be changed (A-016: legacy files stay where AMENDMENTS refers to them) |
| `scripts/p12..p14` | PhishVN: roles, dev analysis, freeze, one-time final | src | contain statistics |
| `scripts/p00..p11`, `scripts/windows/` | earlier phases; paths are cited by AMENDMENTS and are never moved | | |
| `configs/` | frozen parameters; the v4 file is `ctd_config_v4_phishvn.yaml` | | |
| `splits/` | role files + SHA256 (no URL text) | | |
| `results/` | outputs with provenance (`results/README.md`) | | contain URL text or PII |
| `docs/` | protocol, method, contract, literature check, findings | | |
| `AMENDMENTS.md` | immutable log (append only) | | be edited retroactively |
| `data/raw/` | datasets, git-ignored (never published here) | | |

## Dependency rule
`adapters -> (table)`, `scorers -> (probabilities)`, `experiments -> adapters + scorers + m07`, `m07 -> contract + tiers`.
Nothing under `m07/contract/tiers` may import `adapters`, `scorers` or `experiments`. A new domain (email, SMS, transaction) is added by writing one
adapter and one scorer; `m07` is unchanged. This is what "module" means here.

## The module contract (M07-CTD, `contract.py`)
* Input: `ScoreSet(ids, P[n,K], y, classes, role, group, meta)`. `P` rows sum to 1; ids unique; calibration rows must have labels.
* Output: a certificate (`status`, per class `n_cal`, `beta`, threshold, `thresholds_sha256`) and decisions (`auto/short/defer`, rates, Tier E workload upper bound).
* Guarantee (Tier S): P(auto action wrong | true class k) <= beta_k, **provided** target rows of class k are exchangeable with the calibration rows of class k.
* Failure modes declared in the contract: (1) a class has too few calibration rows -> status NC -> everything is deferred (fail-safe);
  (2) exchangeability fails (temporal, source, adversarial shift) -> the guarantee does not hold; PhishVN dev shows this in numbers; (3) labels in `cal` are noisy.
* K = 2: `kmax = 1`; a set of size 0 or 2 means defer; there is no shortlist. Workload = deferral rate.

## Legacy -> role map (nothing was moved)
`p07*`, `p08_freeze`, `p09*`, `p10*`, `p11`: v3 GoEmotions/VSFC experiments (exploratory, Eval-pool closed). They are *experiments/scripts* in the vocabulary above;
the folder names are historical. New code goes into the layout above.

**A-017 note.** `adapters.model_text` is the single place that decides what string a scorer reads (TLD mask, then scheme/www removal). `m07` certificates carry `status_meaning` and `scope` (CERTIFIED = enough calibration labels, not a drift check) and `m07.drift_report` is a diagnostic. `experiments.run_temporal_control` and `scripts/p15_phishvn_diagnostics.py` use only fit/sel/cal/dev rows.
