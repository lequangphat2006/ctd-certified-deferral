# P0.7 findings: seed 0 PILOT (exploratory, 1 seed; NOT a result)

Status (A-011): one model seed, U = 1000, bootstrap 500. Replace with the 10-seed findings (template: `P07_FINDINGS_TEMPLATE.md`).

- Setup: DeBERTa-v3-base, K = 7, seed 0, real U-pool. All 60 CTD rows were NC at U = 1000; the gate was NO-GO for all four r* rules.
- A3 coverage (eps_hat >= eps_true) was 48/60 = 0.80, below the 0.96 the theory needs. eps_hat (about 0.22) is large; eps_star was mostly "none" at TVD >= 0.2.
- Pool sweep (sensitivity, A-009, post-hoc): eps_hat fell from 0.219 to about 0.141 at 2590 distinct rows; only C2 / gamma0.5 / TVD 0 certified at 2590. One seed, one cell: an observation, not a rule-selection argument.
- Observation, not proof: under shift (TVD >= 0.2) nothing certified even with eps = 0 on this seed. A plausible cause is the Empirical-Bernstein width on D_cert, but this was not tested. Pool size changes eps_hat, not the D_cert width. Wider claims ("proves", "validates the need for WSR") are NOT supported yet.
- Next: 10 seeds, `run.ps1 p07`, `run.ps1 p07c`, then A-012 / A-013.
