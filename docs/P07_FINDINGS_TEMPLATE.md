# P0.7 findings (fill in AFTER rerunning on corrected logits; copy numbers from results/p07/*.json)

Run: date, logits sha256 prefixes, temperatures per seed (record which logits version was used), n_boot, U size.

1. Model health: accuracy per seed, temperature per seed (flag any outside 0.5-2).
2. A3 coverage: share of rows with eps_hat >= eps_true (theory needs >= 0.96).
3. Per (rule, cost, TVD, shape): CTD certified / n, oracle certified / n (TVD 0: oracle is the unweighted certificate, say so), dropped cells.
4. Bottleneck evidence: median eps_hat vs median eps_star; rows with eps_star = none (nothing to gain from a better shift estimate); NC stage and budget split (EB width, B*beta, kappa*eps_hat).
5. Gate verdict per r* rule (GO / NARROW / NO-GO) and the dropped-cell fraction (A-008 input).
6. Pool sweep (P0.7b, sensitivity): eps_hat and eps_star versus pool size.

Framing rule: NC is a valid outcome. A feasibility map that shows where certification is possible and where it is not (and which term is the bottleneck) is a
publishable result; do not tune settings until a cell turns CERTIFIED.
