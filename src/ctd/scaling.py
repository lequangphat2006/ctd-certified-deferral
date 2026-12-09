#!/usr/bin/env python3
"""
Synthetic scaling studies for Phase 0 (exploratory; see docs/PHASE0_FINDINGS.md).

    python -m ctd.scaling grid      --out results/phase0/scaling.json     # NC rate vs K and cost matrix
    python -m ctd.scaling diagnose  --out results/phase0/cost_effect.json # why C0 vs C2 differ at K=14

Everything is deterministic (seeds derived from MASTER_SEED, K and the cost index).
Fixed sizes: D_w=2000, D_grid=2000, D_cert=3000, U-pool=1000, n_U=1000; accuracy tuned to ~0.85;
chi-squared-free: only the setting TVD=0.2, shape=random, rule gamma=0.5 is used.
"""
import argparse
import json
import time

import numpy as np

from . import phase0 as P

COSTS = ("C0", "C1", "C2")
PLAN = {"C1": [7, 10, 14, 16, 20, 24, 28, 50, 77], "C0": [14, 20, 28], "C2": [14, 20, 28]}


def tune_world(K, d=None, n_high=None, target_acc=0.85):
    """Bisection on the class-mean scale so that the Bayes classifier has ~target accuracy."""
    d = d or max(10, int(0.6 * K))
    n_high = n_high or max(2, K // 10)
    lo, hi = 0.2, 2.0
    for _ in range(14):
        sep = (lo + hi) / 2
        P.WORLDS["T"] = dict(K=K, d=d, sep=sep, n_high=n_high, n_w=2000, n_grid=2000, n_cert=3000,
                             n_pool=1000, n_U=1000, kmax=3 if K <= 14 else 5,
                             eval_per_class=max(150, 40000 // K))
        w = P.World("T")
        rng = np.random.default_rng(3)
        Ph, y = w.draw_source(4000, rng)
        acc = float((Ph.argmax(1) == y).mean())
        if acc > target_acc:
            hi = sep
        else:
            lo = sep
    return w, acc


def run_point(K, cost, reps, boot):
    w, acc = tune_world(K)
    rng = np.random.default_rng([P.MASTER_SEED, 31, K, COSTS.index(cost)])
    R = [P.replicate(w, cost, 0.2, "random", "gamma0.5", rng, boot) for _ in range(reps)]
    kept = [r for r in R if not r["dropped"]]
    nc = lambda m: float(1 - np.mean([r[m]["certified"] for r in kept])) if kept else None
    eh = float(np.median([r["eps_hat"] for r in R]))
    rs = float(np.median([r["r_star"] for r in R]))
    return dict(K=K, cost=cost, acc=round(acc, 3), reps=reps, kept=len(kept), eps_hat=round(eh, 3),
                r_star=round(rs, 3), half_B_eps=round(0.5 * P.BMAX * eh, 3),
                frac_B2eps_ge_rstar=round(float(np.mean([0.5 * P.BMAX * r["eps_hat"] >= r["r_star"] for r in kept])), 2) if kept else None,
                nc_adapt=nc("adapt"), nc_oracle=nc("oracle"),
                violations_adapt=int(sum(r["adapt"].get("violation", False) for r in kept)))


def grid(out, reps=25, boot=60, costs=None):
    res, t0 = [], time.time()
    for cost, Ks in PLAN.items():
        if costs and cost not in costs:
            continue
        for K in Ks:
            r = run_point(K, cost, reps, boot)
            res.append(r)
            print(cost, K, {k: r[k] for k in ("eps_hat", "r_star", "nc_adapt", "nc_oracle")},
                  "(%.0fs)" % (time.time() - t0), flush=True)
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1)


def diagnose(out, K=14, reps=40, boot=60):
    """Compare the policies/losses behind C0 vs C1 vs C2 at fixed K (oracle weights, certified runs only)."""
    w, acc = tune_world(K)
    rows = {}
    for cost in COSTS:
        rng = np.random.default_rng([P.MASTER_SEED, 32, K, COSTS.index(cost)])
        R = [P.replicate(w, cost, 0.2, "random", "gamma0.5", rng, boot) for _ in range(reps)]
        kept = [r for r in R if not r["dropped"]]
        cert = [r["oracle"] for r in kept if r["oracle"]["certified"]]
        med = lambda key, src: float(np.median([x[key] for x in src])) if src else None
        rows[cost] = dict(
            K=K, reps=reps, nc_adapt=float(1 - np.mean([r["adapt"]["certified"] for r in kept])),
            nc_oracle=float(1 - np.mean([r["oracle"]["certified"] for r in kept])),
            median_R_oracle=float(np.median([r["R_oracle"] for r in kept])),
            median_r_star=float(np.median([r["r_star"] for r in kept])),
            oracle_certified_median_true_defer_rate=med("defer", cert),
            oracle_certified_median_sdZ=med("sdZ", cert),
            oracle_certified_median_meanZ=med("meanZ", cert),
            oracle_certified_median_EB_excess=float(np.median([x["Uhat"] - x["meanZ"] for x in cert])) if cert else None)
        print(cost, rows[cost], flush=True)
    json.dump(rows, open(out, "w", encoding="utf-8"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["grid", "diagnose"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=25)
    ap.add_argument("--boot", type=int, default=60)
    ap.add_argument("--costs", nargs="*", default=None, help="subset of C0 C1 C2 (grid only)")
    a = ap.parse_args()
    grid(a.out, a.reps, a.boot, a.costs) if a.cmd == "grid" else diagnose(a.out, reps=max(a.reps, 40), boot=a.boot)


if __name__ == "__main__":
    main()
