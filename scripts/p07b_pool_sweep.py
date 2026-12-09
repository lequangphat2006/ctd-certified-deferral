r"""P0.7b - sensitivity sweep over the size of the real target pool (SENSITIVITY ANALYSIS, not a main result).

Why this exists: the external review pointed out that raising U after seeing NC is a post-hoc change. It is therefore run
as a labelled sensitivity analysis (planned amendment A-009) and draws ONLY on real, distinct target rows:
the primary U-pool (1,000 rows) plus the extra rows `U_ext` (about 1,590 rows left in the official test data after the Eval-pool).
Nested prefixes are used, so pool_n = 1000 reproduces the primary P0.7 run exactly. Sizes beyond the number of distinct rows are refused
(resampling the same rows would not add information; that was the error of the retracted "U = 5000" analysis).
The Eval-pool is not used.

Output: eps_hat and eps_star per pool size (the feasibility curve of Proposition 2), median over seeds.

WINDOWS (PowerShell, from the repo root, venv active):
    python scripts\p07b_pool_sweep.py --logits-dir logits\goemotions\deberta-v3-base
    python scripts\p07b_pool_sweep.py --logits-dir logits\goemotions\deberta-v3-base --sizes 1000 1500 2000 2590 --n-boot 200
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ctd import realdata as R  # noqa: E402
import p07_feasibility as F7  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logits-dir", default=os.path.join(ROOT, "logits", "goemotions", "deberta-v3-base"))
    ap.add_argument("--splits", default=os.path.join(ROOT, "splits"))
    ap.add_argument("--sizes", type=int, nargs="+", default=[1000, 1500, 2000, 2590])
    ap.add_argument("--n-boot", type=int, default=F7.DEFAULT_BOOT)
    ap.add_argument("--tvds", type=float, nargs="+", default=[0.0, 0.2])
    ap.add_argument("--costs", nargs="+", default=["C0", "C1", "C2"])
    ap.add_argument("--rules", nargs="+", default=["gamma0.5"])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "p07b_pool_sweep"))
    a = ap.parse_args()
    files = [f for f in sorted(glob.glob(os.path.join(a.logits_dir, "seed*.npz")), key=R.parse_seed) if not f.endswith("_eval.npz")]
    if not files:
        sys.exit("no seed*.npz found")
    rows = []
    for n in a.sizes:
        print(f"=== pool = {n} distinct real target rows ===", flush=True)
        for f in files:
            try:
                rr = F7.run_seed(f, a.splits, u_size=n, n_boot=a.n_boot, tvds=tuple(a.tvds), shapes=("random",),
                                 costs=tuple(a.costs), rules=F7.parse_rules(a.rules), pool_n=n, quiet=True)
            except RuntimeError as e:
                sys.exit(f"STOP: {e}\nOnly real, distinct target rows are allowed (no resampling to inflate the pool).")
            for r in rr:
                r["pool_n"] = n
            rows += rr
    print("\nPOOL SWEEP (medians over seeds; CERT = CTD certified)  [sensitivity analysis, A-009]")
    print(f"{'cost':<5}{'tvd':<5}{'rule':<9}{'pool':>6} {'n':>3} {'CERT':>7} {'med eps_hat':>12} {'med eps*':>9}")
    for cost in a.costs:
        for tvd in a.tvds:
            for rule in a.rules:
                for n in a.sizes:
                    g = [r for r in rows if r["cost"] == cost and r["tvd"] == tvd and r["rule"] == rule and r["pool_n"] == n]
                    live = [r for r in g if r["status"] != "DROPPED"]
                    cert = sum(r["status"] == "CERTIFIED" for r in live)
                    print(f"{cost:<5}{tvd:<5.1f}{rule:<9}{n:>6} {len(g):>3} {cert:>4}/{len(live):<2} "
                          f"{F7._med([r['eps_hat'] for r in g]):>12.3f} {F7._med([r.get('eps_star') for r in live]):>9.3f}")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "pool_sweep.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)
    keys = sorted({k for r in rows for k in r})
    with open(os.path.join(a.out, "pool_sweep.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("saved to", a.out)
