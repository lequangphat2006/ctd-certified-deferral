r"""P0.7c - calibrate the eps_hat multiplier m (input for amendment A-012). NO Eval-pool, no certificate.

For every seed, TVD, shape and replicate it draws a simulated target prior and a U sample from the real target rows
(R.make_scenario), and records eps_raw (cluster bootstrap) and eps_true (known). Then
    m = max(1, q_0.96 of eps_true / eps_raw)   pooled over everything,
which is the rule pre-committed in AMENDMENTS A-011. It also prints coverage per cell before and after applying m.
If any cell is still below 0.90 coverage after m, say so as a limitation (A3 may need another eps_hat procedure).

WINDOWS (PowerShell, repo root, venv active):
    powershell -ExecutionPolicy Bypass -File scripts\windows\run.ps1 p07c
    python scripts\p07c_calibrate_eps.py --logits-dir logits\goemotions\deberta-v3-base --reps 5 --n-boot 500
Writes results\p07c\eps_calibration.json (UTF-8). Cost: n_seeds x 5 cells x reps bootstraps (about 10-25 min for 10 seeds, reps 5).
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from ctd import realdata as R  # noqa: E402

TVDS = (0.0, 0.2, 0.4)
SHAPES = ("random", "tail_boost")


def collect(files, splits, u_size, n_boot, reps):
    rows = []
    for f in files:
        D = R.load_seed_data(f, splits)
        for tvd in TVDS:
            for shape in (("random",) if tvd == 0 else SHAPES):
                for rep in range(reps):
                    sc = R.make_scenario(D, tvd, shape, u_size, n_boot, rep=rep, eps_mult=1.0)
                    rows.append(dict(seed=D["seed_idx"], tvd=tvd, shape=shape, rep=rep, eps_raw=sc["eps_raw"], eps_true=sc["eps_true"]))
        print(f"  seed{D['seed_idx']} done ({len(rows)} rows)", flush=True)
    return rows


def calibrate(rows, q=0.96, floor=0.90):
    raw = np.array([r["eps_raw"] for r in rows])
    tru = np.array([r["eps_true"] for r in rows])
    ratio = tru / np.maximum(raw, 1e-12)
    m = float(max(1.0, np.quantile(ratio, q)))
    out = dict(m=m, n=len(rows), coverage_m1=float((raw >= tru).mean()), coverage_after_m=float((m * raw >= tru).mean()), cells=[])
    for tvd, shape in sorted({(r["tvd"], r["shape"]) for r in rows}):
        idx = [i for i, r in enumerate(rows) if (r["tvd"], r["shape"]) == (tvd, shape)]
        c1, c2 = float((raw[idx] >= tru[idx]).mean()), float((m * raw[idx] >= tru[idx]).mean())
        out["cells"].append(dict(tvd=tvd, shape=shape, n=len(idx), coverage_m1=c1, coverage_after_m=c2,
                                 median_ratio=float(np.median(ratio[idx])), below_floor=bool(c2 < floor)))
    out["any_cell_below_floor"] = any(c["below_floor"] for c in out["cells"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logits-dir", default=os.path.join(ROOT, "logits", "goemotions", "deberta-v3-base"))
    ap.add_argument("--splits", default=os.path.join(ROOT, "splits"))
    ap.add_argument("--u-size", type=int, default=1000)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "p07c"))
    a = ap.parse_args()
    files = [f for f in sorted(glob.glob(os.path.join(a.logits_dir, "seed*.npz")), key=R.parse_seed) if not f.endswith("_eval.npz")]
    if not files:
        sys.exit("no seed*.npz found")
    print(f"P0.7c | seeds={len(files)} U={a.u_size} n_boot={a.n_boot} reps={a.reps} | Eval-pool NOT used")
    rows = collect(files, a.splits, a.u_size, a.n_boot, a.reps)
    res = calibrate(rows)
    print(f"\ncoverage with m = 1: {res['coverage_m1']:.3f} (theory needs >= 0.96)")
    print(f"calibrated m = {res['m']:.3f}  -> coverage {res['coverage_after_m']:.3f}")
    for c in res["cells"]:
        print(f"  tvd {c['tvd']:.1f} {c['shape']:<10} n={c['n']:<3} cov(m=1) {c['coverage_m1']:.2f}  cov(m) {c['coverage_after_m']:.2f}"
              f"  median eps_true/eps_raw {c['median_ratio']:.2f}{'   <-- below 0.90' if c['below_floor'] else ''}")
    if res["any_cell_below_floor"]:
        print("LIMITATION: some cells stay below 0.90 coverage even with m; state it in A-012.")
    os.makedirs(a.out, exist_ok=True)
    p = os.path.join(a.out, "eps_calibration.json")
    json.dump(dict(created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), args=vars(a), result=res, rows=rows,
                   eval_pool_opened=False), open(p, "w", encoding="utf-8"), indent=1)
    print("saved:", p)


if __name__ == "__main__":
    main()
