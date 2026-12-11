"""P1 (EXPLORATORY, plan CTD v3): how much does the number of labeled rare-class rows (disgust, fear) cost in workload?
(1) counts of the K=7 classes per split; (2) planning curve: workload of the calibration-conditional (PAC) two-tier policy as the number of
calibration rows of disgust/fear grows, via the effective level beta_eff(n, beta, delta) of the PAC order statistic.
APPROXIMATION: thresholds are the D_cal empirical quantiles at level 1-beta_eff, evaluated on the U-pool rows (labels used offline only);
compare the n=70 row with the exact PAC numbers of p11 (--pac-delta 0.1). Eval-pool is not touched.
Usage: python scripts/p12a_rare_class_budget.py --logits-dir logits/goemotions/deberta-v3-base"""
import argparse, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
from scipy.stats import beta as B
from functools import lru_cache
from ctd import realdata as R, tiers as T

K, HS, BETA_O, DELTA = 7, [0, 1, 2, 3], 0.20, 0.1

@lru_cache(None)
def eff_level(n, beta, delta):
    """1 - i/(n+1) for the smallest order statistic i whose Beta(i, n+1-i) coverage is >= 1-beta with prob >= 1-delta; 0 if none."""
    lo, hi = 1, n
    if B.sf(1 - beta, n, 1) < 1 - delta: return 0.0
    while lo < hi:                                   # sf is monotone in i
        mid = (lo + hi) // 2
        if B.sf(1 - beta, mid, n + 1 - mid) >= 1 - delta: hi = mid
        else: lo = mid + 1
    return 1 - lo / (n + 1)

def workload(D, betas, Pc, yc):
    q = np.full(K, np.inf)
    for k in range(K):
        if betas[k] > 0: q[k] = np.quantile(np.sort(1 - Pc[yc == k][:, k]), 1 - betas[k], method="higher")
    r = T.class_rates(D["P_utgt"], D["y_tgt"], q, 3, K)
    return float(np.nansum(D["Pcal"] * np.nan_to_num(r["work"])))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--logits-dir", required=True); ap.add_argument("--out", default="results/p12")
    a = ap.parse_args()
    m = json.load(open(os.path.join(ROOT, "data", "manifests", "data_manifest.json")))["goemotions"]["splits"]
    tot = np.zeros(K, int)
    for sp in m.values():
        for n28, c in sp["per_class"].items(): tot[R.EKMAN_ORDER.index(R.GE28_TO_EKMAN[n28])] += c
    Ds = [R.load_seed_data(os.path.join(a.logits_dir, f"seed{s}.npz"), os.path.join(ROOT, "splits"), pool_n=2590) for s in range(10)]
    D0 = Ds[0]; cnt = {k: np.bincount(D0[k], minlength=K).tolist() for k in ("y_dw", "y_dgrid", "y_dcert", "y_tgt")}
    rest = (tot - sum(np.array(v) for v in cnt.values())).tolist()
    ncal = [int((D0["y_dgrid"] == k).sum() + (D0["y_dcert"] == k).sum()) for k in range(K)]
    print("classes:", R.EKMAN_ORDER); print("single-label totals:", tot.tolist()); [print(k, v) for k, v in cnt.items()]
    print("Train+Train_val+Eval (by subtraction):", rest); print("n_cal = D_grid + D_cert:", ncal)
    grid = [70, 100, 150, 200, 300, 500, 635]; rows = []
    print("\nPAC (delta=0.1, union over 4 H classes) workload at the source prior, mean over 10 single models")
    print("softmax-threshold reference (p11, TVD 0): 0.127 / 0.106 / 0.076 ; expectation-mode Mondrian: 0.091 / 0.058 / 0.035")
    print("n_rare  beta_H=0.05  0.10  0.20")
    for n in grid:
        row = []
        for bh in (0.05, 0.10, 0.20):
            w = []
            for D in Ds:
                Pc = np.concatenate([D["P_dgrid"], D["P_dcert"]]); yc = np.concatenate([D["y_dgrid"], D["y_dcert"]])
                betas = np.full(K, BETA_O)
                for k in HS: betas[k] = eff_level(n if k in (1, 2) else ncal[k], bh, DELTA / len(HS))
                w.append(workload(D, betas, Pc, yc))
            row.append(float(np.mean(w)))
        rows.append(dict(n_rare=n, work_beta005=row[0], work_beta010=row[1], work_beta020=row[2]))
        print(f"{n:>6}  {row[0]:.4f}      {row[1]:.4f} {row[2]:.4f}")
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(totals=tot.tolist(), counts=cnt, rest=rest, ncal=ncal, curve=rows), open(os.path.join(a.out, "rare_class_budget.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
