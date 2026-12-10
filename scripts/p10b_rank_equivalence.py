"""Rank-equivalence analysis of the CTD certificate (EXPLORATORY, A-014), mirroring the MJCS protocol:
paired (by seed) differences vs a reference rank, TOST with a pre-declared margin, bootstrap over seeds, Holm across ranks.
Metrics: accuracy (margin 0.01, as in the MJCS study), certified risk floor min_ub (margin 0.01), certification rate at each
r* (margin 0.20).  Usage: python scripts/p10b_rank_equivalence.py --in results/p10 --ref-rank 8"""
import argparse, json, os
import numpy as np
from scipy.stats import spearmanr

DELTA = {"acc": 0.01, "min_ub": 0.01}
DELTA_CERT = 0.20
B = 10000
PHO_LR = {1: '0.0005', 4: '0.0005', 8: '0.0001', 16: '0.0001', 32: '0.0001'}

def per_file(row, tvd_shape):
    sc = [s for s in row["scen"] if (s["tvd"], s["shape"]) == tvd_shape]
    out = {"acc": row["acc"], "nll": row["nll"], "min_ub": float(np.mean([s["min_ub"] for s in sc]))}
    for k in sc[0]:
        if k.startswith("cert_"): out[k] = float(np.mean([s[k] for s in sc]))
    return out

def holm(p):
    o = np.argsort(p); adj = np.empty(len(p)); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j]); adj[j] = min(1.0, run)
    return adj

def tost(d, delta, rng):
    """bootstrap over seeds; returns mean, 90% CI, TOST p (max of the two one-sided bootstrap tail probabilities)."""
    bs = d[rng.integers(0, len(d), size=(B, len(d)))].mean(1)
    p = max((bs >= delta).mean(), (bs <= -delta).mean())
    return float(d.mean()), float(np.quantile(bs, 0.05)), float(np.quantile(bs, 0.95)), float(max(p, 1.0 / B))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", default="results/p10"); ap.add_argument("--ref-rank", type=int, default=8)
    ap.add_argument("--primary", default="0.2,tail_boost"); a = ap.parse_args(); rng = np.random.default_rng(20261210)
    t, s = a.primary.split(","); prim = (float(t), s); report = {}
    for model in ("xlmr", "phobert"):
        p = os.path.join(a.inp, f"bridge_{model}.json")
        if not os.path.exists(p): continue
        rows = json.load(open(p))["rows"]
        if model == "phobert": rows = [r for r in rows if r["file"].endswith(f"__lr{PHO_LR[r['rank']]}.npz")]
        ranks = sorted({r["rank"] for r in rows}); seeds = sorted({r["seed"] for r in rows})
        M = {(r["rank"], r["seed"]): per_file(r, prim) for r in rows}
        keys = [k for k in next(iter(M.values())).keys() if k in ("acc", "min_ub") or k.startswith("cert_")]
        print(f"\n=== {model}  primary scenario tvd={prim[0]} {prim[1]}; ref rank {a.ref_rank}; {len(seeds)} seeds ===")
        rep = {}
        for key in keys:
            delta = DELTA.get(key, DELTA_CERT); line = []; ps = []; stats = []
            for rk in ranks:
                if rk == a.ref_rank: continue
                common = [sd for sd in seeds if (rk, sd) in M and (a.ref_rank, sd) in M]
                d = np.array([M[(rk, sd)][key] - M[(a.ref_rank, sd)][key] for sd in common])
                stats.append((rk,) + tost(d, delta, rng)); ps.append(stats[-1][-1])
            adj = holm(np.array(ps)); rep[key] = []
            print(f"  {key} (margin {delta}):")
            for (rk, m, lo, hi, pp), pa in zip(stats, adj):
                print(f"    rank {rk:>2} - {a.ref_rank}: diff {m:+.4f}  90%CI [{lo:+.4f},{hi:+.4f}]  TOST p_holm {("<0.0001" if pa <= 5e-4 else format(pa, ".3f"))}  {'EQUIVALENT' if pa < 0.05 else 'not shown equivalent'}")
                rep[key].append(dict(rank=rk, diff=m, lo=lo, hi=hi, p_holm=float(pa)))
        mean_by_rank = {rk: {k: float(np.mean([M[(rk, sd)][k] for sd in seeds if (rk, sd) in M])) for k in ("acc", "min_ub")} for rk in ranks}
        print("  means by rank:", {rk: {k: round(v, 4) for k, v in d.items()} for rk, d in mean_by_rank.items()})
        allf = [per_file(r, prim) for r in rows]
        rho_a = spearmanr([f["acc"] for f in allf], [f["min_ub"] for f in allf])[0]; rho_n = spearmanr([f["nll"] for f in allf], [f["min_ub"] for f in allf])[0]
        print(f"  Spearman over files: min_ub~acc {rho_a:+.2f}, min_ub~NLL {rho_n:+.2f}")
        report[model] = dict(tests=rep, means=mean_by_rank, spearman_acc=float(rho_a), spearman_nll=float(rho_n))
    json.dump(report, open(os.path.join(a.inp, "rank_equivalence.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
