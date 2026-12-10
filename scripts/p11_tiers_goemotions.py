"""Two-tier guarantees on GoEmotions-7 (EXPLORATORY, A-015 draft). Model: A = trained on GoEmotions only (10 seeds + their ensemble).
Never touches the Eval-pool: the 'target' rows are the U-pool (labeled offline only to MEASURE the guarantees).
Methods: mondrian (Tier S), marginal conformal, label-shift-weighted conformal (needs w_hat), softmax threshold tuned on D_cal.
Usage: python scripts/p11_tiers_goemotions.py --logits-dir PATH --seeds 0-9"""
import argparse, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
from ctd import phase0 as P, realdata as R, tiers as T

BETA_H = (0.05, 0.10, 0.20); BETA_O = 0.20; SCEN = ((0.0, "random"), (0.2, "random"), (0.2, "tail_boost"), (0.4, "tail_boost")); U_SIZE = 1000

def load(logits_dir, seeds, pool):
    Ds = [R.load_seed_data(os.path.join(logits_dir, f"seed{s}.npz"), os.path.join(ROOT, "splits"), pool_n=pool) for s in seeds]
    for d in Ds[1:]:
        assert (d["y_dcert"] == Ds[0]["y_dcert"]).all() and (d["y_tgt"] == Ds[0]["y_tgt"]).all() and (d["y_dgrid"] == Ds[0]["y_dgrid"]).all()
    E = dict(Ds[0]); E["seed_idx"] = 100
    for k in ("P_dw", "P_dgrid", "P_dcert", "P_utgt"): E[k] = np.mean([d[k] for d in Ds], 0)
    E["Pcal"] = E["P_dw"].mean(0); E["name"] = "ensemble"
    return Ds, E

def soft_threshold(P_cal, y_cal, H, beta):
    """smallest t such that max_{k in H} empirical auto-error on D_cal <= beta (auto iff max p >= t; else defer)."""
    conf = P_cal.max(1); pred = P_cal.argmax(1)
    for t in np.unique(np.round(conf, 4)):
        auto = conf >= t
        if max((((auto & (pred != k)))[y_cal == k]).mean() for k in H) <= beta: return float(t)
    return 1.01

def evaluate(D, scen, bh, K, kmax, H, pac=None):
    Pc = np.concatenate([D["P_dgrid"], D["P_dcert"]]); yc = np.concatenate([D["y_dgrid"], D["y_dcert"]])
    Pt, yt = D["P_utgt"], D["y_tgt"]; pi_t = scen["pi_t"]; beta = np.full(K, BETA_O); beta[H] = bh
    out = {}
    def rates(q): return T.class_rates(Pt, yt, q, kmax, K)
    q_m = T.mondrian_thresholds(Pc, yc, beta) if pac is None else T.mondrian_thresholds_pac(Pc, yc, beta, pac / len(H))
    q_g = T.marginal_threshold(Pc, yc, bh)
    q_w = T.marginal_threshold(Pc, yc, bh, weights=(scen["w_hat"])[yc])
    for name, q in (("mondrian", q_m), ("marginal", q_g), ("weighted", q_w)):
        r = rates(q); out[name] = dict(Hworst=float(np.nanmax(r["auto_err"][H])), Hcov_min=float(np.nanmin(r["cov"][H])), marg_cov=float(np.nansum(pi_t * np.nan_to_num(r["cov"]))),
                                       work=float(np.nansum(pi_t * np.nan_to_num(r["work"]))), auto=float(np.nansum(pi_t * np.nan_to_num(r["auto"]))), defer=float(np.nansum(pi_t * np.nan_to_num(r["defer"]))))
    t = soft_threshold(Pc, yc, H, bh); auto = Pt.max(1) >= t; pred = Pt.argmax(1)
    ae = np.array([((auto & (pred != k))[yt == k]).mean() for k in range(K)])
    out["softmax"] = dict(Hworst=float(ae[H].max()), Hcov_min=float("nan"), marg_cov=float("nan"), work=float(P.C_D * np.sum([pi_t[k] * (~auto[yt == k]).mean() for k in range(K)])),
                          auto=float(np.sum([pi_t[k] * auto[yt == k].mean() for k in range(K)])), defer=float(np.sum([pi_t[k] * (~auto[yt == k]).mean() for k in range(K)])))
    # Tier E: UB on the target workload from the unlabeled sample
    U_P = Pt[scen["idxU"]]; ub, pt = T.tier_e_upper(U_P, q_m, kmax, 0.05)
    out["tierE"] = dict(ub=ub, point=pt, truth=out["mondrian"]["work"], covered=bool(ub >= out["mondrian"]["work"]))
    return out

def parse(s):
    a, _, b = s.partition("-"); return list(range(int(a), int(b) + 1)) if b else [int(a)]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--logits-dir", required=True); ap.add_argument("--seeds", default="0-9"); ap.add_argument("--pool", type=int, default=2590)
    ap.add_argument("--out", default="results/p11"); ap.add_argument("--pac-delta", type=float, default=None); a = ap.parse_args()
    Ds, E = load(a.logits_dir, parse(a.seeds), a.pool); K = E["K"]; kmax = R.kmax_for(K); H = E["H"]; rows = []
    print("H =", list(H), "| acc single", round(np.mean([d["acc_tgt"] for d in Ds]), 3), "ens", round(float((E["P_utgt"].argmax(1) == E["y_tgt"]).mean()), 3), "| classes in target pool", np.bincount(E["y_tgt"]))
    for tag, D in [(f"seed{d['seed_idx']}", d) for d in Ds] + [("ensemble", E)]:
        for tvd, shape in SCEN:
            scen = R.make_scenario(D, tvd, shape, U_SIZE, 10)
            for bh in BETA_H:
                for meth, v in evaluate(D, scen, bh, K, kmax, H, a.pac_delta).items(): rows.append(dict(model=tag, tvd=tvd, shape=shape, beta_h=bh, method=meth, **v))
    os.makedirs(a.out, exist_ok=True); json.dump(rows, open(os.path.join(a.out, "tiers_goemotions%s.json" % ("" if a.pac_delta is None else "_pac%g" % a.pac_delta)), "w"), indent=1)
    def agg(model_filter, tvd, shape, bh, meth, key):
        v = [r[key] for r in rows if model_filter(r["model"]) and r["tvd"] == tvd and r["shape"] == shape and r["beta_h"] == bh and r["method"] == meth]; return np.mean(v), len(v)
    for (tvd, shape) in ((0.0, "random"), (0.2, "tail_boost"), (0.4, "tail_boost")):
        print(f"\n=== TVD {tvd} {shape}; mean over seeds (single models) | ensemble in []  ===")
        print("beta_H method      worst-H auto-err | marginal cov | auto  defer | workload")
        for bh in BETA_H:
            for meth in ("mondrian", "marginal", "weighted", "softmax"):
                f = lambda m, key: agg(lambda x: x != "ensemble" if m == "s" else x == "ensemble", tvd, shape, bh, meth, key)[0]
                print(f" {bh:.2f}  {meth:9s}   {f('s','Hworst'):.3f} [{f('e','Hworst'):.3f}] | {f('s','marg_cov'):.3f} | {f('s','auto'):.2f} {f('s','defer'):.2f} | {f('s','work'):.4f} [{f('e','work'):.4f}]")
    for bh in BETA_H:
        m = [r for r in rows if r["method"] == "mondrian" and r["beta_h"] == bh and r["model"] != "ensemble" and (r["tvd"], r["shape"]) == (0.0, "random")]
        print(f"mondrian beta_H={bh}: seeds whose worst-H auto-error exceeds beta_H (single measurement on small target classes): {sum(r['Hworst'] > bh for r in m)}/{len(m)}")
    te = [r for r in rows if r["method"] == "tierE"]
    print("\nTier E: UB covers the true target workload in", sum(r["covered"] for r in te), "/", len(te), "cells; mean UB-point gap", round(float(np.mean([r["ub"] - r["point"] for r in te])), 4))

if __name__ == "__main__":
    main()
