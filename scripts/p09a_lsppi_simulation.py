"""Coverage study of the LS-PPI certificate in a synthetic label-shift world (EXPLORATORY, A-014).
Reports, over many replicates, how often ANY frontier candidate has UB < true risk (nominal <= delta_u+delta_c=0.06),
with oracle eps (A3 exact) and with eps inflated/deflated.   Usage: python scripts/p09a_lsppi_simulation.py [--reps 300]"""
import argparse, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "tests"))
import numpy as np
from ctd import lsppi as L, phase0 as P
import test_lsppi as T

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=300); ap.add_argument("--out", default="results/lsppi_sim")
    a = ap.parse_args(); K = T.K; rng = np.random.default_rng(20261210)
    Lbar = P.build_cost(K, [0], "C2"); Lh = P.lbar_h(Lbar); kmax = 3; alphas = np.geomspace(0.02, 0.4, 10)
    res = {}
    for eps_mult, label in ((1.0, "oracle_eps"), (0.5, "eps_half"), (0.0, "eps_zero")):
        bad = 0; marg = []
        for rep in range(a.reps):
            D, PuA, PuB, pi_tgt = T.make_world(rng)
            w = np.ones(K); pi_hat = D["Pcal"] / D["Pcal"].sum(); eps = eps_mult * float(np.abs(pi_hat - pi_tgt).sum())
            c = L.build_candidates(D, w, pi_hat, eps, PuB, Lbar, kmax, 0.03, 0.03, taus=(10.0,), lams=(0.5,), alphas=alphas)
            yg = D["y_dgrid"]; cnt = np.bincount(yg, minlength=K); Pg = P.norm_rows(D["P_dgrid"] * np.minimum(w, 10.0))
            Sg = P.scores(Pg, Lbar, 0.5)
            q = P.weighted_quantiles(Sg[np.arange(len(yg)), yg], pi_hat[yg] / np.maximum(cnt[yg], 1), 1 - alphas)
            Rk = np.zeros((K, len(q)))
            for k in range(K):
                Pk = P.norm_rows(T.model_probs(T.sample_class(k, 20000, rng)) * np.minimum(w, 10.0))
                lk, _ = P.policy_eval(Pk, P.scores(Pk, Lbar, 0.5), q, kmax, Lbar, np.full(len(Pk), k), Lh); Rk[k] = lk.mean(0)
            Rt = pi_tgt @ Rk; by = {round(x["alpha"], 9): x for x in c}
            m = min(by[round(float(al), 9)]["ub"] - Rt[j] for j, al in enumerate(alphas))
            marg.append(m); bad += m < -0.004
        res[label] = dict(violation_rate=bad / a.reps, min_margin_mean=float(np.mean(marg)), reps=a.reps)
        print(label, res[label], flush=True)
    os.makedirs(a.out, exist_ok=True); json.dump(res, open(os.path.join(a.out, "sim.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
