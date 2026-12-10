"""P0.7' (EXPLORATORY, A-014): feasibility of the LS-PPI certificate vs the IW-EB certificate on real logits.
Never touches the Eval-pool.  For each seed x scenario x cost x r*-rule: certified? (fixed sequence over the Pareto
frontier) and the certified deferral rate.  The unlabeled target budget U is split 50/50 into part A (w_hat, pi_hat,
eps_hat) and part B (mean of h), so the guarantee is rigorous given A3.
Usage: python scripts/p09_lsppi_feasibility.py --seeds 0-9 --u 1000 --pool 2590 --eps-mult 1.107"""
import argparse, glob, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
from ctd import lsppi as L, phase0 as P, realdata as R

def draw_U(D, pi_t, n, rng):
    K = D["K"]; cls = rng.choice(K, size=n, p=pi_t); idx = np.empty(n, int)
    for c in range(K):
        pos = np.where(cls == c)[0]
        if len(pos): idx[pos] = rng.choice(np.where(D["y_tgt"] == c)[0], size=len(pos), replace=True)
    return idx

def one_seed(args):
    path, u_total, pool, mult, n_boot, tvds = args
    D = R.load_seed_data(path, os.path.join(ROOT, "splits"), pool_n=pool); K = D["K"]; kmax = R.kmax_for(K); rows = []
    nA = u_total // 2
    for tvd in tvds:
        for shape in (("random",) if tvd == 0 else ("random", "tail_boost")):
            scF = R.make_scenario(D, tvd, shape, u_total, n_boot, eps_mult=mult)            # full U: oracle risk + IW baseline
            scA = R.make_scenario(D, tvd, shape, nA, n_boot, eps_mult=mult)                 # part A
            rngB = np.random.default_rng([P.MASTER_SEED, D["seed_idx"], int(tvd * 100), 77, u_total])
            U_B = D["P_utgt"][draw_U(D, scA["pi_t"], nA, rngB)]
            pi_hat = D["Pcal"] * scA["w_hat"]; pi_hat /= pi_hat.sum()
            for cost in ("C1", "C2"):
                Lbar = P.build_cost(K, D["H"], cost); Ror = R.oracle_risk(D, scF, Lbar, kmax)
                cands = L.build_candidates(D, scA["w_hat"], pi_hat, scA["eps_hat"], U_B, Lbar, kmax)
                front = L.pareto_order(cands)
                for rule in R.RSTAR_RULES:
                    r = R.r_star_from_rule(Ror, rule)
                    if r >= P.C_D: continue
                    n_pass, last = L.fixed_sequence(front, r)
                    iw = R.certify(D, scF["w_hat"], scF["eps_hat"], "adapt", Lbar, r, kmax)["certified"]
                    rows.append(dict(seed=D["seed_idx"], u=u_total, pool=pool, tvd=tvd, shape=shape, cost=cost, rule=R.rule_name(rule),
                                     r_star=round(float(r), 4), eps_hat=round(scA["eps_hat"], 4), eps_true=round(scA["eps_true"], 4),
                                     ls_certified=bool(n_pass > 0), n_passed=n_pass, defer_hat=(last["defer_hat"] if last else None),
                                     ub=(last["ub"] if last else None), lowest_ub=round(front[0]["ub"], 4) if front else None,
                                     margin_first=round(float(r - front[0]["ub"]), 4), iw_certified=bool(iw)))
    return rows

def parse_seeds(s):
    a, _, b = s.partition("-"); return list(range(int(a), int(b) + 1)) if b else [int(a)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-9"); ap.add_argument("--u", type=int, default=1000); ap.add_argument("--pool", type=int, default=2590)
    ap.add_argument("--eps-mult", type=float, default=1.107); ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1)); ap.add_argument("--out", default="results/p09")
    ap.add_argument("--logits-dir", default=os.path.join(ROOT, "logits", "goemotions", "deberta-v3-base"))
    a = ap.parse_args(); t0 = time.time()
    files = [os.path.join(a.logits_dir, f"seed{s}.npz") for s in parse_seeds(a.seeds)]
    jobs = [(f, a.u, a.pool, a.eps_mult, a.n_boot, (0.0, 0.2, 0.4)) for f in files]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(one_seed, jobs): rows += r; print(f"  seed done, {len(rows)} rows, {time.time()-t0:.0f}s", flush=True)
    os.makedirs(a.out, exist_ok=True); tag = f"goemotions_u{a.u}_pool{a.pool}"
    json.dump(dict(args=vars(a), rows=rows), open(os.path.join(a.out, tag + ".json"), "w"), indent=1)
    print(f"\nLS-PPI vs IW  (U={a.u}, pool={a.pool}, eps_mult={a.eps_mult}); cells: certified / evaluated")
    for rule in sorted({r['rule'] for r in rows}):
        for tvd in sorted({r['tvd'] for r in rows}):
            s = [r for r in rows if r['rule'] == rule and r['tvd'] == tvd]
            print(f"  {rule:9s} tvd {tvd}: LS-PPI {sum(r['ls_certified'] for r in s):3d}/{len(s):3d}   IW {sum(r['iw_certified'] for r in s):3d}/{len(s):3d}")
if __name__ == "__main__":
    main()
