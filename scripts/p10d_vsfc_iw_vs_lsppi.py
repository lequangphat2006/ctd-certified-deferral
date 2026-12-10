"""IW-EB (v2) vs LS-PPI (v3) on real Vietnamese logits (UIT-VSFC, K=3), same cells, rigorous U split (EXPLORATORY, A-014).
r* from the oracle rules of the v2 protocol (computed on the full-U scenario). eps_mult=1.0 (no p07c calibration done for VSFC).
Usage: python scripts/p10d_vsfc_iw_vs_lsppi.py --peft PATH [--rank 8] [--model xlmr]"""
import argparse, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np
from ctd import lsppi as L, phase0 as P, realdata as R, vsfc
import p10_lora_rank_bridge as B
from p09_lsppi_feasibility import draw_U

def run_file(path, u_total=1000, n_boot=100):
    D = vsfc.make_D(path); K = 3; kmax = 3; nA = u_total // 2; rows = []
    for tvd in (0.0, 0.2, 0.4):
        for shape in (("random",) if tvd == 0 else ("random", "tail_boost")):
            scF = R.make_scenario(D, tvd, shape, u_total, n_boot); scA = R.make_scenario(D, tvd, shape, nA, n_boot)
            U_B = D["P_utgt"][draw_U(D, scA["pi_t"], nA, np.random.default_rng([P.MASTER_SEED, D["seed_idx"], int(tvd * 100), 55]))]
            pi_hat = D["Pcal"] * scA["w_hat"]; pi_hat /= pi_hat.sum()
            for cost in ("C1", "C2"):
                Lbar = P.build_cost(K, D["H"], cost); Ror = R.oracle_risk(D, scF, Lbar, kmax)
                front = L.pareto_order(L.build_candidates(D, scA["w_hat"], pi_hat, scA["eps_hat"], U_B, Lbar, kmax))
                for rule in R.RSTAR_RULES:
                    r = R.r_star_from_rule(Ror, rule)
                    if r >= P.C_D: continue
                    n, last = L.fixed_sequence(front, r)
                    iw = R.certify(D, scF["w_hat"], scF["eps_hat"], "adapt", Lbar, r, kmax)["certified"]
                    rows.append(dict(seed=D["seed_idx"], tvd=tvd, shape=shape, cost=cost, rule=R.rule_name(rule), r_star=float(r), ls=bool(n > 0), iw=bool(iw)))
    return rows

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--peft", required=True); ap.add_argument("--rank", type=int, default=8); ap.add_argument("--model", default="xlmr")
    ap.add_argument("--out", default="results/p10"); a = ap.parse_args()
    fs = [f for f in B.select(a.peft, a.model, set(range(200, 216)) if a.model == "xlmr" else set(range(300, 316))) if f"__r{a.rank}__" in f]
    rows = []; t0 = time.time()
    for f in fs: rows += run_file(f); print(f"  {os.path.basename(f)} {time.time()-t0:.0f}s", flush=True)
    json.dump(rows, open(os.path.join(a.out, f"iw_vs_lsppi_{a.model}_r{a.rank}.json"), "w"))
    print(f"\n{a.model} rank {a.rank}: cells certified / evaluated")
    for rule in sorted({r['rule'] for r in rows}):
        for tvd in sorted({r['tvd'] for r in rows}):
            s = [r for r in rows if r['rule'] == rule and r['tvd'] == tvd]
            print(f"  {rule:9s} tvd {tvd}: LS-PPI {sum(r['ls'] for r in s):3d}/{len(s):3d}   IW {sum(r['iw'] for r in s):3d}/{len(s):3d}")
    print(f"  TOTAL LS-PPI {sum(r['ls'] for r in rows)}/{len(rows)}   IW {sum(r['iw'] for r in rows)}/{len(rows)}")

if __name__ == "__main__":
    main()
