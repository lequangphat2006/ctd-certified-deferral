"""LoRA-rank bridge (EXPLORATORY, A-014): does the *certified deferral* of a classifier depend on the LoRA rank?
Runs the LS-PPI certificate on every logits file of the rank audit (UIT-VSFC, K=3, XLM-R and PhoBERT),
for a fixed pre-declared grid of absolute target risks r*, so ranks are compared on the SAME guarantee.
Per file and scenario: lowest certified upper bound (min_ub), certified deferral rate at each r*, accuracy, NLL.
Usage: python scripts/p10_lora_rank_bridge.py --peft /path/to/peft-rank-audit --model xlmr|phobert [--max-files N]"""
import argparse, glob, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
from ctd import lsppi as L, phase0 as P, realdata as R, vsfc

R_STAR = (0.04, 0.045, 0.05, 0.06)             # pre-declared absolute risk targets (cost C2, H={negative}); chosen from the pilot range of min_ub (0.037-0.059)
SCEN = ((0.0, "random"), (0.2, "tail_boost"), (0.4, "tail_boost"))
U_TOTAL, REPS, N_BOOT = 1000, 3, 100
PHO_LR = {1: '0.0005', 4: '0.0005', 8: '0.0001', 16: '0.0001', 32: '0.0001'}

def draw_U(D, pi_t, n, rng):
    K = D["K"]; cls = rng.choice(K, size=n, p=pi_t); idx = np.empty(n, int)
    for c in range(K):
        pos = np.where(cls == c)[0]
        if len(pos): idx[pos] = rng.choice(np.where(D["y_tgt"] == c)[0], size=len(pos), replace=True)
    return idx

def one_file(path):
    D = vsfc.make_D(path); K = 3; kmax = 3; Lbar = P.build_cost(K, D["H"], "C2"); out = []
    nll = float(-np.log(np.clip(D["P_utgt"][np.arange(len(D["y_tgt"])), D["y_tgt"]], 1e-12, 1)).mean())
    nA = U_TOTAL // 2
    for tvd, shape in SCEN:
        for rep in range(REPS):
            scA = R.make_scenario(D, tvd, shape, nA, N_BOOT, rep=rep, eps_mult=1.0)
            rngB = np.random.default_rng([P.MASTER_SEED, D["seed_idx"], int(tvd * 100), 91, rep])
            U_B = D["P_utgt"][draw_U(D, scA["pi_t"], nA, rngB)]
            pi_hat = D["Pcal"] * scA["w_hat"]; pi_hat /= pi_hat.sum()
            front = L.pareto_order(L.build_candidates(D, scA["w_hat"], pi_hat, scA["eps_hat"], U_B, Lbar, kmax))
            rec = dict(tvd=tvd, shape=shape, rep=rep, eps_hat=scA["eps_hat"], min_ub=front[0]["ub"])
            for r in R_STAR:
                n, last = L.fixed_sequence(front, r); rec[f"cert_{r}"] = int(n > 0); rec[f"defer_{r}"] = last["defer_hat"] if last else None
            out.append(rec)
    m = vsfc.parse_name(path)
    return dict(file=os.path.basename(path), **m, acc=D["acc_tgt"], nll=nll, temp=D["temp"], scen=out)

def select(peft, model, seeds):
    if model == "xlmr": fs = glob.glob(os.path.join(peft, "results", "global", "logits", "R1__*__e6__*.npz"))
    else: fs = glob.glob(os.path.join(peft, "results", "ext", "phobert", "logits", "B1X__*__e6__*.npz")) + glob.glob(os.path.join(peft, "results", "ext", "phobert", "B1X__*__e6__*.npz"))
    fs = [f for f in fs if vsfc.parse_name(f).get("seed") in seeds]
    if model == "phobert":                                  # rank-specific tuned LR of the MJCS study (lr_map_best.json)
        fs = [f for f in fs if f"__lr{PHO_LR[vsfc.parse_name(f)['rank']]}.npz" in f]
    return sorted(set(fs))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--peft", required=True); ap.add_argument("--model", choices=["xlmr", "phobert"], required=True)
    ap.add_argument("--max-files", type=int, default=0); ap.add_argument("--workers", type=int, default=1); ap.add_argument("--out", default="results/p10")
    a = ap.parse_args(); seeds = set(range(200, 216)) if a.model == "xlmr" else set(range(300, 316))
    fs = select(a.peft, a.model, seeds)
    if a.max_files: fs = fs[:a.max_files]
    print(a.model, len(fs), "files", flush=True); t0 = time.time(); rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(one_file, fs): rows.append(r); print(f"  {r['file']} {time.time()-t0:.0f}s", flush=True)
    os.makedirs(a.out, exist_ok=True); json.dump(dict(model=a.model, r_star=R_STAR, u_total=U_TOTAL, reps=REPS, rows=rows), open(os.path.join(a.out, f"bridge_{a.model}.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
