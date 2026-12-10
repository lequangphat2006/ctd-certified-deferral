"""Positive control for the rank bridge (EXPLORATORY, A-014): does min_ub react when the model is genuinely degraded?
Adds Gaussian noise (sigma) to the XLM-R rank-8 logits (cal and eval alike) and reports accuracy and min_ub paired with sigma=0.
If min_ub does not move when accuracy drops by 1-3 points, 'equivalent min_ub across ranks' carries no information."""
import argparse, glob, json, os, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np
import p10_lora_rank_bridge as B

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--peft", required=True); ap.add_argument("--sigmas", default="0,1,2,3"); ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--out", default="results/p10"); a = ap.parse_args(); res = {}
    fs = [f for f in B.select(a.peft, "xlmr", set(range(200, 216))) if f"__r{a.rank}__" in f]
    tmp = tempfile.mkdtemp()
    for sg in [float(s) for s in a.sigmas.split(",")]:
        accs, ubs = [], []
        for f in fs:
            z = dict(np.load(f)); rng = np.random.default_rng(1234)
            for k in ("cal_logits", "eval_logits"): z[k] = z[k] + rng.normal(0, sg, size=z[k].shape)
            p = os.path.join(tmp, os.path.basename(f)); np.savez(p, **z)
            r = B.one_file(p); sc = [s for s in r["scen"] if (s["tvd"], s["shape"]) == (0.2, "tail_boost")]
            accs.append(r["acc"]); ubs.append(float(np.mean([s["min_ub"] for s in sc])))
        res[sg] = dict(acc=float(np.mean(accs)), min_ub=float(np.mean(ubs)), n=len(fs)); print(sg, res[sg], flush=True)
    json.dump(res, open(os.path.join(a.out, f"positive_control_r{a.rank}.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
