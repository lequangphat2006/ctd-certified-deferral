"""Adapter: build a CTD data dict from the logits exported by the LoRA-rank audit (MJCS study, UIT-VSFC, K=3).
Each npz holds cal_logits/cal_gold (calibration split, 1598 rows) and eval_logits/eval_gold (test split, 1599 rows).
The calibration split is carved (stratified, seeded) into D_w / D_grid / D_cert; the test split is the target pool.
Classes: 0 negative, 1 neutral, 2 positive; the 'high-risk' class H defaults to negative (missed complaints cost more)."""
import re

import numpy as np

from . import realdata as R


def parse_name(path):
    f = path.replace("\\", "/").split("/")[-1]
    m = re.search(r"__s(\d+)__.*__r(\d+)__e(\d+)", f)
    return dict(seed=int(m.group(1)), rank=int(m.group(2)), epochs=int(m.group(3))) if m else {}


def make_D(path, H=(0,), fractions=(0.25, 0.25, 0.5), split_seed=0):
    z = np.load(path)
    K = 3
    lc, yc = z["cal_logits"].astype(float), z["cal_gold"]
    lt, yt = z["eval_logits"].astype(float), z["eval_gold"]
    rng = np.random.default_rng(split_seed)
    parts = [[], [], []]
    for k in range(K):
        idx = rng.permutation(np.where(yc == k)[0])
        a = int(fractions[0] * len(idx)); b = a + int(fractions[1] * len(idx))
        parts[0] += list(idx[:a]); parts[1] += list(idx[a:b]); parts[2] += list(idx[b:])
    parts = [np.array(p) for p in parts]
    temp = R.calibrate_temperature(lc[parts[0]], yc[parts[0]])

    def sm(l):
        return R.apply_softmax(l, temp)
    meta = parse_name(path)
    D = dict(name="vsfc", seed_idx=int(meta.get("seed", 0)), K=K, H=np.array(H), temp=float(temp),
             acc_src=float((lc.argmax(1) == yc).mean()),
             P_dw=sm(lc[parts[0]]), P_dgrid=sm(lc[parts[1]]), P_dcert=sm(lc[parts[2]]),
             y_dw=yc[parts[0]], y_dgrid=yc[parts[1]], y_dcert=yc[parts[2]],
             P_utgt=sm(lt), y_tgt=yt, acc_tgt=float((lt.argmax(1) == yt).mean()), meta=meta)
    D["Pcal"] = D["P_dw"].mean(0)
    return D
