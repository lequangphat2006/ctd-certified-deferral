r"""P0.0 - end-to-end SMOKE TEST on SYNTHETIC logits. Needs no internet, no GPU, about 1 minute.

Purpose: check that your installation and the whole real-data pipeline (splits -> logits files -> P0.7) run, BEFORE you spend
GPU hours. It builds synthetic 'GoEmotions-like' split files and logits in the same format as the real ones, in the folder
`smoke\` (never in `splits\` or `logits\`), runs the split audit and P0.7 on them, and prints PASS / FAIL.

THE NUMBERS PRODUCED HERE ARE SYNTHETIC. They say nothing about GoEmotions. Never copy them into a paper or a results table.

WINDOWS (PowerShell, from the repo root, venv active):
    python scripts\p00_smoke_test.py
    python scripts\p00_smoke_test.py --seeds 3 --n-boot 200
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ctd import phase0 as P  # noqa: E402
from ctd import realdata as R  # noqa: E402


def make_synthetic(out_root, n_seeds):
    world = P.World("K7")
    # synthetic id universe that mimics the real structure: 9,000 source rows (official train+validation), 4,590 target rows
    ids, origin, y = [], [], []
    rng = np.random.default_rng(5)
    for i in range(9000):
        ids.append(f"ge_train_{i}")
        origin.append("train")
    for i in range(4590):
        ids.append(f"ge_test_{i}")
        origin.append("test")
    y = rng.choice(world.K, size=len(ids), p=world.P)
    groups = np.arange(len(ids))
    splits, meta = R.build_splits("goemotions", ids, None, y, origin, groups)
    errs = R.verify_splits(splits, meta, "goemotions")
    assert not errs, errs
    sdir = os.path.join(out_root, "splits", "goemotions")
    os.makedirs(sdir, exist_ok=True)
    with open(os.path.join(sdir, "split_ids.json"), "w", encoding="utf-8") as fh:
        json.dump(splits, fh)
    with open(os.path.join(sdir, "split_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh)
    sha = R.sha256_file(os.path.join(sdir, "split_ids.json"))
    ldir = os.path.join(out_root, "logits", "goemotions", "synthetic")
    os.makedirs(ldir, exist_ok=True)
    lab = meta["label"]
    for s in range(n_seeds):
        r = np.random.default_rng([77, s])

        def draw(names):
            yy = np.array([lab[i] for i in names])
            x = world.sample_x(yy, r)
            post = world.posterior(x)
            return (1.15 * np.log(post + 1e-12)).astype(np.float32), yy      # 1.15 = mild overconfidence

        src_ids = splits["D_w"] + splits["D_grid"] + splits["D_cert"]
        lg_src, y_src = draw(src_ids)
        lg_t, y_t = draw(splits["U_pool"])
        lg_e, y_e = draw(splits["U_ext"])
        np.savez_compressed(os.path.join(ldir, f"seed{s}.npz"), logits_src=lg_src, y_src=y_src, ids_src=np.array(src_ids),
                            group_src=np.zeros(len(src_ids), int), logits_tgt=lg_t, y_tgt=y_t,
                            ids_tgt=np.array(splits["U_pool"]), logits_tgt_ext=lg_e, y_tgt_ext=y_e,
                            ids_tgt_ext=np.array(splits["U_ext"]), class_names=np.array(R.EKMAN_ORDER))
        lg_ev, y_ev = draw(splits["Eval"])
        np.savez_compressed(os.path.join(ldir, f"seed{s}_eval.npz"), logits_eval=lg_ev, y_eval=y_ev,
                            ids_eval=np.array(splits["Eval"]))
        with open(os.path.join(ldir, f"seed{s}.meta.json"), "w", encoding="utf-8") as fh:
            json.dump(dict(dataset="goemotions", model="synthetic", seed=s, split_sha256=sha, synthetic=True), fh)
    return os.path.join(out_root, "splits"), ldir


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--n-boot", type=int, default=60)
    ap.add_argument("--out", default=os.path.join(ROOT, "smoke"))
    a = ap.parse_args()
    if os.path.isdir(a.out):
        shutil.rmtree(a.out)
    splits_root, ldir = make_synthetic(a.out, a.seeds)
    print("synthetic splits + logits written to", a.out)
    import p07_feasibility as F7
    rows = F7.main(["--logits-dir", ldir, "--splits", splits_root, "--n-boot", str(a.n_boot), "--tvds", "0.0", "0.2",
                    "--shapes", "random", "--rules", "gamma0.5", "mult2", "--out", os.path.join(a.out, "results")])
    ok = len(rows) > 0 and all("status" in r for r in rows)
    print("\nSMOKE TEST", "PASS" if ok else "FAIL", "(synthetic data: numbers are meaningless)")
    sys.exit(0 if ok else 1)
