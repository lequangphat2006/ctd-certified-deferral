r"""P0.2b - audit the split files WITHOUT internet (uses splits/<dataset>/split_meta.json).

Checks (all must pass before any training):
  1. Every set is free of duplicated ids and the sets are pairwise disjoint.
  2. Source sets come only from the official train/validation data; U_pool / Eval / U_ext only from the official test data.
  3. No id of D_w, D_grid, D_cert, U_pool, Eval, U_ext is in Train or Train_val  (the leak found in the external review).
  4. No near-duplicate group straddles two sets.
  5. Fixed-size sets have exactly the required size.
Exit code 0 = OK, 1 = problem.

WINDOWS (PowerShell, from the repo root, venv active):
    python scripts\p02b_verify_splits.py
    python scripts\p02b_verify_splits.py --datasets goemotions banking77
"""
import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from ctd import realdata as R  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["goemotions"], choices=list(R.SPECS))
    ap.add_argument("--splits", default=os.path.join(ROOT, "splits"))
    a = ap.parse_args()
    bad = False
    for ds in a.datasets:
        d = os.path.join(a.splits, ds)
        try:
            splits = json.load(open(os.path.join(d, "split_ids.json"), encoding="utf-8"))
            meta = json.load(open(os.path.join(d, "split_meta.json"), encoding="utf-8"))
        except FileNotFoundError as e:
            print(f"[{ds}] MISSING file: {e}. Run scripts/p02_make_splits.py first.")
            bad = True
            continue
        errs = R.verify_splits(splits, meta, ds)
        sizes = {k: len(v) for k, v in splits.items()}
        if errs:
            bad = True
            print(f"[{ds}] FAILED")
            for e in errs:
                print("   -", e)
        else:
            print(f"[{ds}] OK  sizes={sizes}")
        for k in ("Train", "Train_val", "D_w", "D_grid", "D_cert", "U_pool", "Eval", "U_ext"):
            if k in splits:
                tr = set(splits.get("Train", [])) | set(splits.get("Train_val", []))
                if k not in ("Train", "Train_val"):
                    print(f"      {k:<7} {len(set(splits[k]) & tr):>5} / {len(splits[k]):<5} ids also in Train/Train_val")
    sys.exit(1 if bad else 0)
