r"""P0.2 - build LEAK-FREE splits (corrected procedure, amendment A-006).

What was wrong before: GoEmotions took `train_pool = texts[7000:]` and `test_pool = texts[-3000:]` from ONE concatenated
list, so the test pool was a subset of the training pool. Near-duplicate groups could also be cut between sets.

What this script does now
  * Source side (Train, Train_val, D_w, D_grid, D_cert): ONLY the official train (+ validation) data.
  * Target side (U_pool, Eval, U_ext): ONLY the official test data.
  * Near-duplicate groups (char TF-IDF cosine >= 0.95) are computed jointly over all examples and are never cut
    between sets; source examples that are near-duplicates of a test example are removed from the source side.
  * `verify_splits` runs at the end; the script exits with an error if anything is wrong.
  * Writes splits/<dataset>/split_ids.json (id lists), split_meta.json (origin, group, label per id) and SHA256.

Needs internet (HuggingFace `datasets`). Run once, then commit/copy the `splits` folder.

WINDOWS (PowerShell, from the repo root, venv active):
    python scripts\p02_make_splits.py --datasets goemotions
    python scripts\p02_make_splits.py --datasets goemotions banking77
  - First run downloads the datasets (internet needed). Computing near-duplicate groups for GoEmotions takes a few
    minutes and a few GB of RAM; the result is cached in data\cache so a rerun is fast.
  - Output is UTF-8. Do not use ">" redirection in PowerShell 5; use:  ... | Tee-Object -FilePath logs\p02.txt
KAGGLE: see kaggle_code\01_data_and_splits.ipynb (same command).
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ctd import realdata as R  # noqa: E402
from p01_check_data import near_duplicate_groups  # noqa: E402


def cached_groups(dataset, ids, texts, cache_dir, threshold=0.95):
    key = hashlib.sha256(("|".join(ids) + f"|{threshold}").encode("utf-8")).hexdigest()[:16]
    path = os.path.join(cache_dir, f"groups_{dataset}_{key}.npy")
    if os.path.exists(path):
        print(f"  using cached near-duplicate groups: {path}")
        return np.load(path)
    print(f"  computing near-duplicate groups for {len(texts)} texts (a few minutes) ...", flush=True)
    labels, sizes = near_duplicate_groups(texts, threshold=threshold, chunk=250)
    os.makedirs(cache_dir, exist_ok=True)
    np.save(path, labels)
    print("  group size distribution:", dict(sorted((int(k), int(v)) for k, v in sizes.items())))
    return labels


def make(dataset, out_root, cache_dir, seed):
    print(f"--- {dataset} ---")
    rec = R.load_records(dataset)
    ids, texts, y, origin = rec["ids"], rec["texts"], rec["y"], rec["origin"]
    from collections import Counter
    print("  examples per origin:", dict(Counter(origin)))
    groups = cached_groups(dataset, ids, texts, cache_dir)
    splits, meta = R.build_splits(dataset, ids, texts, y, origin, groups, seed=seed)
    errs = R.verify_splits(splits, meta, dataset)
    meta["class_names"] = rec["class_names"]
    d = os.path.join(out_root, dataset)
    os.makedirs(d, exist_ok=True)
    print("  set sizes:", meta["set_sizes"])
    print("  source examples removed because a near-duplicate is in the test data:",
          len(meta["source_examples_dropped_for_crossing_groups"]))
    if errs:
        print("  SPLIT VERIFICATION FAILED:")
        for e in errs:
            print("   -", e)
        sys.exit(1)
    with open(os.path.join(d, "split_ids.json"), "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=1)
    with open(os.path.join(d, "split_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    sha = R.sha256_file(os.path.join(d, "split_ids.json"))
    with open(os.path.join(d, "SHA256"), "w", encoding="utf-8") as f:
        f.write(sha + "  split_ids.json\n")
    # class balance of the sets (for the log)
    lab = meta["label"]
    for name in ("D_w", "D_grid", "D_cert", "U_pool", "Eval"):
        cnt = np.bincount([lab[i] for i in splits[name]], minlength=len(rec["class_names"]))
        print(f"  {name:<7} n={len(splits[name]):>5}  min class count={cnt.min():>4}  (per class: {cnt.tolist() if len(cnt) <= 10 else '...'})")
    print(f"  VERIFIED OK. split_ids.json sha256 = {sha}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["goemotions"], choices=list(R.SPECS))
    ap.add_argument("--out", default=os.path.join(ROOT, "splits"))
    ap.add_argument("--cache", default=os.path.join(ROOT, "data", "cache"))
    ap.add_argument("--seed", type=int, default=R.SPLIT_SEED)
    a = ap.parse_args()
    for ds in a.datasets:
        make(ds, a.out, a.cache, a.seed)
    print("done. Next: python scripts/p02b_verify_splits.py")
