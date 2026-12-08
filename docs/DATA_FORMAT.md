# Data and logits format

Raw data are not stored in this repository (licences, size). `scripts/p01_check_data.py` downloads and checks them (P0.1).

## Logits files

`logits/{dataset}/{model}/seed{ss}.npz` with arrays

| Key | Shape / dtype | Meaning |
|---|---|---|
| `logits_src` | (n_src, K) float32 | logits on the held-out source part (D_w, D_grid, D_cert before re-splitting) |
| `y_src`, `ids_src`, `group_src` | (n_src,) | labels, stable example ids, near-duplicate (or lesion) group ids |
| `logits_tgt` | (n_tgt, K) float32 | logits on the target pool (U-pool and Eval-pool before splitting) |
| `y_tgt`, `ids_tgt` | (n_tgt,) | target labels (**labels of the Eval-pool must not be read before the preregistration tag**) and ids |

Next to each file: `meta.json` with the git commit, config hash, training time, library versions and seed.

## Split ids

`splits/{dataset}/split_ids.json`: lists of example ids for Train, Train_val, D_w, D_grid, D_cert, U-pool, Eval-pool, generated with the master seed
and StratifiedGroupKFold. The disjointness test must pass before any training.

## Data manifest

`data/manifests/data_manifest.json`: per dataset, file hashes, example counts per class, label names, the confirmed high-risk label lists, the near-duplicate group size
distribution, and the overlap check between U-pool and Eval-pool.
