# Data and logits format (corrected, A-006)

Raw data are not stored in this repository. `scripts/p01_check_data.py` and `scripts/p02_make_splits.py` download them.

## Splits: `splits/<dataset>/`
- `split_ids.json`: id lists for Train, Train_val, D_w, D_grid, D_cert, U_pool, Eval (GoEmotions also U_ext). Ids: `ge_{split}_{row}`, `b77_{split}_{row}`, `ng_{split}_{row}`.
- `split_meta.json`: origin (train / validation / test), near-duplicate group and label per id, class names, removed source ids. Lets `p02b_verify_splits.py` audit offline.
- `SHA256`: hash of `split_ids.json`; every logits file records it and loaders refuse a mismatch.

## Logits: `logits/<dataset>/<model>/`
`seedNN.npz` (read by P0.7)
| Key | Shape | Meaning |
|---|---|---|
| `logits_src`, `y_src`, `ids_src`, `group_src` | (7000, 7) for GoEmotions | D_w + D_grid + D_cert in this order |
| `logits_tgt`, `y_tgt`, `ids_tgt` | (1000, K) | U_pool |
| `logits_tgt_ext`, `y_tgt_ext`, `ids_tgt_ext` | (about 1590, K) | U_ext, sensitivity sweep only |
| `class_names` | (K,) | GoEmotions-7: anger, disgust, fear, sadness, joy, surprise, neutral |

`seedNN_eval.npz` (`logits_eval`, `y_eval`, `ids_eval`): Eval-pool, read only by Phase 2 after the freeze.
`seedNN.meta.json`: dataset, model, seed, epochs, lr, split hash, git commit, accuracies, library versions, training time.

## v4: score contract and roles file
* `ScoreSet` (`src/ctd/contract.py`): `ids` (unique), `P` (n,K, rows sum to 1), `y` (labels, -1 unknown), `classes`, optional `role`, `group`, `meta`. Saved as `.npz` without pickle.
* `splits/phishvn/roles.csv`: columns `id`, `official_split`, `role_s0 .. role_s9` with roles `fit|cal|sel|dev|final|excluded`. `dev`/`final` do not depend on the seed. Contains no URL text.
* `splits/phishvn/SHA256`: hash of roles.csv, verified by p13, p13b and p14.

