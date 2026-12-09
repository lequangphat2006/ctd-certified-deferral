"""Shared code for the real-data phases (P0.1 - P0.7, Phase 1, Phase 2).

Everything here is pure NumPy / SciPy / scikit-learn, except `load_records`, which imports HuggingFace `datasets`
(needs internet, used only by p01 / p02 / training).

Contents
  1. Dataset specifications (sizes, provenance of every split, high-risk label names).
  2. `load_records`   : one function that defines the example ids for every dataset (used by splits AND training,
                        so ids can never disagree).
  3. `build_splits`   : leak-free splits. Source sets come ONLY from the official train/validation data,
                        target sets (U-pool, Eval-pool) come ONLY from the official test data, near-duplicate
                        groups are never cut between sets.
  4. `verify_splits`  : independent audit (disjointness, provenance, group integrity, exact sizes).
  5. Logits loading, calibration, scenario construction, certificate diagnostics and the eps threshold probe.

The Eval-pool is stored in a SEPARATE file (`seedNN_eval.npz`) and is never read by `load_seed_data`.
"""
import hashlib
import json
import math
import os
from collections import Counter

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

from . import phase0 as P

SPLIT_SEED = 20261209           # seed of the corrected split procedure (A-006); master seed of Phase 0 is unchanged

# ================================================================== 1. specifications
EKMAN_ORDER = ["anger", "disgust", "fear", "sadness", "joy", "surprise", "neutral"]   # H = first four (config v2.0)
GE28_TO_EKMAN = {
    "anger": "anger", "annoyance": "anger", "disapproval": "anger",
    "disgust": "disgust",
    "fear": "fear", "nervousness": "fear",
    "sadness": "sadness", "disappointment": "sadness", "embarrassment": "sadness", "grief": "sadness",
    "remorse": "sadness",
    "joy": "joy", "admiration": "joy", "amusement": "joy", "approval": "joy", "caring": "joy", "desire": "joy",
    "excitement": "joy", "gratitude": "joy", "love": "joy", "optimism": "joy", "pride": "joy", "relief": "joy",
    "surprise": "surprise", "realization": "surprise", "confusion": "surprise", "curiosity": "surprise",
    "neutral": "neutral",
}
BANKING77_H = ["compromised_card", "lost_or_stolen_card", "lost_or_stolen_phone", "card_payment_not_recognised",
               "cash_withdrawal_not_recognised", "direct_debit_payment_not_recognised", "card_swallowed",
               "transaction_charged_twice"]

# Each spec lists, in ALLOCATION ORDER, the sets taken from the source side and from the target side.
# `None` as a size means "everything that is left" (must be the last entry of its side).
SPECS = {
    "goemotions": dict(
        source_origins=("train", "validation"), target_origins=("test",),
        source_sets=[("D_w", 2000), ("D_grid", 2000), ("D_cert", 3000), ("Train_val", "frac:0.08"), ("Train", None)],
        target_sets=[("U_pool", 1000), ("Eval", 2000), ("U_ext", None)],
        stratify="ekman", K=7, notes="K=7 Ekman merge of the 28 simplified labels; single-label examples only"),
    "banking77": dict(
        source_origins=("train",), target_origins=("test",),
        source_sets=[("D_w", 1000), ("D_grid", 1000), ("D_cert", 2003), ("Train_val", 500), ("Train", None)],
        target_sets=[("U_pool", 1000), ("Eval", 2080)],
        stratify="label", K=77, notes="official train -> source side, official test -> target side"),
    "newsgroups20": dict(
        source_origins=("train",), target_origins=("test",),
        source_sets=[("D_w", 800), ("D_grid", 800), ("D_cert", 1214), ("Train_val", 800), ("Train", None)],
        target_sets=[("U_pool", 2500), ("Eval", 5032)],
        stratify="label", K=20, notes="bydate train/test, headers/footers/quotes removed. NOT yet run end-to-end"),
}
SOURCE_SETS = ("D_w", "D_grid", "D_cert", "Train_val", "Train")
TARGET_SETS = ("U_pool", "Eval", "U_ext")


def kmax_for(K):
    """k_max of the shortlist regime. Config v2.0: K=7 -> 3 (grid {2,3,4}), larger K -> 5."""
    return 3 if K <= 10 else 5


def high_risk_indices(dataset, class_names):
    if dataset == "goemotions":
        return np.arange(4)
    if dataset == "banking77":
        names = list(class_names)
        missing = [h for h in BANKING77_H if h not in names]
        if missing:
            raise RuntimeError(f"high-risk labels missing from class names: {missing}")
        return np.array(sorted(names.index(h) for h in BANKING77_H))
    raise ValueError(f"no high-risk set defined for dataset {dataset}")


# ================================================================== 2. records (ids are defined HERE only)
def load_records(dataset):
    """Return dict(ids, texts, y, origin, class_names). Needs internet / HuggingFace datasets.
    ids are stable strings: ge_{split}_{row}, b77_{split}_{row}, ng_{split}_{row} (row = index in the official split)."""
    if dataset == "goemotions":
        from datasets import load_dataset
        ds = load_dataset("google-research-datasets/go_emotions", "simplified")
        names28 = ds["train"].features["labels"].feature.names
        unmapped = [n for n in names28 if n not in GE28_TO_EKMAN]
        if unmapped:
            raise RuntimeError(f"GoEmotions labels without Ekman mapping: {unmapped}")
        lut = np.array([EKMAN_ORDER.index(GE28_TO_EKMAN[n]) for n in names28])
        ids, texts, y, origin, y28 = [], [], [], [], []
        for split in ("train", "validation", "test"):
            for i, (t, labs) in enumerate(zip(ds[split]["text"], ds[split]["labels"])):
                if len(labs) == 1:
                    ids.append(f"ge_{split}_{i}")
                    texts.append(t)
                    y.append(int(lut[labs[0]]))
                    y28.append(int(labs[0]))
                    origin.append(split)
        return dict(ids=ids, texts=texts, y=np.array(y), origin=origin, class_names=list(EKMAN_ORDER),
                    y_fine=np.array(y28), fine_names=list(names28))
    if dataset == "banking77":
        from datasets import load_dataset
        ds = load_dataset("PolyAI/banking77")
        names = ds["train"].features["label"].names
        ids, texts, y, origin = [], [], [], []
        for split in ("train", "test"):
            for i, (t, l) in enumerate(zip(ds[split]["text"], ds[split]["label"])):
                ids.append(f"b77_{split}_{i}")
                texts.append(t)
                y.append(int(l))
                origin.append(split)
        return dict(ids=ids, texts=texts, y=np.array(y), origin=origin, class_names=list(names))
    if dataset == "newsgroups20":
        from sklearn.datasets import fetch_20newsgroups
        ids, texts, y, origin, names = [], [], [], [], None
        for split in ("train", "test"):
            d = fetch_20newsgroups(subset=split, remove=("headers", "footers", "quotes"))
            names = list(d.target_names)
            for i, (t, l) in enumerate(zip(d.data, d.target)):
                ids.append(f"ng_{split}_{i}")
                texts.append(t)
                y.append(int(l))
                origin.append(split)
        return dict(ids=ids, texts=texts, y=np.array(y), origin=origin, class_names=names)
    raise ValueError(dataset)


# ================================================================== 3. leak-free splits
def _stratified_group_order(y, groups, seed, max_folds=10):
    """Order GROUPS so that any prefix is approximately class-stratified. Whole groups stay together.
    Returns list of group ids in allocation order."""
    from sklearn.model_selection import StratifiedGroupKFold
    y = np.asarray(y)
    groups = np.asarray(groups)
    min_count = min(Counter(y.tolist()).values())
    n_splits = int(max(2, min(max_folds, min_count)))
    rng = np.random.default_rng(seed)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    order, seen = [], set()
    for _, idx in sgkf.split(np.zeros(len(y)), y, groups):
        idx = np.array(idx)
        rng.shuffle(idx)
        for g in groups[idx]:
            if g not in seen:
                seen.add(g)
                order.append(int(g))
    return order


def allocate_groups(order, group_members, sets, seed_note=""):
    """Assign WHOLE groups to sets in the given order. `sets` = [(name, size|'frac:x'|None)].
    A group that does not fit the remaining quota of the current set is postponed to a later pass, so group integrity
    is kept and sizes are exact (unless the pool is too small, which raises)."""
    total = sum(len(group_members[g]) for g in order)
    sizes, fixed = {}, 0
    for name, s in sets:
        if isinstance(s, int):
            sizes[name] = s
            fixed += s
    rest_total = total - fixed
    for name, s in sets:
        if isinstance(s, str) and s.startswith("frac:"):
            sizes[name] = int(round(float(s[5:]) * rest_total))
    open_name = [n for n, s in sets if s is None]
    if open_name:
        sizes[open_name[0]] = total - sum(v for k, v in sizes.items() if k != open_name[0])
    if sum(sizes.values()) != total:
        raise ValueError(f"requested sizes {sizes} do not add up to the pool size {total} {seed_note}")
    if min(sizes.values()) < 0:
        raise ValueError(f"pool of {total} is too small for {sizes} {seed_note}")
    out = {name: [] for name, _ in sets}
    remaining = list(order)
    for name, _ in sets:
        need = sizes[name]
        nxt = []
        for g in remaining:
            m = group_members[g]
            if len(m) <= need - len(out[name]):
                out[name].extend(m)
            else:
                nxt.append(g)
        remaining = nxt
        if len(out[name]) != need:
            raise ValueError(f"cannot fill set {name}: got {len(out[name])}, need {need} {seed_note}")
    if remaining:
        raise ValueError("internal error: groups left over after allocation")
    return out


def build_splits(dataset, ids, texts, y, origin, groups, seed=SPLIT_SEED, strat_labels=None):
    """Leak-free splits for one dataset. `groups[i]` is the near-duplicate group of example i (computed on ALL
    examples jointly, so a source example and a target example that are near-duplicates share a group; such a group
    is then forced to ONE side, see below)."""
    spec = SPECS[dataset]
    ids = np.asarray(ids)
    origin = np.asarray(origin)
    groups = np.asarray(groups)
    y = np.asarray(y)
    strat = y if strat_labels is None else np.asarray(strat_labels)

    # A near-duplicate group that spans the source side and the target side is resolved in favour of the TARGET:
    # its source members are removed from every set (standard train/test de-duplication). The official test data
    # therefore stay intact, and only the open-ended `Train` set shrinks.
    is_src = np.isin(origin, spec["source_origins"])
    is_tgt = np.isin(origin, spec["target_origins"])
    tgt_groups = set(groups[is_tgt].tolist())
    cross = is_src & np.array([g in tgt_groups for g in groups])
    dropped_cross = ids[cross].tolist()
    is_src = is_src & ~cross

    splits, meta_groups = {}, {}
    for side_mask, sets, tag in ((is_src, spec["source_sets"], "source"), (is_tgt, spec["target_sets"], "target")):
        idx = np.where(side_mask)[0]
        members = {}
        for i in idx:
            members.setdefault(int(groups[i]), []).append(int(i))
        # stratification label of a group = label of its first member (groups are almost always singletons)
        gids = np.array(list(members.keys()))
        g_first = np.array([members[g][0] for g in gids])
        order_pos = _stratified_group_order(strat[g_first], gids, seed + (0 if tag == "source" else 1))
        alloc = allocate_groups(order_pos, members, sets, seed_note=f"({dataset}, {tag})")
        for name, rows in alloc.items():
            splits[name] = [str(ids[i]) for i in sorted(rows)]
    for i in range(len(ids)):
        meta_groups[str(ids[i])] = int(groups[i])
    meta = dict(
        dataset=dataset, split_seed=seed, spec_notes=spec["notes"], n_examples=int(len(ids)),
        origin={str(ids[i]): str(origin[i]) for i in range(len(ids))},
        group={str(ids[i]): int(groups[i]) for i in range(len(ids))},
        label={str(ids[i]): int(y[i]) for i in range(len(ids))},
        source_examples_dropped_for_crossing_groups=dropped_cross,
        set_sizes={k: len(v) for k, v in splits.items()},
    )
    return splits, meta


def verify_splits(splits, meta, dataset):
    """Independent audit. Returns a list of error strings (empty list = all good)."""
    spec = SPECS[dataset]
    errs = []
    names = list(splits.keys())
    # (a) pairwise disjoint
    for i, a in enumerate(names):
        if len(set(splits[a])) != len(splits[a]):
            errs.append(f"{a}: duplicated ids inside the set")
        for b in names[i + 1:]:
            inter = set(splits[a]) & set(splits[b])
            if inter:
                errs.append(f"{a} and {b} overlap in {len(inter)} ids (e.g. {sorted(inter)[:3]})")
    # (b) provenance: source sets only from source origins, target sets only from target origins
    for a in SOURCE_SETS:
        if a in splits:
            bad = [i for i in splits[a] if meta["origin"][i] not in spec["source_origins"]]
            if bad:
                errs.append(f"{a}: {len(bad)} ids come from {set(meta['origin'][i] for i in bad)} (allowed: {spec['source_origins']})")
    for a in TARGET_SETS:
        if a in splits:
            bad = [i for i in splits[a] if meta["origin"][i] not in spec["target_origins"]]
            if bad:
                errs.append(f"{a}: {len(bad)} ids come from {set(meta['origin'][i] for i in bad)} (allowed: {spec['target_origins']})")
    # (c) leak check requested in the external review: no D_*/U/Eval id may be in Train or Train_val
    train_side = set(splits.get("Train", [])) | set(splits.get("Train_val", []))
    for a in ("D_w", "D_grid", "D_cert", "U_pool", "Eval", "U_ext"):
        if a in splits:
            n = len(set(splits[a]) & train_side)
            if n:
                errs.append(f"LEAK: {n}/{len(splits[a])} ids of {a} are in Train or Train_val")
    # (d) near-duplicate groups never straddle two sets
    where = {}
    for a in names:
        for i in splits[a]:
            where[i] = a
    gset = {}
    for i, a in where.items():
        gset.setdefault(meta["group"][i], set()).add(a)
    straddle = {g: s for g, s in gset.items() if len(s) > 1}
    if straddle:
        errs.append(f"{len(straddle)} near-duplicate groups straddle several sets (e.g. {list(straddle.items())[:2]})")
    # (e) exact sizes of the fixed-size sets
    for side in ("source_sets", "target_sets"):
        for name, s in spec[side]:
            if isinstance(s, int) and name in splits and len(splits[name]) != s:
                errs.append(f"{name}: size {len(splits[name])} != required {s}")
    for name, _ in spec["source_sets"] + spec["target_sets"]:
        if name not in splits:
            errs.append(f"missing set {name}")
    return errs


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


# ================================================================== 4. logits loading and calibration
def calibrate_temperature(logits, y):
    idx = np.arange(len(y))

    def nll(t):
        return float(-log_softmax(logits / t, axis=1)[idx, y].mean())

    return float(minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded").x)


def apply_softmax(logits, temp=1.0):
    return softmax(np.asarray(logits, dtype=np.float64) / temp, axis=1)


def class_cond_mean(values, y, K):
    cnt = np.bincount(y, minlength=K)
    return np.bincount(y, weights=np.asarray(values, dtype=float), minlength=K) / np.maximum(cnt, 1)


def target_weighted(values, y, pi_t, K):
    """Expected value under target prior pi_t: sum_c pi_t[c] * mean(values | y = c)."""
    return float(pi_t @ class_cond_mean(values, y, K))


def parse_seed(path):
    import re
    m = re.search(r"seed(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else -1


def load_seed_data(logits_path, splits_root, pool_n=None, temp_override=None):
    """Load ONE seed for P0.7. Never touches the Eval-pool (it lives in seedNN_eval.npz).
    pool_n: number of target pool rows used (default: the primary U-pool; larger needs the U_ext rows)."""
    data = np.load(logits_path, allow_pickle=False)
    meta_path = logits_path[:-4] + ".meta.json"
    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else {}
    dataset = meta.get("dataset") or ("goemotions" if "goemotions" in logits_path.lower() else "banking77")
    split_path = os.path.join(splits_root, dataset, "split_ids.json")
    with open(split_path, encoding="utf-8") as f:
        splits = json.load(f)
    split_sha = sha256_file(split_path)
    if meta.get("split_sha256") and meta["split_sha256"] != split_sha:
        raise RuntimeError(f"{logits_path}: logits were produced with a different split file "
                           f"(meta {meta['split_sha256'][:12]} vs local {split_sha[:12]}). Regenerate or copy the right splits.")
    ids = data["ids_src"]
    pos = {s: i for i, s in enumerate(ids.tolist())}
    idx = {}
    for k in ("D_w", "D_grid", "D_cert"):
        try:
            idx[k] = np.array([pos[s] for s in splits[k]])
        except KeyError as e:
            raise RuntimeError(f"split {k} contains id {e} that is absent from {logits_path}")
    logits_src, y_src = data["logits_src"].astype(np.float64), data["y_src"]
    class_names = [str(c) for c in data["class_names"]] if "class_names" in data.files else None
    K = logits_src.shape[1]
    H = high_risk_indices(dataset, class_names) if class_names is not None else np.arange(4)
    temp = calibrate_temperature(logits_src[idx["D_w"]], y_src[idx["D_w"]]) if temp_override is None else temp_override
    logits_tgt, y_tgt = data["logits_tgt"], data["y_tgt"]
    ids_tgt = data["ids_tgt"]
    if pool_n is not None and pool_n > len(y_tgt):
        if "logits_tgt_ext" not in data.files:
            raise RuntimeError("pool_n exceeds U_pool and the file has no logits_tgt_ext")
        logits_tgt = np.concatenate([logits_tgt, data["logits_tgt_ext"]])
        y_tgt = np.concatenate([y_tgt, data["y_tgt_ext"]])
        ids_tgt = np.concatenate([ids_tgt, data["ids_tgt_ext"]])
    if pool_n is not None:
        if pool_n > len(y_tgt):
            raise RuntimeError(f"requested pool_n={pool_n} but only {len(y_tgt)} distinct target rows exist")
        logits_tgt, y_tgt, ids_tgt = logits_tgt[:pool_n], y_tgt[:pool_n], ids_tgt[:pool_n]
    D = dict(
        name=dataset, seed_idx=parse_seed(logits_path), K=K, temp=float(temp), H=H, class_names=class_names,
        logits_sha256=sha256_file(logits_path), split_sha256=split_sha, path=logits_path,
        acc_src=float((logits_src.argmax(1) == y_src).mean()),
        P_dw=apply_softmax(logits_src[idx["D_w"]], temp),
        P_dgrid=apply_softmax(logits_src[idx["D_grid"]], temp),
        P_dcert=apply_softmax(logits_src[idx["D_cert"]], temp),
        y_dw=y_src[idx["D_w"]], y_dgrid=y_src[idx["D_grid"]], y_dcert=y_src[idx["D_cert"]],
        P_utgt=apply_softmax(logits_tgt, temp), y_tgt=y_tgt, ids_tgt=ids_tgt,
        acc_tgt=float((logits_tgt.argmax(1) == y_tgt).mean()),
        train_meta=meta,
    )
    D["Pcal"] = D["P_dw"].mean(0)
    return D


ACC_FLOOR = {"banking77": 0.90, "goemotions": 0.55}      # SPEC P0.4 sanity floors (GoEmotions-7 floor is a coarse guard)


def health_warnings(D):
    w = []
    fl = ACC_FLOOR.get(D["name"])
    if fl is not None and D["acc_src"] < fl:
        w.append(f"accuracy {D['acc_src']:.3f} < floor {fl}: model is not trained properly, results NOT interpretable")
    if not (0.5 <= D["temp"] <= 2.0):
        w.append(f"temperature {D['temp']:.3f} outside [0.5, 2]: check training before reading certificates")
    if D["Pcal"].min() < 1e-3:
        w.append(f"min P_cal = {D['Pcal'].min():.5f}: a class is almost absent in D_w (weights will explode)")
    return w


# ================================================================== 5. scenario and r* rules
SHAPE_CODE = {"random": 1, "tail_boost": 2}
RSTAR_RULES = (("mult", 1.5), ("mult", 2.0), ("gamma", 0.25), ("gamma", 0.5))


def rule_name(rule):
    return f"{rule[0]}{rule[1]:g}"


def r_star_from_rule(R_oracle, rule):
    kind, v = rule
    return v * R_oracle if kind == "mult" else R_oracle + v * (P.C_D - R_oracle)


def make_scenario(D, tvd, shape, u_size, n_boot, rep=0, eps_mult=1.0):
    """Simulated target prior + a U sample drawn WITH replacement from the REAL target rows of each class
    (C-06) + eps_hat from the cluster bootstrap (A-004). Everything is deterministic in
    (MASTER_SEED, seed, tvd, shape, pool size, u_size, rep)."""
    K, Pcal = D["K"], D["Pcal"]
    rng = np.random.default_rng([P.MASTER_SEED, D["seed_idx"], int(round(tvd * 100)), SHAPE_CODE[shape],
                                 len(D["y_tgt"]), int(u_size), int(rep)])
    pi_t = P.target_prior(Pcal, tvd, shape, D["H"], rng)
    cls = rng.choice(K, size=u_size, p=pi_t)
    idxU = np.empty(u_size, dtype=int)
    for c in range(K):
        pos = np.where(cls == c)[0]
        if len(pos) == 0:
            continue
        rows = np.where(D["y_tgt"] == c)[0]
        if len(rows) == 0:
            raise RuntimeError(f"no target rows for class {c}")
        idxU[pos] = rng.choice(rows, size=len(pos), replace=True)
    w_hat = P.mlls(D["P_utgt"][idxU], Pcal)
    eps_raw = P.eps_boot_cluster(D["P_dw"], D["P_utgt"], idxU, Pcal, w_hat, n_boot, P.DELTA_EPS, rng)
    return dict(pi_t=pi_t, w_true=pi_t / Pcal, idxU=idxU, u_unique=int(len(np.unique(idxU))), w_hat=w_hat,
                eps_raw=float(eps_raw), eps_hat=float(eps_mult * eps_raw),
                eps_true=float(np.abs(Pcal * w_hat - pi_t).sum()))


def oracle_risk(D, scen, Lbar, kmax):
    """R_oracle: D_grid risk of the Bayes plug-in three-way policy that knows the TRUE weights."""
    Pt_o = P.norm_rows(D["P_dgrid"] * scen["w_true"])
    ell = P.bayes_realized_loss(Pt_o, Lbar, D["y_dgrid"], kmax)
    return float((scen["w_true"][D["y_dgrid"]] * ell).mean())


# ================================================================== 6. certificate diagnostics and eps probe
def cert_margin_diag(D, Lbar, w_used, eps_used, r_star, kmax, sel, order):
    """Explain an NC result. The fixed-sequence test stops at the FIRST theta of `order` (sorted by D_grid risk), so NC means
    that this first theta failed, either on D_grid (selection stage) or on D_cert. For that theta we split the budget:
        margin = r* - B*beta - kappa*eps_hat - (mean Z + EB width)      (margin < 0  <=>  fails)
    and report the pieces of the stage that failed (EB width, B*beta, kappa*eps_hat)."""
    tau, lam = sel
    K, Pcal = D["K"], D["Pcal"]
    wt = np.minimum(w_used, tau)
    beta = float((Pcal * np.maximum(w_used - tau, 0.0)).sum())
    Lh = P.lbar_h(Lbar)
    Pt_g = P.norm_rows(D["P_dgrid"] * wt)
    S_g = P.scores(Pt_g, Lbar, lam)
    q = P.weighted_quantiles(S_g[np.arange(len(D["y_dgrid"])), D["y_dgrid"]], wt[D["y_dgrid"]], 1 - P.ALPHAS)
    j = int(order[0])

    def stage(Ph, y):
        Pt = P.norm_rows(Ph * wt)
        S = P.scores(Pt, Lbar, lam)
        loss, _ = P.policy_eval(Pt, S, q, kmax, Lbar, y, Lh)
        Z = wt[y][:, None] * loss
        Rhat = Z.mean(0)
        Uhat = P.eb_upper(Z, tau * P.BMAX, P.DELTA_S)
        kap = P.kappa_hat(loss, y, K, P.BMAX, P.DELTA_M)
        thr = r_star - P.BMAX * beta - kap * eps_used
        return dict(Rhat=float(Rhat[j]), eb_width=float(Uhat[j] - Rhat[j]), kappa=float(kap[j]),
                    kappa_eps=float(kap[j] * eps_used), budget=float(thr[j]), margin=float(thr[j] - Uhat[j]),
                    n_theta_pass=int((Uhat <= thr).sum()))

    g, c = stage(D["P_dgrid"], D["y_dgrid"]), stage(D["P_dcert"], D["y_dcert"])
    failing = "D_grid" if g["margin"] < 0 else ("D_cert" if c["margin"] < 0 else "none")
    f = g if failing == "D_grid" else c
    return dict(tau=float(tau), lam=float(lam), stage=failing, first_theta=j, Rhat_first=f["Rhat"], eb_width=f["eb_width"],
                B_beta=float(P.BMAX * beta), kappa=f["kappa"], kappa_eps=f["kappa_eps"], budget=f["budget"], margin=f["margin"],
                margin_grid=g["margin"], margin_cert=c["margin"], n_theta_pass_cert=c["n_theta_pass"])


def certify(D, w_used, eps_used, mode, Lbar, r_star, kmax):
    return P.run_cert(D["P_dgrid"], D["y_dgrid"], D["P_dcert"], D["y_dcert"], w_used, D["Pcal"], eps_used, mode,
                      Lbar, r_star, kmax, D["K"])


def eps_threshold(D, w_hat, Lbar, r_star, kmax, eps_max=1.0, step=0.01):
    """Largest eps (grid of `step`, scanning upward from 0) for which CTD still certifies with w_hat fixed.
    Returns (eps_star, certified_at_zero). eps_star = None when even eps = 0 is not certified.
    The scan stops at the first failure, so eps_star is the end of the initial certified run."""
    if not certify(D, w_hat, 0.0, "adapt", Lbar, r_star, kmax)["certified"]:
        return None, False
    last = 0.0
    for e in np.arange(step, eps_max + 1e-9, step):
        if not certify(D, w_hat, float(e), "adapt", Lbar, r_star, kmax)["certified"]:
            break
        last = float(e)
    return last, True


def implied_pool_size(n_now, eps_hat, eps_star):
    """Rough heuristic ONLY: if eps_hat ~ c / sqrt(n) then n_needed = n_now * (eps_hat / eps_star)^2.
    Ignores the D_w error, which does not shrink with U. Returns None when no finite threshold exists."""
    if eps_star is None:
        return None
    if eps_star <= 0:
        return float("inf")
    return float(n_now * (eps_hat / eps_star) ** 2)
