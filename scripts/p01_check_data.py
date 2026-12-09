#!/usr/bin/env python3
r"""
P0.1 data checks. Needs internet (HuggingFace `datasets`, scikit-learn downloads 20 Newsgroups).
`near_duplicate_groups` (also used by p02_make_splits.py) is covered by unit tests.

WINDOWS (PowerShell, from the repo root, venv active; `pip install datasets` first):
    python scripts\p01_check_data.py --datasets goemotions banking77 --out data\manifests\data_manifest.json
  The manifest is written as UTF-8. The first run downloads the data; GoEmotions near-duplicate detection takes a few minutes.
LINUX / KAGGLE:
    python scripts/p01_check_data.py --datasets banking77 goemotions newsgroups20 --out data/manifests/data_manifest.json

Checks:
  * Banking77: every high-risk label name from the config exists; per-class counts.
  * GoEmotions: number of single-label examples per split and per class.
  * 20 Newsgroups: class counts with headers/footers/quotes removed; 6-group hierarchy mapping.
  * Near-duplicate groups (char TF-IDF cosine >= threshold, connected components) and their size distribution.
HAM10000 / ISIC 2019 must be downloaded manually (licence terms); add a loader after confirming the layout (P0.1b).
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter

import numpy as np

BANKING77_H = ["compromised_card", "lost_or_stolen_card", "lost_or_stolen_phone", "card_payment_not_recognised",
               "cash_withdrawal_not_recognised", "direct_debit_payment_not_recognised", "card_swallowed",
               "transaction_charged_twice"]
NG20_GROUPS = {"comp": ["comp.graphics", "comp.os.ms-windows.misc", "comp.sys.ibm.pc.hardware", "comp.sys.mac.hardware",
                        "comp.windows.x"],
               "rec": ["rec.autos", "rec.motorcycles", "rec.sport.baseball", "rec.sport.hockey"],
               "sci": ["sci.crypt", "sci.electronics", "sci.med", "sci.space"],
               "forsale": ["misc.forsale"],
               "politics": ["talk.politics.guns", "talk.politics.mideast", "talk.politics.misc"],
               "religion": ["talk.religion.misc", "alt.atheism", "soc.religion.christian"]}


def normalize_text(t):
    """Lowercase, drop punctuation, collapse whitespace. Without this, a single added '!' lowers the char-TF-IDF
    cosine of a short utterance below 0.95 (measured: 0.94 with analyzer='char', 0.82 with 'char_wb')."""
    import re
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", t.lower())).strip()


def near_duplicate_groups(texts, threshold=0.95, ngram_range=(3, 5), chunk=500, normalize=True):
    """Connected components of the graph linking texts with char-TF-IDF cosine >= threshold.
    Returns (group_id per text, Counter of group sizes)."""
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse import coo_matrix
    from sklearn.feature_extraction.text import TfidfVectorizer
    if normalize:
        texts = [normalize_text(t) for t in texts]
    X = TfidfVectorizer(analyzer="char", ngram_range=ngram_range, sublinear_tf=True).fit_transform(texts)
    n = X.shape[0]
    rows, cols = [], []
    for s in range(0, n, chunk):
        S = (X[s:s + chunk] @ X.T).tocoo()
        keep = (S.data >= threshold) & ((S.row + s) < S.col)
        rows.append(S.row[keep] + s)
        cols.append(S.col[keep])
    r = np.concatenate(rows) if rows else np.array([], int)
    c = np.concatenate(cols) if cols else np.array([], int)
    G = coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    _, labels = connected_components(G, directed=False)
    return labels, Counter(Counter(labels).values())


def fingerprint(texts):
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def check_banking77():
    from datasets import load_dataset
    ds = load_dataset("PolyAI/banking77")
    names = ds["train"].features["label"].names
    missing = [h for h in BANKING77_H if h not in names]
    out = dict(K=len(names), missing_high_risk=missing, ok=not missing,
               train_per_class=dict(Counter(names[i] for i in ds["train"]["label"])),
               test_per_class=dict(Counter(names[i] for i in ds["test"]["label"])),
               label_descriptions_available=any(
                   k in ds["train"].features for k in ("label_text", "description", "label_description")))
    texts = list(ds["train"]["text"])
    out["fingerprint_train"] = fingerprint(texts)
    _, sizes = near_duplicate_groups(texts)
    out["near_duplicate_group_sizes"] = {int(k): int(v) for k, v in sizes.items()}
    return out


def check_goemotions():
    from datasets import load_dataset
    ds = load_dataset("google-research-datasets/go_emotions", "simplified")
    names = ds["train"].features["labels"].feature.names
    out = dict(K=len(names), splits={})
    if "text" in ds["train"].column_names:
        _, sizes = near_duplicate_groups(list(ds["train"]["text"]))
        out["near_duplicate_group_sizes"] = {int(k): int(v) for k, v in sizes.items()}
    for split in ds:
        labs = ds[split]["labels"]
        single = [l[0] for l in labs if len(l) == 1]
        out["splits"][split] = dict(total=len(labs), single_label=len(single),
                                    per_class={names[k]: int(v) for k, v in sorted(Counter(single).items())})
    return out


def check_newsgroups20():
    from sklearn.datasets import fetch_20newsgroups
    out = {}
    for subset in ("train", "test"):
        d = fetch_20newsgroups(subset=subset, remove=("headers", "footers", "quotes"))
        names = d.target_names
        out[subset] = dict(n=len(d.data), per_class={names[k]: int(v) for k, v in sorted(Counter(d.target).items())})
        if subset == "train":
            _, sizes = near_duplicate_groups(list(d.data))
            out[subset]["near_duplicate_group_sizes"] = {int(k): int(v) for k, v in sizes.items()}
    parent = {c: g for g, cs in NG20_GROUPS.items() for c in cs}
    out["all_classes_have_parent"] = all(n in parent for n in names)
    return out


CHECKS = {"banking77": check_banking77, "goemotions": check_goemotions, "newsgroups20": check_newsgroups20}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(CHECKS), choices=list(CHECKS))
    ap.add_argument("--out", default="data/manifests/data_manifest.json")
    a = ap.parse_args()
    manifest = {}
    for name in a.datasets:
        print("checking", name, flush=True)
        manifest[name] = CHECKS[name]()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
    print("wrote", a.out)
    bad = [k for k, v in manifest.items() if v.get("ok") is False]
    if bad:
        print("FAILED checks:", bad, "-> write an amendment before continuing (see AMENDMENTS.md)")
        sys.exit(1)


if __name__ == "__main__":
    main()
