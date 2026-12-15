"""PhishVN adapter: dataset files -> a clean table, group ids and roles.  v4 (A-016 draft).

Responsibility: everything that depends on how PhishVN is built (columns, tiers, duplicates, registrable domains, official splits) and
NOTHING about models or guarantees (no sklearn, no ctd.tiers).  Output: a pandas table with the columns of `TABLE_COLUMNS` and a
`role` per row.

What the positive class is (datasheet, section 2): `listed` = "domain listed by a Vietnamese anti-fraud feed"; credential phishing is
about 42.5% of the defensible positives.  We therefore call class 1 LISTED (fraud/abuse listing), never "phishing".

Roles (deterministic, hash-based, no RNG):
  official test rows           -> `dev` (exploration) or `final` (closed until the freeze), by hash of the registrable domain, FIXED salt
  official train + val rows    -> `fit` / `cal` / `sel`, by hash of the registrable domain, salt per partition seed
  pool rows whose registrable domain also occurs in the test rows -> `excluded` (group-conflict guard)
"""
import hashlib
import os
import re

import numpy as np
import pandas as pd

CLASSES = ("benign", "listed")
LABEL_MAP = {"benign": 0, "phishing": 1}          # the file says `phishing`; we call it `listed`
CORE_TIERS = ("gold", "silver")
BRONZE_TIERS = ("bronze",)
USECOLS = ["id", "label", "source", "tier", "split", "url_norm", "domain", "tld", "collected_at"]
TABLE_COLUMNS = ["id", "y", "source", "tier", "official_split", "url_norm", "host", "tld", "reg", "when", "year"]
# the ONLY column a scorer may read.  Everything else is metadata for roles and audits (see docs/PHISHVN_PROTOCOL.md section 3).
MODEL_INPUT = "url_norm"

# second-level public suffixes treated as ONE suffix (heuristic list, documented limitation; the dataset's own grouping is used for the official split)
SLD_SUFFIXES = frozenset("""com.vn net.vn org.vn edu.vn gov.vn ac.vn info.vn biz.vn pro.vn name.vn health.vn int.vn io.vn id.vn
co.uk org.uk ac.uk gov.uk com.au net.au org.au co.jp ne.jp or.jp com.cn net.cn org.cn com.br com.tw com.sg com.my co.id co.th co.kr
co.in com.hk com.tr com.mx com.ar com.ua co.nz co.za""".split())


def registrable(host):
    """Registrable domain of a host (heuristic: last two labels, three for the listed second-level suffixes)."""
    h = "" if host is None or (isinstance(host, float) and np.isnan(host)) else str(host).strip().lower()
    h = h.split("/")[0].split(":")[0].strip(".")
    p = [x for x in h.split(".") if x]
    if len(p) >= 3 and ".".join(p[-2:]) in SLD_SUFFIXES:
        return ".".join(p[-3:])
    return ".".join(p[-2:]) if len(p) >= 2 else h


def bucket(key, salt, mod=100):
    """Deterministic bucket in [0, mod) from SHA-256(salt|key).  Same on every machine."""
    return int(hashlib.sha256(("%s|%s" % (salt, key)).encode("utf-8")).hexdigest()[:8], 16) % mod


def find_base(root):
    for cand in (os.path.join(root, "data"), root):
        if os.path.exists(os.path.join(cand, "dataset_url.csv")):
            return cand
    raise FileNotFoundError("dataset_url.csv not found under %s (place the PhishVN open archive in data/raw/phishvn)" % root)


def load_table(root, tiers=CORE_TIERS, dedupe=True):
    """Read dataset_url.csv, drop the duplicate rows listed in url_duplicates.csv (as the dataset's own notes instruct), keep `tiers`."""
    base = find_base(root)
    df = pd.read_csv(os.path.join(base, "dataset_url.csv"), usecols=USECOLS, dtype=str, low_memory=False, keep_default_na=False)
    n_raw = len(df)
    if dedupe:
        dp = os.path.join(base, "url_duplicates.csv")
        if not os.path.exists(dp):
            raise FileNotFoundError("url_duplicates.csv missing (PhishVN v3.1.1 or later is required for deduplication)")
        drop = set(pd.read_csv(dp, usecols=["drop_id"], dtype=str)["drop_id"])
        df = df[~df["id"].isin(drop)]
    df = df[df["tier"].isin(tiers)].copy()
    df["y"] = df["label"].map(LABEL_MAP)
    if df["y"].isna().any():
        raise ValueError("unknown label values: %s" % sorted(df.loc[df["y"].isna(), "label"].unique()))
    df["y"] = df["y"].astype(int)
    df["official_split"] = df["split"]
    df["host"] = df["domain"].str.lower()
    df["tld"] = df["tld"].str.lower()
    df["reg"] = df["host"].map(registrable)
    df["when"] = pd.to_datetime(df["collected_at"], errors="coerce", dayfirst=True)
    df["year"] = df["when"].dt.year
    df = df[TABLE_COLUMNS].reset_index(drop=True)
    df.attrs["n_raw"] = n_raw
    return df


def interleave(counts):
    """Deterministic evenly interleaved slot pattern, e.g. {'fit':60,'cal':25,'sel':15} -> list of 100 roles (largest-deficit rule)."""
    total = sum(counts.values()); got = {k: 0 for k in counts}; out = []
    for i in range(total):
        k = max(counts, key=lambda r: (counts[r] * (i + 1) / total - got[r], -list(counts).index(r)))
        got[k] += 1; out.append(k)
    return out


def _group_roles(df, mask, salt, pattern, big_min):
    """Role of each registrable-domain group inside the rows `mask`.  Small groups: hash bucket -> role by the proportions of `pattern`.
    Big groups (>= big_min rows, a few hundred rows each in the .gov.vn registry) are ordered by hash and dealt out cyclically over
    `pattern`, so no role receives a disproportionate share of them.  Deterministic, no RNG."""
    sub = df.loc[mask, "reg"]
    size = sub.value_counts()
    big = sorted(size.index[size >= big_min], key=lambda r: (bucket(r, salt, 2 ** 32), r))
    out = {r: pattern[i % len(pattern)] for i, r in enumerate(big)}
    for r in size.index[size < big_min]:
        out[r] = pattern[bucket(r, salt, len(pattern))]
    return sub.map(out)


def assign_roles(df, fixed_salt, part_salt, test_dev_pct=50, fit_pct=60, cal_pct=25, big_min=20):
    """Role per row; see the module docstring.  Returns a Series aligned with df.index.
    Proportions are realised on a pattern of 100 slots (e.g. 60 fit, 25 cal, 15 sel)."""
    role = pd.Series("", index=df.index, dtype=object)
    is_test = (df["official_split"] == "test").values
    test_pat = interleave({"dev": test_dev_pct, "final": 100 - test_dev_pct})
    pool_pat = interleave({"fit": fit_pct, "cal": cal_pct, "sel": 100 - fit_pct - cal_pct})
    role[is_test] = _group_roles(df, is_test, fixed_salt, test_pat, big_min)
    role[~is_test] = _group_roles(df, ~is_test, part_salt, pool_pat, big_min)
    role[(~is_test) & df["reg"].isin(set(df.loc[is_test, "reg"])).values] = "excluded"
    return role


_SCHEME = re.compile(r"^[a-z][a-z0-9+.\-]*://", re.I)
INPUT_NORMALIZATIONS = ("none", "strip_scheme_www")


def strip_scheme_www(u):
    """Remove the URL scheme and a leading `www.`.  A-017: in the PhishVN core NO `listed` row uses https while 12% of the benign rows do
    (and `www.` is 12x more frequent among `listed` rows), and the dataset authors ask for `is_https` to be left out of models because it is a
    collection artefact.  `url_norm` still carries the scheme, so the scorers must not see it."""
    u = _SCHEME.sub("", str(u))
    return u[4:] if u[:4].lower() == "www." else u


def model_text(df, mask=False, normalization="none"):
    """The list of strings a scorer reads, in this order: (1) optional TLD mask (needs the raw url_norm: it locates the host), (2) optional
    normalisation.  `normalization` comes from the config (`data.input_normalization`); the default `none` reproduces A-016 exactly."""
    if normalization not in INPUT_NORMALIZATIONS:
        raise ValueError("unknown input normalization %r (allowed: %s)" % (normalization, INPUT_NORMALIZATIONS))
    s = mask_tld(df) if mask else df[MODEL_INPUT]
    if normalization == "strip_scheme_www":
        s = s.map(strip_scheme_www)
    return s.tolist()


def mask_tld(df):
    """URL strings with the top-level domain removed from the host (robustness check against the .vn shortcut)."""
    out = []
    for u, h, t in zip(df["url_norm"], df["host"], df["tld"]):
        # url_norm carries a scheme ("http://host/path"): remove the TLD from the first occurrence of the host after it
        i = u.find(h) if (t and h.endswith("." + t)) else -1
        if i >= 0:
            out.append(u[:i] + h[: -(len(t) + 1)] + u[i + len(h):])
        else:
            out.append(u)
    return pd.Series(out, index=df.index)


def drop_bronze_overlap(bronze, core):
    """Bronze rows whose registrable domain also occurs in the core (the datasheet reports 623 such domains): removed, so a stress test
    on the second source is not contaminated by domains the scorer was fitted on."""
    return bronze[~bronze["reg"].isin(set(core["reg"]))].reset_index(drop=True)


def partition_audit(df, role):
    """Counts and leakage checks of one partition.  No URL text in the output."""
    d = df.assign(role=role.values)
    out = {"n_rows": int(len(d)), "roles": {}}
    for r in ("fit", "cal", "sel", "dev", "final", "excluded"):
        m = d["role"] == r
        n1 = int(((d["y"] == 1) & m).sum()); n0 = int(((d["y"] == 0) & m).sum())
        yrs = d.loc[m & (d["y"] == 1), "year"].dropna()
        out["roles"][r] = dict(n=int(m.sum()), benign=n0, listed=n1, prior_listed=(n1 / (n0 + n1)) if (n0 + n1) else None,
                               groups=int(d.loc[m, "reg"].nunique()),
                               listed_year_min=int(yrs.min()) if len(yrs) else None, listed_year_max=int(yrs.max()) if len(yrs) else None)
    g = d[d["role"] != "excluded"].groupby("reg")["role"].nunique()
    out["groups_in_more_than_one_role"] = int((g > 1).sum())
    out["benign_sources"] = {r: d[(d["role"] == r) & (d["y"] == 0)]["source"].value_counts().to_dict() for r in ("fit", "cal", "sel", "dev", "final")}
    return out
