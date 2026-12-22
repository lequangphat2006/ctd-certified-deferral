"""P15 - diagnostics behind A-017 (EXPLORATORY).  Uses ONLY the `fit`, `sel`, `cal` and `dev` rows; the `final` rows are never loaded into a computation.

Four questions, primary scorer / mask / beta pair of the config, mean over partition seeds:
  A. Audit ablation of the two A-016 defects (dev rows):
       A016  = scheme kept, Tier E sample NOT shuffled      (reproduces the published numbers)
       +shuf = scheme kept, Tier E sample shuffled          (isolates the simulation bug: affects Tier E only)
       A017  = scheme and www removed, shuffled             (the corrected primary analysis)
  B. Label quality: listed auto-error for gold vs silver, same-distribution control (`sel` as target) vs `dev`.
  C. Temporal drift inside train+val only (listed rows <= 2021 for fit/cal; same period vs 2022), by tier.  Not confounded with the test split.
  D. The control and the dev numbers in B use the corrected input.

Usage (repo root):  python scripts/p15_phishvn_diagnostics.py [--seeds 0-9] [--resume] [--out results/p15_phishvn]
Each seed takes about a minute; --resume keeps finished seeds in <out>/_partial/.   Needs data/raw/phishvn and the roles of p12 (hash checked).
"""
import argparse, copy, hashlib, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import yaml
from ctd.adapters import phishvn as A
from ctd.experiments import phishvn as E
from p13_phishvn_tiers import load_roles, parse


def primary_row(rows, P):
    x = [r for r in rows if r["method"] == "mondrian" and r["prior"] == "natural" and r["beta_listed"] == P["beta_listed"] and r["beta_benign"] == P["beta_benign"]]
    assert len(x) == 1
    return x[0]


def tier_strata(strata):
    return {s["stratum"].split("=")[1]: (s["auto_err"], s["n"]) for s in strata if s["stratum"].startswith("listed:tier=")}


def tierE_cov(rows):
    v = [r["tierE_cover"] for r in rows if r["method"] == "mondrian"]
    return float(np.mean(v))


def one_seed(df, role, s, cfg, P):
    kind, mask = P["scorer"], P["mask_tld"]
    legacy = copy.deepcopy(cfg); legacy["data"]["input_normalization"] = "none"
    out = dict(seed=s)
    for name, c, shuf in (("A016", legacy, False), ("shuf", legacy, True), ("A017", cfg, True)):
        rows, strata, diag = E.run_partition(df, role, s, kind, mask, c, target="dev", u_shuffle=shuf)
        pr = primary_row(rows, P)
        out[name] = dict(auto_err_listed=pr["auto_err_listed"], defer_listed=pr["defer_listed"], auto_err_benign=pr["auto_err_benign"], tierE_cover=tierE_cov(rows),
                         n_listed=diag["n_target_listed"], tiers=tier_strata(strata), silver_share_cal=diag["silver_share_cal_listed"], silver_share_target=diag["silver_share_target_listed"])
    rows, strata, diag = E.run_partition(df, role, s, kind, mask, cfg, target="sel")      # same-distribution control (the scorer's setting was chosen on `sel`: slightly optimistic)
    pr = primary_row(rows, P)
    out["control"] = dict(auto_err_listed=pr["auto_err_listed"], tiers=tier_strata(strata), n_listed=diag["n_target_listed"], cov_listed=pr["cov_listed"])
    out["temporal"] = E.run_temporal_control(df, role, s, kind, mask, cfg)
    return out


def mean_tier(zs, key, tier):
    v = [(z[key]["tiers"][tier]) for z in zs if tier in z[key]["tiers"]]
    return (float(np.mean([a for a, _ in v])), float(np.mean([n for _, n in v]))) if v else (float("nan"), 0.0)


def summarize(zs, P, f):
    pb = P["beta_listed"]
    print("PhishVN diagnostics (A-017), scorer=%s mask_tld=%s, beta_L=%.2f beta_B=%.2f, mean over %d partition seeds, listed class" % (P["scorer"], P["mask_tld"], pb, P["beta_benign"], len(zs)), file=f)
    print("\nA. Audit ablation on dev (the seeds re-score the SAME dev rows)", file=f)
    print("   variant                      listed auto-err (target %.2f)   Tier E cover (nominal 0.95)" % pb, file=f)
    for k, lab in (("A016", "A-016 as published"), ("shuf", "+ shuffled Tier E sample"), ("A017", "+ no scheme / no www (A-017)")):
        n_l = zs[0][k]["n_listed"]; m = float(np.mean([z[k]["auto_err_listed"] for z in zs])); lo, hi = E.clopper_pearson(int(round(m * n_l)), n_l)
        print("   %-28s %.3f  [%.3f, %.3f] n=%d          %.3f" % (lab, m, lo, hi, n_l, float(np.mean([z[k]["tierE_cover"] for z in zs]))), file=f)
    print("\nB. Label quality (gold = verified, silver = in process): share of silver among listed rows and listed auto-err, A-017 input", file=f)
    print("   silver share of listed rows: cal %.2f | dev %.2f" % (np.mean([z["A017"]["silver_share_cal"] for z in zs]), np.mean([z["A017"]["silver_share_target"] for z in zs])), file=f)
    print("   target                          all            gold (n)            silver (n)", file=f)
    for key, lab in (("control", "same distribution (sel)"), ("A017", "dev 2023-2025")):
        a = float(np.mean([z[key]["auto_err_listed"] for z in zs])); g, ng = mean_tier(zs, key, "gold"); sv, ns = mean_tier(zs, key, "silver")
        print("   %-28s %.3f          %.3f (%4.0f)          %.3f (%4.0f)" % (lab, a, g, ng, sv, ns), file=f)
    print("\nC. Temporal drift inside train+val (fit/cal/sel listed rows <= 2021; no dev, no final rows). exact 95% CI of the mean count (seeds re-use the same rows: the CI is optimistic)", file=f)
    T = pd.DataFrame([r for z in zs for r in z["temporal"]])
    for (per, tr), x in T.groupby(["period", "tier"], sort=False):
        n = float(x.n.mean()); k = float((x.auto_err_listed * x.n).mean()); lo, hi = E.clopper_pearson(int(round(k)), int(round(n)))
        print("   %-24s %-6s n=%6.0f  auto-err %.3f [%.3f, %.3f]   defer %.3f   (n_cal listed %.0f)" % (per, tr, n, x.auto_err_listed.mean(), lo, hi, x.defer_listed.mean(), x.n_cal_listed.mean()), file=f)
    print("\nReading guide: rows of C with the same tier isolate time from label quality.  Everything here is exploratory (A-017); no number was used to pick a method.", file=f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "ctd_config_v4_phishvn.yaml")); ap.add_argument("--phishvn-dir", default=None)
    ap.add_argument("--splits-dir", default=os.path.join(ROOT, "splits", "phishvn")); ap.add_argument("--seeds", default=None)
    ap.add_argument("--resume", action="store_true"); ap.add_argument("--out", default=os.path.join(ROOT, "results", "p15_phishvn")); a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8")); P = cfg["primary"]; root = a.phishvn_dir or os.path.join(ROOT, cfg["data"]["path"])
    seeds = parse(a.seeds) if a.seeds else cfg["roles"]["seeds"]
    df = A.load_table(root, tuple(cfg["data"]["tiers_primary"]), cfg["data"]["dedupe"]); T = load_roles(cfg, df, a.splits_dir)
    os.makedirs(a.out, exist_ok=True); part = os.path.join(a.out, "_partial"); os.makedirs(part, exist_ok=True)
    key = hashlib.sha256(open(a.config, "rb").read().replace(b"\r\n", b"\n")).hexdigest()
    zs, t0 = [], time.time()
    for s in seeds:
        pf = os.path.join(part, "seed%d.json" % s)
        if a.resume and os.path.exists(pf):
            z = json.load(open(pf))
            if z.get("key") == key:
                zs.append(z["z"]); print("seed %d loaded" % s, flush=True); continue
        z = one_seed(df, T["role_s%d" % s], s, cfg, P)
        json.dump(dict(key=key, z=z), open(pf, "w")); zs.append(z); print("seed %d done (%.0fs)" % (s, time.time() - t0), flush=True)
    json.dump(zs, open(os.path.join(a.out, "diagnostics.json"), "w"), indent=0)
    with open(os.path.join(a.out, "summary.txt"), "w", encoding="utf-8") as f: summarize(zs, P, f)
    summarize(zs, P, sys.stdout)


if __name__ == "__main__":
    main()
