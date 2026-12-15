"""P13 - two-tier guarantees on PhishVN, DEV rows only (EXPLORATORY, A-016 draft, corrected by A-017).

Pipeline per partition seed: fit a URL scorer on `fit`, pick its setting on `sel`, certify thresholds on `cal` (Tier S), measure on the
`dev` half of the official test (labels used OFFLINE only to measure), bound the deferral workload from an unlabeled sample of `dev` (Tier E).
The `final` half is never loaded into any computation here (the library refuses; see src/ctd/experiments/phishvn.py).

Usage (repo root):
  python scripts/p13_phishvn_tiers.py [--seeds 0-9] [--scorers char_lr,lex_gbm] [--bronze] [--resume] [--out results/p13_phishvn]
  --resume: each finished seed is saved in <out>/_partial/; a rerun with --resume skips the seeds already saved for the SAME config text.
Needs: data/raw/phishvn (open archive), splits/phishvn/roles.csv written by p12 (hash checked).
"""
import argparse, hashlib, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import pandas as pd
import yaml
from ctd.adapters import phishvn as A
from ctd.experiments import phishvn as E


def parse(s):
    a, _, b = s.partition("-"); return list(range(int(a), int(b) + 1)) if b else [int(a)]


def load_roles(cfg, df, splits_dir):
    p = os.path.join(splits_dir, "roles.csv")
    want = open(os.path.join(splits_dir, "SHA256")).read().strip()
    if hashlib.sha256(open(p, "rb").read()).hexdigest() != want:
        raise SystemExit("roles.csv does not match splits/phishvn/SHA256: rerun scripts/p12_phishvn_prepare.py")
    T = pd.read_csv(p, dtype=str, keep_default_na=False)
    if list(T["id"]) != list(df["id"]):
        raise SystemExit("roles.csv does not match the table (different archive version or tiers): rerun p12")
    return T


def summarize(rows, strata, diag, cfg, f):
    P = cfg["primary"]; rows = pd.DataFrame(rows); S = pd.DataFrame(strata)
    def line(x, key): return "%.3f +- %.3f" % (x[key].mean(), x[key].std(ddof=0))
    print("=" * 100, file=f); print("PRIMARY scorer=%s mask_tld=%s, natural target prior, DEV rows, mean +- sd over partition seeds" % (P["scorer"], P["mask_tld"]), file=f)
    base = rows[(rows.scorer == P["scorer"]) & (rows.mask_tld == P["mask_tld"]) & (rows.prior == "natural")]
    print("beta_L beta_B method      | listed: auto-err (<=beta_L?)  cov   defer | benign: auto-err  | workload(defer) | seeds with listed auto-err > beta_L", file=f)
    for bh in cfg["guarantees"]["beta_listed"]:
        for bb in cfg["guarantees"]["beta_benign"]:
            for m in ("mondrian", "marginal", "softmax", "always_auto"):
                x = base[(base.beta_listed == bh) & (base.beta_benign == bb) & (base.method == m)]
                if x.empty: continue
                print(" %.2f  %.2f  %-11s | %s  %s  %s | %s | %s | %d/%d" % (bh, bb, m, line(x, "auto_err_listed"), line(x, "cov_listed") if m in ("mondrian", "marginal") else "   n/a     ",
                      line(x, "defer_listed"), line(x, "auto_err_benign"), line(x, "defer"), int((x.auto_err_listed > bh).sum()), len(x)), file=f)
    D0 = pd.DataFrame(diag); D0 = D0[(D0.scorer == P["scorer"]) & (D0.mask_tld == P["mask_tld"])]
    pr = base[(base.beta_listed == P["beta_listed"]) & (base.beta_benign == P["beta_benign"]) & (base.method == "mondrian")]
    if len(pr) and len(D0):
        n_l = int(round(D0.n_target_listed.mean())); k_l = int(round(pr.auto_err_listed.mean() * n_l)); lo, hi = E.clopper_pearson(k_l, n_l)
        print("PRIMARY ENDPOINT listed auto-err %.3f, exact 95%% CI [%.3f, %.3f] from n=%d dev listed rows. The %d seeds re-score the SAME dev rows: they are not %d independent replications." % (
            pr.auto_err_listed.mean(), lo, hi, n_l, len(pr), len(pr)), file=f)
    print("\nTier E (Mondrian): share of unlabeled-sample draws whose upper bound covered the true deferral rate, over all cells (nominal %.2f):" % (1 - cfg["guarantees"]["delta_e"]), file=f)
    te = rows[rows.method == "mondrian"]
    print("  covered %.3f of %d cells; mean UB - truth = %.4f" % (te.tierE_cover.mean(), len(te), (te.tierE_ub - te.tierE_truth).mean()), file=f)
    print("\nOther scorers / masks at the primary beta pair (listed auto-err, defer_listed, workload at natural prior):", file=f)
    for (sc, mk), x in rows[(rows.method == "mondrian") & (rows.prior == "natural") & (rows.beta_listed == P["beta_listed"]) & (rows.beta_benign == P["beta_benign"])].groupby(["scorer", "mask_tld"]):
        print("  %-8s mask_tld=%-5s auto-err_L %s | defer_L %s | workload %s | status CERTIFIED (= enough calibration labels, NOT a drift check) in %d/%d" % (sc, mk, line(x, "auto_err_listed"), line(x, "defer_listed"), line(x, "defer"), int((x.status == "CERTIFIED").sum()), len(x)), file=f)
    print("\nStrata (primary scorer, primary beta pair, mean over seeds):", file=f)
    ss = S[(S.scorer == P["scorer"]) & (S.mask_tld == P["mask_tld"]) & (~S.stratum.str.startswith("bronze"))]
    for st, x in ss.groupby("stratum"): print("  %-26s n=%5.0f auto-err %.3f defer %.3f" % (st, x.n.mean(), x.auto_err.mean(), x.defer.mean()), file=f)
    bz = S[(S.scorer == P["scorer"]) & (S.mask_tld == P["mask_tld"]) & (S.stratum.str.startswith("bronze"))]
    if len(bz):
        print("\nBRONZE source-shift stress (all rows are `listed`; 'cov' should be >= 1-beta_L if the guarantee transferred):", file=f)
        for (st, bh), x in bz.groupby(["stratum", "beta_listed"]): print("  %-16s beta_L=%.2f n=%d cov %.3f auto-err(miss) %.3f defer %.3f" % (st, bh, x.n.mean(), x.cov_listed.mean(), x.auto_err.mean(), x.defer.mean()), file=f)
    D = pd.DataFrame(diag)
    Dp = D[(D.scorer == P["scorer"]) & (D.mask_tld == P["mask_tld"])]
    print("\nLabel-quality mix of the listed rows (share of silver): calibration %.2f, dev %.2f  (A-017: shift in time and in label quality are confounded here; see scripts/p15_phishvn_diagnostics.py)" % (
        Dp.silver_share_cal_listed.mean(), Dp.silver_share_target_listed.mean()), file=f)
    print("\nDiagnostics (primary scorer): KS(cal vs dev) of P(listed): benign %.3f, listed %.3f | mean P(listed|listed): cal %.3f, dev %.3f | accuracy on dev %.3f" % (
        D[(D.scorer == P["scorer"]) & (D.mask_tld == P["mask_tld"])].ks_benign.mean(), D[(D.scorer == P["scorer"]) & (D.mask_tld == P["mask_tld"])].ks_listed.mean(),
        D[(D.scorer == P["scorer"]) & (D.mask_tld == P["mask_tld"])].mean_p_listed_cal.mean(), D[(D.scorer == P["scorer"]) & (D.mask_tld == P["mask_tld"])].mean_p_listed_target.mean(),
        D[(D.scorer == P["scorer"]) & (D.mask_tld == P["mask_tld"])].accuracy_target.mean()), file=f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "ctd_config_v4_phishvn.yaml"))
    ap.add_argument("--phishvn-dir", default=None); ap.add_argument("--splits-dir", default=os.path.join(ROOT, "splits", "phishvn"))
    ap.add_argument("--seeds", default=None); ap.add_argument("--scorers", default=None); ap.add_argument("--bronze", action="store_true"); ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "p13_phishvn")); a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8")); root = a.phishvn_dir or os.path.join(ROOT, cfg["data"]["path"])
    seeds = parse(a.seeds) if a.seeds else cfg["roles"]["seeds"]; scorers = a.scorers.split(",") if a.scorers else cfg["scorers"]
    df = A.load_table(root, tuple(cfg["data"]["tiers_primary"]), cfg["data"]["dedupe"]); T = load_roles(cfg, df, a.splits_dir)
    bronze = None
    if a.bronze:
        b = A.load_table(root, tuple(cfg["data"]["tiers_stress"]), cfg["data"]["dedupe"]); bronze = A.drop_bronze_overlap(b, df)
        print("bronze stress rows: %d (after removing %d rows whose registrable domain occurs in the core)" % (len(bronze), len(b) - len(bronze)))
    rows, strata, diag, t0 = [], [], [], time.time()
    os.makedirs(a.out, exist_ok=True); part = os.path.join(a.out, "_partial"); os.makedirs(part, exist_ok=True)
    key = hashlib.sha256(open(a.config, "rb").read().replace(b"\r\n", b"\n") + ("|%s|%s|%s" % (",".join(scorers), a.bronze, "")).encode()).hexdigest()
    for s in seeds:
        pf = os.path.join(part, "seed%d.json" % s)
        if a.resume and os.path.exists(pf):
            z = json.load(open(pf))
            if z.get("key") == key:
                rows += z["rows"]; strata += z["strata"]; diag += z["diag"]; print("seed %d loaded from %s" % (s, pf), flush=True); continue
        role = T["role_s%d" % s]; r_s, st_s, dg_s = [], [], []
        for kind in scorers:
            for mask in cfg["mask_tld"]:
                r, st, dg = E.run_partition(df, role, s, kind, mask, cfg, target="dev", bronze=bronze)
                r_s += r; st_s += st; dg_s.append(dg)
        json.dump(dict(key=key, rows=r_s, strata=st_s, diag=dg_s), open(pf, "w"))
        rows += r_s; strata += st_s; diag += dg_s
        print("seed %d done (%.0fs)" % (s, time.time() - t0), flush=True)
    json.dump(rows, open(os.path.join(a.out, "tiers_phishvn_dev.json"), "w"), indent=0)
    json.dump(strata, open(os.path.join(a.out, "strata_phishvn_dev.json"), "w"), indent=0)
    json.dump(diag, open(os.path.join(a.out, "diagnostics_phishvn_dev.json"), "w"), indent=0)
    with open(os.path.join(a.out, "summary_dev.txt"), "w", encoding="utf-8") as f: summarize(rows, strata, diag, cfg, f)
    summarize(rows, strata, diag, cfg, sys.stdout)


if __name__ == "__main__":
    main()
