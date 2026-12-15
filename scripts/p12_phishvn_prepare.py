"""P12 - PhishVN partitions: roles for every partition seed + audit.  (A-016 draft, no model, no scoring.)

Writes
  splits/phishvn/roles.csv        id, official_split, role_s0 ... role_s9    (ids only: no URL text, no labels)
  splits/phishvn/SHA256           hash of roles.csv (the experiment scripts refuse a mismatch)
  results/p12_phishvn/partition_audit.json   counts per role x class, group-leakage check, listed-year ranges, benign sources

Usage (repo root):  python scripts/p12_phishvn_prepare.py [--phishvn-dir data/raw/phishvn] [--config configs/ctd_config_v4_phishvn.yaml]
"""
import argparse, hashlib, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import pandas as pd
import yaml
from ctd.adapters import phishvn as A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "ctd_config_v4_phishvn.yaml"))
    ap.add_argument("--phishvn-dir", default=None)
    ap.add_argument("--out-splits", default=os.path.join(ROOT, "splits", "phishvn"))
    ap.add_argument("--out-results", default=os.path.join(ROOT, "results", "p12_phishvn"))
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    root = a.phishvn_dir or os.path.join(ROOT, cfg["data"]["path"])
    R = cfg["roles"]
    df = A.load_table(root, tuple(cfg["data"]["tiers_primary"]), cfg["data"]["dedupe"])
    print("rows in the file:", df.attrs["n_raw"], "| core (gold+silver) after deduplication:", len(df), "| classes:", df["y"].value_counts().sort_index().to_dict())
    table = pd.DataFrame({"id": df["id"], "official_split": df["official_split"]})
    audits = {}
    for s in R["seeds"]:
        role = A.assign_roles(df, R["fixed_salt"], R["part_salt_prefix"] + str(s), R["test_dev_pct"], R["fit_pct"], R["cal_pct"])
        table["role_s%d" % s] = role.values
        audits["seed%d" % s] = A.partition_audit(df, role)
        assert audits["seed%d" % s]["groups_in_more_than_one_role"] == 0, "registrable-domain group leakage between roles"
    os.makedirs(a.out_splits, exist_ok=True); os.makedirs(a.out_results, exist_ok=True)
    p = os.path.join(a.out_splits, "roles.csv"); table.to_csv(p, index=False, lineterminator="\n")
    h = hashlib.sha256(open(p, "rb").read()).hexdigest(); open(os.path.join(a.out_splits, "SHA256"), "w").write(h + "\n")
    s0 = audits["seed0"]["roles"]
    summary = dict(n_raw=int(df.attrs["n_raw"]), n_core=int(len(df)), roles_sha256=h, config=os.path.basename(a.config),
                   fixed_roles={r: s0[r] for r in ("dev", "final")},
                   per_seed_n_cal_listed=[audits["seed%d" % s]["roles"]["cal"]["listed"] for s in R["seeds"]],
                   per_seed_n_fit_listed=[audits["seed%d" % s]["roles"]["fit"]["listed"] for s in R["seeds"]],
                   per_seed_n_sel_listed=[audits["seed%d" % s]["roles"]["sel"]["listed"] for s in R["seeds"]],
                   per_seed_excluded=[audits["seed%d" % s]["roles"]["excluded"]["n"] for s in R["seeds"]])
    json.dump(dict(summary=summary, audits=audits), open(os.path.join(a.out_results, "partition_audit.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))
    print("seed0 roles:"); [print(" ", r, v) for r, v in s0.items()]
    print("roles.csv sha256:", h)


if __name__ == "__main__":
    main()
