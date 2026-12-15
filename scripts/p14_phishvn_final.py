"""P14  Open the PhishVN `final` rows EXACTLY ONCE (confirmatory analysis of A-016).
Requires freeze/phishvn_freeze.json whose recorded file hashes still match, and refuses to run twice (results/p14_phishvn/EVAL_LOG.json)."""
import argparse, json, os, sys, datetime, hashlib
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.dirname(__file__))
import yaml, pandas as pd
from ctd.adapters import phishvn as A
from ctd.experiments import phishvn as E
from p13b_freeze_phishvn import sha
from p13_phishvn_tiers import load_roles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs/ctd_config_v4_phishvn.yaml"))
    ap.add_argument("--phishvn-dir", default=None); ap.add_argument("--open-final", action="store_true")
    a = ap.parse_args()
    out = os.path.join(ROOT, "results/p14_phishvn"); log = os.path.join(out, "EVAL_LOG.json")
    if os.path.exists(log): sys.exit("final rows were already opened (see %s). A second opening is not allowed." % log)
    fp = os.path.join(ROOT, "freeze/phishvn_freeze.json")
    if not os.path.exists(fp): sys.exit("no freeze: run scripts/p13b_freeze_phishvn.py --confirm, commit and push it first")
    fr = json.load(open(fp))
    bad = [p for p, h in fr["files"].items() if sha(p) != h]
    if bad: sys.exit("files changed since the freeze: %s" % bad)
    if not a.open_final: sys.exit("dry check passed. Add --open-final to open the final rows (irreversible).")
    cfg = yaml.safe_load(open(a.config)); P = cfg["primary"]
    df = A.load_table(a.phishvn_dir or os.path.join(ROOT, cfg["data"]["path"]), tiers=tuple(cfg["data"]["tiers_primary"]))
    T = load_roles(cfg, df, os.path.join(ROOT, "splits/phishvn"))   # hash-checked
    os.makedirs(out, exist_ok=True)
    json.dump(dict(opened_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), freeze_sha256=sha("freeze/phishvn_freeze.json")),
              open(log, "w"), indent=2)                         # written BEFORE the analysis: a crash still counts as opened
    allrows = []
    for s in cfg["roles"]["seeds"]:
        rows, strata, diag = E.run_partition(df, T["role_s%d" % s], s, P["scorer"], P["mask_tld"], cfg, target="final", allow_final=True)
        allrows += rows
    json.dump(allrows, open(os.path.join(out, "tiers_phishvn_final.json"), "w"))
    print("final rows analysed:", len(allrows), "cells; see results/p14_phishvn")


if __name__ == "__main__":
    main()
