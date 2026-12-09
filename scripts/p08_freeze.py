r"""P0.8 - freeze the protocol BEFORE the Eval-pool is opened.

Writes results\freeze\FREEZE.json containing the SHA-256 of the configuration, the specification, the amendment log, the
source code, the split files and (optionally) every logits file, plus a statement of what is still pending. The Phase 2 script
(`p2_baseline_comparison.py`) refuses to run unless this file exists AND every hash still matches, so the Eval-pool cannot be
opened after a silent change of the protocol. This is the file-based counterpart of the git tag v2.0 (create the tag too:
`git tag v2.0`).

Items that MUST be finished by you before freezing (the script lists them and asks for --confirm):
  1. Literature check (2025-2026) done and written into docs\LITERATURE_CHECK.md (a template is provided; nothing was searched for you).
  2. P0.7 on 10 real seeds; eps multiplier (A-012, from p07c) and r* rule (A-013) locked on D_grid only (A-011 voided A-007/A-008).
  3. Preregistration text finished (OSF) with the final config hash.

WINDOWS (PowerShell, from the repo root, venv active):
    python scripts\p08_freeze.py                      # dry run: prints what would be frozen and what is missing
    python scripts\p08_freeze.py --confirm            # writes results\freeze\FREEZE.json
    python scripts\p08_freeze.py --check              # verifies an existing freeze (used by Phase 2)
"""
import argparse
import glob
import json
import re
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from ctd import realdata as R  # noqa: E402

FREEZE = os.path.join(ROOT, "results", "freeze", "FREEZE.json")


def tracked_files():
    pats = ["configs/*.yaml", "docs/SPEC.md", "AMENDMENTS.md", "src/ctd/*.py", "scripts/*.py",
            "splits/*/split_ids.json", "splits/*/split_meta.json", "logits/*/*/seed*.npz", "logits/*/*/seed*.meta.json"]
    out = []
    for p in pats:
        out += glob.glob(os.path.join(ROOT, *p.split("/")))
    return sorted(set(f for f in out if "synthetic" not in f.replace("\\", "/").split("/")))


def hashes():
    return {os.path.relpath(f, ROOT).replace("\\", "/"): R.sha256_file(f) for f in tracked_files()}


MIN_SEEDS = 10


def checklist():
    miss = []
    lit = os.path.join(ROOT, "docs", "LITERATURE_CHECK.md")
    t = open(lit, encoding="utf-8").read() if os.path.exists(lit) else ""
    if not re.search(r"(?m)^STATUS: DONE\s*$", t) or not re.search(r"(?m)^VERIFIED_BY_AUTHOR: yes\s*$", t):
        miss.append("docs/LITERATURE_CHECK.md needs 'STATUS: DONE' and 'VERIFIED_BY_AUTHOR: yes' (after YOU opened and read every source)")
    am = open(os.path.join(ROOT, "AMENDMENTS.md"), encoding="utf-8").read()
    for a in ("A-011", "A-012", "A-013"):
        if f"### {a}" not in am:
            miss.append(f"AMENDMENTS.md has no recorded entry '### {a}'")
    for a in ("A-012", "A-013"):
        i = am.find(f"### {a}")
        if i >= 0:
            head = am[i:i + 200].split("\n")[0]
            body = am[i:].split("\n### ")[0]
            if "VOID" in head or "PROVISIONAL" in body.upper():
                miss.append(f"{a} is VOID / PROVISIONAL")
    if os.path.isdir(os.path.join(ROOT, "logits", "goemotions", "synthetic")) or glob.glob(os.path.join(ROOT, "logits", "*", "synthetic")):
        miss.append("a 'synthetic' logits folder exists under logits/ - delete it (smoke-test data must never be frozen)")
    seeds = set()
    for f in glob.glob(os.path.join(ROOT, "logits", "*", "*", "seed*.npz")):
        if not f.endswith("_eval.npz"):
            seeds.add((os.path.dirname(f), R.parse_seed(f)))
    per = {}
    for d, s_ in seeds:
        per.setdefault(d, set()).add(s_)
    if not per or max(len(v) for v in per.values()) < MIN_SEEDS:
        miss.append(f"fewer than {MIN_SEEDS} real seeds of logits (train seeds 0-9)")
    ok = False
    for jp in glob.glob(os.path.join(ROOT, "results", "p07", "*.json")):
        try:
            rows = json.load(open(jp, encoding="utf-8"))["rows"]
        except Exception:
            continue
        if len({r["seed"] for r in rows}) >= MIN_SEEDS:
            ok = True
    if not ok:
        miss.append(f"no P0.7 result in results/p07 covering >= {MIN_SEEDS} seeds (run.ps1 p07)")
    if not glob.glob(os.path.join(ROOT, "results", "p07c", "*.json")):
        miss.append("no eps calibration in results/p07c (run.ps1 p07c) - needed for A-012")
    return miss


def check():
    if not os.path.exists(FREEZE):
        return ["results/freeze/FREEZE.json does not exist (run scripts/p08_freeze.py --confirm after P0.7 / P0.8 are done)"]
    old = json.load(open(FREEZE, encoding="utf-8"))["sha256"]
    new = hashes()
    errs = []
    for k, v in old.items():
        if k not in new:
            errs.append(f"frozen file missing: {k}")
        elif new[k] != v:
            errs.append(f"frozen file CHANGED after the freeze: {k}")
    for k in new:
        if k not in old and (k.startswith("logits/") or k.startswith("splits/") or k.startswith("src/") or k.startswith("configs/")):
            errs.append(f"new file not covered by the freeze: {k}")
    return errs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        errs = check()
        print("FREEZE OK" if not errs else "FREEZE PROBLEM:\n  - " + "\n  - ".join(errs))
        sys.exit(1 if errs else 0)
    miss = checklist()
    h = hashes()
    print(f"{len(h)} files would be frozen.")
    if miss:
        print("NOT READY TO FREEZE. Still missing:")
        for m in miss:
            print("  -", m)
    if not a.confirm:
        print("dry run only (add --confirm to write the freeze)")
        sys.exit(0 if not miss else 1)
    if miss:
        sys.exit("refusing to freeze while items are missing")
    os.makedirs(os.path.dirname(FREEZE), exist_ok=True)
    with open(FREEZE, "w", encoding="utf-8") as f:
        json.dump(dict(frozen_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), sha256=h, eval_pool_prior_contact_see_AMENDMENTS_A006_A011=True), f, indent=1)
    print("written", FREEZE, "- now create the git tag v2.0 and finish the OSF preregistration")
