"""P13b  Freeze of the PhishVN protocol (A-016).  Dry-run by default; --confirm writes freeze/phishvn_freeze.json.
Refuses unless: (1) docs/LITERATURE_CHECK.md says STATUS: DONE and VERIFIED_BY_AUTHOR: yes,
(2) AMENDMENTS.md holds an A-016 AND an A-017 heading, neither containing the word DRAFT, (3) config meta.final_opened is false,
(4) splits/phishvn/roles.csv matches its SHA256 file, (5) the git tree is clean and HEAD is recorded (HEAD must already be pushed: checked by the user, see HUONG_DAN_V4_VI.md).
Does NOT read any `final` row."""
import argparse, hashlib, json, os, re, subprocess, sys, datetime
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FILES = ["configs/ctd_config_v4_phishvn.yaml", "docs/PHISHVN_PROTOCOL.md", "docs/ARCHITECTURE.md", "splits/phishvn/roles.csv",
         "src/ctd/contract.py", "src/ctd/m07.py", "src/ctd/tiers.py", "src/ctd/adapters/phishvn.py", "src/ctd/scorers/url_char.py",
         "src/ctd/experiments/phishvn.py", "scripts/p12_phishvn_prepare.py", "scripts/p13_phishvn_tiers.py", "scripts/p14_phishvn_final.py",
         "scripts/p15_phishvn_diagnostics.py"]


def sha(p):
    h = hashlib.sha256()
    with open(os.path.join(ROOT, p), "rb") as f:
        h.update(f.read().replace(b"\r\n", b"\n"))      # line-ending independent (Windows checkouts)
    return h.hexdigest()


def git(*a):
    try:
        return subprocess.check_output(("git",) + a, cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--confirm", action="store_true"); a = ap.parse_args()
    problems = []
    lit = open(os.path.join(ROOT, "docs/LITERATURE_CHECK.md"), encoding="utf-8").read()
    if not (re.search(r"^STATUS:\s*DONE\b", lit, re.M) and re.search(r"^VERIFIED_BY_AUTHOR:\s*yes\b", lit, re.M | re.I)):
        problems.append("docs/LITERATURE_CHECK.md must contain 'STATUS: DONE' and 'VERIFIED_BY_AUTHOR: yes' (the author reads every source)")
    am = open(os.path.join(ROOT, "AMENDMENTS.md"), encoding="utf-8").read()
    h = re.search(r"^#+\s*A-016\b.*$", am, re.M)
    if not h: problems.append("AMENDMENTS.md has no A-016 heading")
    elif "DRAFT" in h.group(0).upper(): problems.append("A-016 is still marked DRAFT")
    h17 = re.search(r"^#+\s*A-017\b.*$", am, re.M)
    if not h17: problems.append("AMENDMENTS.md has no A-017 heading (the corrections of the A-016 review)")
    elif "DRAFT" in h17.group(0).upper(): problems.append("A-017 is still marked DRAFT")
    cfg = open(os.path.join(ROOT, "configs/ctd_config_v4_phishvn.yaml"), encoding="utf-8").read()
    if not re.search(r"final_opened:\s*false", cfg): problems.append("config meta.final_opened must be false before the freeze")
    want = open(os.path.join(ROOT, "splits/phishvn/SHA256")).read().split()[0]
    if sha("splits/phishvn/roles.csv") != want: problems.append("roles.csv does not match splits/phishvn/SHA256 (rerun p12)")
    dirty = git("status", "--porcelain")
    if dirty: problems.append("git tree is not clean (commit first)")
    head = git("rev-parse", "HEAD")
    if not head: problems.append("git HEAD unavailable")
    if os.path.exists(os.path.join(ROOT, "freeze/phishvn_freeze.json")): problems.append("a freeze already exists; never overwrite it")
    rec = dict(protocol="A-016", created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), git_head=head,
               files={p: sha(p) for p in FILES if os.path.exists(os.path.join(ROOT, p))},
               a016_block_sha256=hashlib.sha256(am[h.start():].split("\n## ")[0].encode()).hexdigest() if h else None,
               a017_block_sha256=hashlib.sha256(am[h17.start():].split("\n## ")[0].encode()).hexdigest() if h17 else None,
               literature_check_sha256=sha("docs/LITERATURE_CHECK.md"))
    print(json.dumps(rec, indent=2))
    if problems:
        print("\nNOT FROZEN:"); [print(" -", p) for p in problems]; sys.exit(1)
    if not a.confirm:
        print("\nDry run OK.  Add --confirm to write freeze/phishvn_freeze.json."); return
    os.makedirs(os.path.join(ROOT, "freeze"), exist_ok=True)
    json.dump(rec, open(os.path.join(ROOT, "freeze/phishvn_freeze.json"), "w"), indent=2, sort_keys=True)
    print("\nfreeze written.  Commit AND push it, then run p14.")


if __name__ == "__main__":
    main()
