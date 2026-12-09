r"""PHASE 2 - true-risk evaluation on the Eval-pool: CTD vs LTT-style baselines (like-for-like). OPENS THE EVAL-POOL.

This is the old `p08_baseline_comparison.py`, renamed and corrected. It was renamed because it reads the Eval-pool, which the
protocol allows only AFTER the freeze (P0.8). The script therefore
  * refuses to run without `--open-eval-pool`,
  * refuses to run unless results\freeze\FREEZE.json exists and every frozen file still has the same hash (p08_freeze.py),
  * appends an entry to results\eval_pool_log.json BEFORE the first Eval label is read (the Eval-pool can be opened once;
    every later analysis that uses it is exploratory, see AMENDMENTS.md).

Methods (the SAME U sample, eps_hat, D_grid, D_cert and certificate machinery for all):
  CTD            cost-sensitive score, loss C2, r* from R_oracle(C2) with the chosen r* rule
  LTT_C2         score 1 - p (no cost sensitivity), loss C2, SAME r*  <- the fair comparison
  LTT_C0         score 1 - p, loss 0/1, own r* from R_oracle(C0); reported for context only (its guarantee is for another loss)
  argmax, Bayes  NOT certified references (no guarantee)
Honesty notes
  * "LTT-style" = same certificate machinery with another score. It is NOT the reference implementation of Learn-then-Test; the
    SPEC requires comparison with the reference implementation before anything goes into a paper.
  * run_cert selects the certifiable configuration with the SMALLEST defer rate, so defer ~ 0 is a consequence of that rule;
    shortlist rate and R_true are the informative columns.
  * True risk = class-conditional Eval means weighted by the simulated target prior pi_t.

WINDOWS (PowerShell, from the repo root, venv active):
    python scripts\p2_baseline_comparison.py --open-eval-pool --rule gamma0.5
    python scripts\p2_baseline_comparison.py --open-eval-pool --rule gamma0.5 --tvds 0.0 0.2 --n-boot 500
"""
import argparse
import csv
import json
import os
import sys
import time
from contextlib import contextmanager

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ctd import phase0 as P  # noqa: E402
from ctd import realdata as R  # noqa: E402
import p07_feasibility as F7  # noqa: E402
import p08_freeze as FR  # noqa: E402


def ltt_score(Pt, Lbar, lam):
    return 1.0 - Pt


@contextmanager
def ltt_scoring():
    old = (P.scores, P.LAMS)
    P.scores, P.LAMS = ltt_score, (0.0,)
    try:
        yield
    finally:
        P.scores, P.LAMS = old


def load_eval(logits_path, D):
    ep = logits_path[:-4] + "_eval.npz"
    e = np.load(ep, allow_pickle=False)
    return dict(P_eval=R.apply_softmax(e["logits_eval"], D["temp"]), y_eval=e["y_eval"], ids_eval=e["ids_eval"])


def evaluate_policy(D, E, res, Lbar, score_fn, pi_t, kmax, r_star):
    K, y, H = D["K"], E["y_eval"], D["H"]
    Pt = P.norm_rows(E["P_eval"] * res["wt"])
    S = score_fn(Pt, Lbar, res["lam"])
    q = float(res["q"])
    loss, _ = P.policy_eval(Pt, S, np.array([q]), kmax, Lbar, y, P.lbar_h(Lbar))
    C = S <= q
    size = C.sum(1)
    auto, short = size == 1, (size >= 2) & (size <= kmax)
    defer = ~(auto | short)
    yh = np.where(C, Pt, -1.0).argmax(1)
    miss = auto & np.isin(y, H) & ~np.isin(yh, H)
    cm = R.class_cond_mean(miss, y, K)
    out = dict(R_true=R.target_weighted(loss[:, 0], y, pi_t, K), defer=R.target_weighted(defer, y, pi_t, K),
               short=R.target_weighted(short, y, pi_t, K), auto=R.target_weighted(auto, y, pi_t, K),
               hr_miss=float((pi_t[H] * cm[H]).sum() / pi_t[H].sum()))
    out["violation"] = bool(out["R_true"] > r_star)
    return out


def reference_risks(D, E, scen, L2, kmax):
    y, K, pi_t = E["y_eval"], D["K"], scen["pi_t"]
    r_arg = R.target_weighted(L2[y, E["P_eval"].argmax(1)], y, pi_t, K)
    Pt = P.norm_rows(E["P_eval"] * scen["w_hat"])
    r_bayes = R.target_weighted(P.bayes_realized_loss(Pt, L2, y, kmax), y, pi_t, K)
    return r_arg, r_bayes


def open_eval_pool_or_die(args):
    errs = FR.check()
    if errs:
        sys.exit("Eval-pool stays CLOSED. Freeze check failed:\n  - " + "\n  - ".join(errs))
    logp = os.path.join(ROOT, "results", "eval_pool_log.json")
    log = json.load(open(logp, encoding="utf-8")) if os.path.exists(logp) else []
    official = [e for e in log if e.get("status") == "official"]
    if official and not args.again:
        sys.exit(f"The Eval-pool was already opened officially ({official[0]['opened_utc']}). Pass --again to repeat; the new run is then "
                 "EXPLORATORY and must be labelled so.")
    pilots = [e for e in log if e.get("status") != "official"]
    if log:
        print(f"DISCLOSURE: {len(log)} earlier Eval-pool contact(s) are logged (pilot / exploratory). Report them (AMENDMENTS A-006, A-011).")
    print("DISCLOSURE: the retracted pipeline also touched Eval (A-006). Label results 'exploratory w.r.t. Eval contact' unless an amendment says otherwise.")
    log.append(dict(opened_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), script="p2_baseline_comparison.py",
                    args=vars(args), status="exploratory" if official else "official", prior_pilot_contacts=len(pilots)))
    os.makedirs(os.path.dirname(logp), exist_ok=True)
    json.dump(log, open(logp, "w", encoding="utf-8"), indent=1)


def run_seed(path, a, rule):
    D = R.load_seed_data(path, a.splits)
    K, kmax = D["K"], R.kmax_for(D["K"])
    E = load_eval(path, D)
    L2, L0 = P.build_cost(K, D["H"], "C2"), P.build_cost(K, D["H"], "C0")
    rows = []
    for w in R.health_warnings(D):
        print(f"  WARNING seed{D['seed_idx']}: {w}")
    for tvd in a.tvds:
        for shape in (("random",) if tvd == 0 else a.shapes):
            scen = R.make_scenario(D, tvd, shape, a.u_size, a.n_boot, eps_mult=a.eps_mult)
            R2, R0 = R.oracle_risk(D, scen, L2, kmax), R.oracle_risk(D, scen, L0, kmax)
            r2, r0 = R.r_star_from_rule(R2, rule), R.r_star_from_rule(R0, rule)
            r_arg, r_bayes = reference_risks(D, E, scen, L2, kmax)
            base = dict(seed=D["seed_idx"], tvd=float(tvd), shape=shape, rule=R.rule_name(rule), u_size=a.u_size,
                        eps_true=scen["eps_true"], eps_hat=scen["eps_hat"], r_star_C2=r2, r_star_C0=r0, R_oracle_C2=R2,
                        ref_argmax_riskC2=r_arg, ref_bayes_riskC2=r_bayes, temp=D["temp"], acc_src=D["acc_src"])
            for name, Lbar, r_star, is_ltt, score_fn in (("CTD", L2, r2, False, P.scores), ("LTT_C2", L2, r2, True, ltt_score),
                                                         ("LTT_C0", L0, r0, True, ltt_score)):
                row = dict(base, method=name, r_star_used=r_star)
                if r_star >= P.C_D:
                    row["status"] = "DROPPED"
                    rows.append(row)
                    continue
                if is_ltt:
                    with ltt_scoring():
                        res = R.certify(D, scen["w_hat"], scen["eps_hat"], "adapt", Lbar, r_star, kmax)
                else:
                    res = R.certify(D, scen["w_hat"], scen["eps_hat"], "adapt", Lbar, r_star, kmax)
                row["status"] = "CERTIFIED" if res["certified"] else "NC"
                if res["certified"]:
                    m2 = evaluate_policy(D, E, res, L2, score_fn, scen["pi_t"], kmax, r2)
                    row.update(tau=float(res["tau"]), lam=float(res["lam"]), defer=m2["defer"], short=m2["short"],
                               auto=m2["auto"], risk_C2=m2["R_true"], hr_miss=m2["hr_miss"])
                    if name == "LTT_C0":
                        own = evaluate_policy(D, E, res, L0, score_fn, scen["pi_t"], kmax, r0)
                        row.update(risk_own=own["R_true"], violation=own["violation"])
                    else:
                        row["violation"] = m2["violation"]
                rows.append(row)
    return rows


def aggregate(rows):
    f = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    print("\nAGGREGATE over seeds (means over CERTIFIED runs only; read with the count)")
    print(f"{'tvd':<5}{'shape':<11}{'method':<8}{'cert':>7} {'defer':>7} {'short':>7} {'riskC2':>7} {'HRmiss':>7} {'viol':>6}   "
          f"{'argmax':>7} {'bayes':>7} {'r*(C2)':>7}")
    for tvd, shape in sorted({(r["tvd"], r["shape"]) for r in rows}):
        for name in ("CTD", "LTT_C2", "LTT_C0"):
            g = [r for r in rows if r["tvd"] == tvd and r["shape"] == shape and r["method"] == name]
            c = [r for r in g if r["status"] == "CERTIFIED"]
            mean = lambda k: float(np.mean([r[k] for r in c])) if c else None  # noqa: E731
            viol = sum(1 for r in c if r.get("violation"))
            print(f"{tvd:<5.1f}{shape:<11}{name:<8}{len(c):>4}/{len(g):<2} {f(mean('defer')):>7} {f(mean('short')):>7} "
                  f"{f(mean('risk_C2')):>7} {f(mean('hr_miss')):>7} {viol:>6}   "
                  f"{np.mean([r['ref_argmax_riskC2'] for r in g]):>7.3f} {np.mean([r['ref_bayes_riskC2'] for r in g]):>7.3f} "
                  f"{np.mean([r['r_star_C2'] for r in g]):>7.3f}")
    print("viol = certified runs whose true risk exceeded their own r*. argmax / bayes are NOT certified: compare them with r*(C2).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--open-eval-pool", action="store_true", help="required: acknowledges that the Eval-pool is opened")
    ap.add_argument("--again", action="store_true", help="allow a repeat run (exploratory)")
    ap.add_argument("--rule", default="gamma0.5", choices=[R.rule_name(r) for r in R.RSTAR_RULES],
                    help="r* rule locked in amendment A-008")
    ap.add_argument("--logits-dir", default=os.path.join(ROOT, "logits", "goemotions", "deberta-v3-base"))
    ap.add_argument("--splits", default=os.path.join(ROOT, "splits"))
    ap.add_argument("--u-size", type=int, default=F7.DEFAULT_U)
    ap.add_argument("--n-boot", type=int, default=F7.DEFAULT_BOOT)
    ap.add_argument("--eps-mult", type=float, default=1.0)
    ap.add_argument("--tvds", type=float, nargs="+", default=list(F7.TVDS))
    ap.add_argument("--shapes", nargs="+", default=["random", "tail_boost"])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "phase2"))
    a = ap.parse_args()
    if not a.open_eval_pool:
        sys.exit("This script opens the Eval-pool. Read the header, finish P0.7/P0.8 and the freeze, then pass --open-eval-pool.")
    open_eval_pool_or_die(a)
    import glob
    rule = F7.parse_rules([a.rule])[0]
    files = [f for f in sorted(glob.glob(os.path.join(a.logits_dir, "seed*.npz")), key=R.parse_seed) if not f.endswith("_eval.npz")]
    all_rows = []
    for f in files:
        rr = run_seed(f, a, rule)
        for r in rr:
            print(f"  seed{r['seed']} tvd {r['tvd']:.1f} {r['shape']:<10} {r['method']:<7} {r['status']:<10} defer {r.get('defer')} "
                  f"riskC2 {r.get('risk_C2')} r*(used) {r['r_star_used']:.3f}")
        all_rows += rr
    aggregate(all_rows)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "baseline_comparison.json"), "w", encoding="utf-8") as fh:
        json.dump(all_rows, fh, indent=1)
    keys = sorted({k for r in all_rows for k in r})
    with open(os.path.join(a.out, "baseline_comparison.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(all_rows)
    with open(os.path.join(a.out, "RUN_INFO.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(seeds=sorted({r["seed"] for r in all_rows}), prior_eval_contact=True,
                       label="exploratory w.r.t. Eval contact (A-006, A-011) unless an amendment says otherwise"), fh, indent=1)
    print("saved to", a.out)
