r"""P0.7 - feasibility map on REAL logits (corrected, amendment A-006). NO Eval-pool is read here.

Per (model seed, TVD, shape, cost, r* rule) the script reports
  * eps_hat (cluster bootstrap, A-004) and eps_true (known, because the target prior is simulated),  A3 = (eps_hat >= eps_true)
  * CTD certificate status: CERTIFIED / NC / DROPPED (r* >= c_d)
  * oracle-weights certificate (true w, eps = 0). NOTE: at TVD = 0 the true weights are all 1, so the oracle certificate is just
    the unweighted certificate; it says nothing about shift handling. Rows are flagged `oracle_trivial`.
  * eps_star : the largest eps for which CTD would still certify with w_hat fixed (scan step 0.01), and the factor
    eps_hat / eps_star by which eps_hat would have to shrink. eps_star = None  ->  no eps >= 0 certifies (nothing to gain
    from a better shift estimate).  `implied_pool` is a crude 1/sqrt(n) heuristic, NOT a guarantee.
  * for NC rows: which stage failed (D_grid / D_cert) and the budget split of the first tested theta (EB width, B*beta,
    kappa*eps_hat, margin = r* - B*beta - kappa*eps_hat - Uhat < 0).
It does NOT compute R_true or violations: those need the Eval-pool and belong to Phase 2 (scripts/p2_baseline_comparison.py).

WINDOWS (PowerShell, from the repo root, venv active):
    python scripts\p07_feasibility.py --logits logits\goemotions\deberta-v3-base\seed0.npz
    python scripts\p07_feasibility.py --logits-dir logits\goemotions\deberta-v3-base           # all seeds
    python scripts\p07_feasibility.py --logits-dir logits\goemotions\deberta-v3-base --n-boot 100 --no-probe   # quick test
  - Writes UTF-8 files into results\p07 (json + csv + RUN_INFO.json). Do not use ">" redirection in PowerShell 5
    (it writes UTF-16); use  | Tee-Object -FilePath results\p07\log.txt  if you want the console text.
  - Speed: about 1-3 minutes per seed with the defaults on a normal laptop CPU.
"""
import argparse
import csv
import glob
import json
import os
import platform
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from ctd import phase0 as P  # noqa: E402
from ctd import realdata as R  # noqa: E402

COSTS = ("C0", "C1", "C2")
TVDS = (0.0, 0.2, 0.4)
SHAPES = ("random", "tail_boost")
DEFAULT_U = 1000
DEFAULT_BOOT = 500                  # official bootstrap size (planned A-007); Phase 0 used 100


def cells(tvds, shapes):
    for tvd in tvds:
        for shape in (("random",) if tvd == 0.0 else shapes):
            yield tvd, shape


def run_seed(path, splits_root, u_size=DEFAULT_U, n_boot=DEFAULT_BOOT, eps_mult=1.0, costs=COSTS, tvds=TVDS,
             shapes=SHAPES, rules=R.RSTAR_RULES, reps=1, probe=True, pool_n=None, quiet=False):
    D = R.load_seed_data(path, splits_root, pool_n=pool_n)
    K, kmax = D["K"], R.kmax_for(D["K"])
    log = (lambda *a: None) if quiet else print
    log(f"[{D['name']} seed{D['seed_idx']}] K={K} kmax={kmax} acc(src)={D['acc_src']:.3f} acc(U-pool)={D['acc_tgt']:.3f} "
        f"temperature={D['temp']:.3f} | target pool rows={len(D['y_tgt'])} U sample={u_size} | logits sha {D['logits_sha256'][:10]}")
    for w in R.health_warnings(D):
        log("  WARNING:", w)
    Lbars = {c: P.build_cost(K, D["H"], c) for c in costs}
    rows = []
    for tvd, shape in cells(tvds, shapes):
        for rep in range(reps):
            scen = R.make_scenario(D, tvd, shape, u_size, n_boot, rep=rep, eps_mult=eps_mult)
            for cost in costs:
                Lbar = Lbars[cost]
                R_or = R.oracle_risk(D, scen, Lbar, kmax)
                for rule in rules:
                    r_star = R.r_star_from_rule(R_or, rule)
                    row = dict(seed=D["seed_idx"], dataset=D["name"], K=K, kmax=kmax, temp=D["temp"], acc_src=D["acc_src"],
                               logits_sha256=D["logits_sha256"], split_sha256=D["split_sha256"], pool_rows=len(D["y_tgt"]),
                               u_size=int(u_size), u_unique=scen["u_unique"], n_boot=int(n_boot), eps_mult=float(eps_mult),
                               tvd=float(tvd), shape=shape, rep=rep, cost=cost, rule=R.rule_name(rule), R_oracle=R_or,
                               r_star=float(r_star), eps_true=scen["eps_true"], eps_raw=scen["eps_raw"],
                               eps_hat=scen["eps_hat"], a3_ok=bool(scen["eps_hat"] >= scen["eps_true"]),
                               oracle_trivial=bool(tvd == 0.0))
                    if r_star >= P.C_D:
                        row.update(status="DROPPED", oracle_status="DROPPED")
                        rows.append(row)
                        continue
                    res = R.certify(D, scen["w_hat"], scen["eps_hat"], "adapt", Lbar, r_star, kmax)
                    ores = R.certify(D, scen["w_true"], 0.0, "half", Lbar, r_star, kmax)
                    row["status"] = "CERTIFIED" if res["certified"] else "NC"
                    row["oracle_status"] = "CERTIFIED" if ores["certified"] else "NC"
                    if res["certified"]:
                        row.update(tau=float(res["tau"]), lam=float(res["lam"]), kappa=float(res["kappa"]),
                                   Uhat=float(res["Uhat"]), meanZ=float(res["meanZ"]))
                    else:
                        row.update({f"diag_{k}": v for k, v in
                                    R.cert_margin_diag(D, Lbar, scen["w_hat"], scen["eps_hat"], r_star, kmax, res["sel"], res["order"]).items()})
                    if probe:
                        es, ok0 = R.eps_threshold(D, scen["w_hat"], Lbar, r_star, kmax)
                        row["eps_star"] = es
                        row["eps_star_certifies_at_zero"] = ok0
                        row["shrink_needed"] = (scen["eps_hat"] / es) if (es is not None and es > 0) else None
                        row["implied_pool_heuristic"] = R.implied_pool_size(u_size, scen["eps_hat"], es)
                    rows.append(row)
                    es_txt = "none" if not probe else ("none (eps=0 fails)" if row["eps_star"] is None else f"{row['eps_star']:.2f}")
                    log(f"  tvd {tvd:.1f} {shape:<10} {cost} {R.rule_name(rule):<8} | R_or {R_or:.3f} r* {r_star:.3f} | "
                        f"eps_true {scen['eps_true']:.3f} eps_hat {scen['eps_hat']:.3f} eps* {es_txt} | CTD {row['status']:<9} "
                        f"oracle {row['oracle_status']}{' (trivial)' if tvd == 0 else ''}")
    return rows


def _med(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else float("nan")


def summarize(rows):
    """Table per (rule, cost, tvd, shape) + the P0.7 gate (certifiable-cell fraction at TVD 0.2). Returns a dict."""
    out = {"cells": [], "gate": {}}
    print("\nSUMMARY over seeds / replicates  (CERT = CTD certified, ORC = oracle-weights certified, A3 = eps_hat >= eps_true)")
    print(f"{'rule':<9}{'cost':<5}{'tvd':<5}{'shape':<11}{'n':>3} {'CERT':>6} {'ORC':>6} {'DROP':>5} {'A3':>5} "
          f"{'med eps_hat':>11} {'med eps*':>9} {'#eps*=none':>11}")
    keys = sorted({(r["rule"], r["cost"], r["tvd"], r["shape"]) for r in rows})
    for rule, cost, tvd, shape in keys:
        g = [r for r in rows if (r["rule"], r["cost"], r["tvd"], r["shape"]) == (rule, cost, tvd, shape)]
        live = [r for r in g if r["status"] != "DROPPED"]
        cert = sum(r["status"] == "CERTIFIED" for r in live)
        orc = sum(r["oracle_status"] == "CERTIFIED" for r in live)
        a3 = sum(r["a3_ok"] for r in g)
        none_eps = sum(1 for r in live if "eps_star" in r and r["eps_star"] is None)
        epsts = [r.get("eps_star") for r in live if r.get("eps_star") is not None]
        row = dict(rule=rule, cost=cost, tvd=tvd, shape=shape, n=len(g), n_live=len(live), certified=cert,
                   oracle_certified=orc, dropped=len(g) - len(live), a3_ok=a3,
                   median_eps_hat=_med([r["eps_hat"] for r in g]), median_eps_star=_med(epsts), n_eps_star_none=none_eps,
                   certifiable=bool(live) and cert >= 0.5 * len(live))
        out["cells"].append(row)
        print(f"{rule:<9}{cost:<5}{tvd:<5.1f}{shape:<11}{len(g):>3} {cert:>3}/{len(live):<2} {orc:>3}/{len(live):<2} "
              f"{len(g) - len(live):>5} {a3:>3}/{len(g):<1} {row['median_eps_hat']:>11.3f} {row['median_eps_star']:>9.3f} {none_eps:>11}")
    print("\nP0.7 GATE (SPEC section 11 / config compute.phase0_gate): cells at TVD 0.2; a cell is certifiable when CTD certifies in >= 50% of its")
    print("runs; DROPPED cells (r* >= c_d) are excluded. GO >= 2/3, NARROW 1/3-2/3, NO-GO < 1/3.")
    for rule in sorted({r["rule"] for r in rows}):
        sel = [c for c in out["cells"] if c["rule"] == rule and abs(c["tvd"] - 0.2) < 1e-9]
        used = [c for c in sel if c["n_live"] > 0]
        frac_drop = 1 - len(used) / len(sel) if sel else float("nan")
        frac = (sum(c["certifiable"] for c in used) / len(used)) if used else float("nan")
        verdict = "n/a (all cells dropped)" if not used else ("GO" if frac >= 2 / 3 else "NARROW" if frac >= 1 / 3 else "NO-GO")
        out["gate"][rule] = dict(certifiable_fraction=frac, dropped_cell_fraction=frac_drop, verdict=verdict)
        print(f"  rule {rule:<8}: certifiable cells {sum(c['certifiable'] for c in used)}/{len(used)}, dropped cells {frac_drop:.2f} -> {verdict}")
    t0 = [r for r in rows if r["tvd"] == 0.0 and r["status"] != "DROPPED"]
    if t0:
        print("\nNOTE: at TVD = 0 the oracle weights are all 1 -> the oracle certificate equals the unweighted certificate;"
              " it does not test the shift handling.")
    a3_all = sum(r["a3_ok"] for r in rows)
    print(f"A3 coverage over all rows: {a3_all}/{len(rows)} = {a3_all / max(1, len(rows)):.3f}  (the theory needs >= 0.96)")
    return out


def save(rows, summary, out_dir, tag, args, files):
    os.makedirs(out_dir, exist_ok=True)
    jp = os.path.join(out_dir, f"{tag}.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(dict(rows=rows, summary=summary), f, indent=1)
    keys = sorted({k for r in rows for k in r})
    with open(os.path.join(out_dir, f"{tag}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    info = dict(created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), args=args, files=files,
                python=sys.version, platform=platform.platform(), numpy=np.__version__,
                temperatures={r["seed"]: r["temp"] for r in rows}, logits_sha256={r["seed"]: r["logits_sha256"] for r in rows},
                eval_pool_opened=False)
    with open(os.path.join(out_dir, f"{tag}.RUN_INFO.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    return jp


def parse_rules(names):
    allowed = {R.rule_name(r): r for r in R.RSTAR_RULES}
    return tuple(allowed[n] for n in names)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logits", help="one seedNN.npz file")
    ap.add_argument("--logits-dir", help="folder with seed*.npz (all seeds are run)")
    ap.add_argument("--splits", default=os.path.join(ROOT, "splits"))
    ap.add_argument("--u-size", type=int, default=DEFAULT_U)
    ap.add_argument("--pool-n", type=int, default=None, help="number of real target rows in the pool (default: U_pool = 1000)")
    ap.add_argument("--n-boot", type=int, default=DEFAULT_BOOT)
    ap.add_argument("--eps-mult", type=float, default=1.0, help="eps_hat multiplier m (A-007); 1.0 until calibrated")
    ap.add_argument("--reps", type=int, default=1, help="independent U draws per seed and cell")
    ap.add_argument("--tvds", type=float, nargs="+", default=list(TVDS))
    ap.add_argument("--shapes", nargs="+", default=list(SHAPES), choices=list(SHAPES))
    ap.add_argument("--costs", nargs="+", default=list(COSTS), choices=list(COSTS))
    ap.add_argument("--rules", nargs="+", default=[R.rule_name(r) for r in R.RSTAR_RULES],
                    choices=[R.rule_name(r) for r in R.RSTAR_RULES])
    ap.add_argument("--no-probe", action="store_true", help="skip the eps_star threshold probe (faster)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "p07"))
    ap.add_argument("--tag", default=None)
    a = ap.parse_args(argv)
    if bool(a.logits) == bool(a.logits_dir):
        ap.error("give exactly one of --logits / --logits-dir")
    files = [a.logits] if a.logits else sorted(glob.glob(os.path.join(a.logits_dir, "seed*.npz")), key=R.parse_seed)
    files = [f for f in files if not f.endswith("_eval.npz")]        # the Eval-pool file is never opened here
    if not files:
        sys.exit("no seed*.npz files found")
    print(f"P0.7 | seeds={len(files)} U={a.u_size} pool_n={a.pool_n or 'U_pool'} bootstrap={a.n_boot} eps_mult={a.eps_mult} "
          f"reps={a.reps} | Eval-pool NOT used")
    rows = []
    for f in files:
        rows += run_seed(f, a.splits, a.u_size, a.n_boot, a.eps_mult, tuple(a.costs), tuple(a.tvds), tuple(a.shapes),
                         parse_rules(a.rules), a.reps, not a.no_probe, a.pool_n)
    print("\nPer-seed model health (read BEFORE the certificates):")
    for s in sorted({r["seed"] for r in rows}):
        r = next(x for x in rows if x["seed"] == s)
        print(f"  seed{s}: acc(src)={r['acc_src']:.3f} temperature={r['temp']:.3f} logits sha {r['logits_sha256'][:10]}")
    summary = summarize(rows)
    tag = a.tag or f"{rows[0]['dataset']}_u{a.u_size}_pool{rows[0]['pool_rows']}"
    print("saved:", save(rows, summary, a.out, tag, vars(a), files))
    return rows


if __name__ == "__main__":
    main()
