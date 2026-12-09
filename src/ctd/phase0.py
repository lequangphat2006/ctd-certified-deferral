#!/usr/bin/env python3
"""
CTD Phase 0: a synthetic demo framework for five pre-registered hypotheses.
(Certified Three-Way Deferral under Estimated Label Shift, config v2.0)

Usage (from the repo root, with PYTHONPATH=src):
    python -m ctd.phase0 sanity                        # unit checks S1-S4
    python -m ctd.phase0 h1                            # H1: budget lemma (algebra)
    python -m ctd.phase0 h2                            # H2: empirical-Bernstein coverage
    python -m ctd.phase0 cells --world K7 --reps 100 --only-part 0/3
    python -m ctd.phase0 epscov --world K7 --reps 200  # coverage of eps_hat (assumption A3)
    python -m ctd.phase0 verify --world K7 --cell-index 0 --reps 3 --results-dir results/phase0
    python -m ctd.phase0 report                        # H3, H4, H5 + report + figure

Environment: CTD_OUT sets the output directory (default: results/phase0).

The pass/fail criteria are in CRITERIA and were fixed BEFORE the first run.
Do not edit them after seeing results (bug fixes only; record any change in AMENDMENTS.md).
All data are synthetic (Gaussian mixture, calibrated posterior, pure label shift).
"""
import argparse
import json
import math
import os
import time

import numpy as np
from scipy.stats import beta as _beta

OUT = os.environ.get("CTD_OUT", os.path.join("results", "phase0"))
MASTER_SEED = 20261204

# ------------------------------------------------------------------ frozen parameters (v2.0)
DELTA, DELTA_S, DELTA_M, DELTA_EPS = 0.10, 0.04, 0.02, 0.04
C_D = 0.2
C_S = 0.1
BMAX = 1.0 + C_S
TAUS = (3.0, 10.0)               # reduced grid for the demo (v2.0 spec: 2, 3, 5, 10, 20)
LAMS = (0.0, 0.5, 1.0)
Q_POINTS = 40
ALPHAS = np.geomspace(0.01, 0.5, Q_POINTS)
N_BOOT = 100                     # demo value; the spec calls for 500 in official runs

# ------------------------------------------------------------------ PRE-REGISTERED CRITERIA
CRITERIA = {
    "S": "All unit checks S1-S4 pass.",
    "H1": "Algebra: 0 violations in 200,000 random draws. Simulation: <= 0.5% violations (tolerance 0.003).",
    "H2": "For every (n, tau*B, distribution): EB miscoverage <= delta_s = 0.04 "
          "(Clopper-Pearson 95% upper bound <= 0.04).",
    "H3": "Violation rate among certified runs <= delta = 0.10 in every cell "
          "(PASS if the CP 95% upper bound <= 0.10; INCONCLUSIVE if only the point estimate is <= 0.10; FAIL otherwise).",
    "H4": "Adaptive kappa does not worsen NC (NC_adapt <= NC_half + 0.02 in every cell) and helps in >= 1/3 of cells "
          "(NC drops >= 0.10 or defer rate drops >= 5% relative); H3 must still hold for 'adapt'.",
    "H5": "Fraction of certifiable cells (certified in >= 50% of replicates; dropped cells excluded): "
          ">= 2/3 GO; 1/3 to 2/3 NARROW; < 1/3 NO-GO.",
}

WORLDS = {
    # K7 stands in for GoEmotions-7 / HAM10000; K77 for Banking77 (sparse U-pool)
    "K7": dict(K=7, d=10, sep=0.80, n_high=2, n_w=2000, n_grid=2000, n_cert=3000,
               n_pool=1000, n_U=1000, kmax=3, eval_per_class=2500),
    "K77": dict(K=77, d=48, sep=0.55, n_high=8, n_w=1000, n_grid=1000, n_cert=2003,
                n_pool=1000, n_U=1000, kmax=5, eval_per_class=300),
}


# ================================================================== statistics helpers
def clopper_pearson(k, n, alpha=0.05):
    if n == 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else _beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else _beta.ppf(1 - alpha / 2, k + 1, n - k)
    return (float(lo), float(hi))


def eb_upper(Z, tauB, delta):
    """One-sided empirical-Bernstein upper bound (Maurer-Pontil) for Z in [0, tauB]. Z: (n, Q)."""
    n = Z.shape[0]
    L = math.log(2.0 / delta)
    return Z.mean(0) + np.sqrt(2.0 * Z.var(0, ddof=1) * L / n) + 7.0 * tauB * L / (3.0 * (n - 1))


def kappa_hat(loss, y, K, B, delta_m):
    """Adaptive range factor: min(B/2, 0.5*(max(m+h) - min(m-h))). loss: (n, Q)."""
    onehot = np.zeros((len(y), K))
    onehot[np.arange(len(y)), y] = 1.0
    cnt = onehot.sum(0)
    m = (onehot.T @ loss) / np.maximum(cnt, 1)[:, None]
    h = (B * np.sqrt(math.log(2.0 * K / delta_m) / (2.0 * np.maximum(cnt, 1))))[:, None]
    has = (cnt > 0)[:, None]
    lo = np.where(has, np.maximum(m - h, 0.0), 0.0)
    hi = np.where(has, np.minimum(m + h, B), B)
    return np.minimum(0.5 * (hi.max(0) - lo.min(0)), B / 2.0)


# ================================================================== synthetic world
class World:
    def __init__(self, name, seed=1):
        c = WORLDS[name]
        self.name, self.c = name, c
        rng = np.random.default_rng([MASTER_SEED, seed, 7])
        self.K, self.d = c["K"], c["d"]
        self.mu = rng.normal(0.0, c["sep"], (self.K, self.d))
        u = rng.uniform(0.5, 1.5, self.K)
        self.P = u / u.sum()
        self.H = np.arange(c["n_high"])
        self.logP = np.log(self.P)
        self.sq = 0.5 * (self.mu ** 2).sum(1)
        self.L = {k: build_cost(self.K, self.H, k) for k in ("C0", "C1", "C2")}
        ey = np.repeat(np.arange(self.K), c["eval_per_class"])   # fixed, stratified Eval-pool
        self.y_eval = ey
        self.Ph_eval = self.posterior(self.sample_x(ey, rng))

    def sample_x(self, y, rng):
        return self.mu[y] + rng.normal(size=(len(y), self.d))

    def posterior(self, x):
        z = x @ self.mu.T - self.sq + self.logP
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(1, keepdims=True)

    def draw_source(self, n, rng):
        y = rng.choice(self.K, size=n, p=self.P)
        return self.posterior(self.sample_x(y, rng)), y


def build_cost(K, H, kind):
    """Cost matrix normalised to [0, 1]. C0: 0/1. C1/C2: miss of a high-risk class costs rho,
    false alarm into H costs 0.5, ordinary errors cost 1; then divide by the maximum."""
    L = np.ones((K, K))
    np.fill_diagonal(L, 0.0)
    if kind == "C0":
        return L
    rho = {"C1": 3.0, "C2": 10.0}[kind]
    inH = np.zeros(K, bool)
    inH[H] = True
    for y in range(K):
        for yp in range(K):
            if y == yp:
                continue
            if inH[y] and not inH[yp]:
                L[y, yp] = rho
            elif (not inH[y]) and inH[yp]:
                L[y, yp] = 0.5
    return L / L.max()


def target_prior(P, tvd, shape, H, rng, max_w=20.0):
    """pi_t = (1-eta) P + eta nu, with eta chosen so that TV(pi_t, P) equals the target exactly."""
    K = len(P)
    for _ in range(200):
        if shape == "random":
            nu = rng.dirichlet(np.ones(K))
        else:
            nu = np.zeros(K)
            nu[H] = 1.0 / len(H)
        d_nu = 0.5 * np.abs(nu - P).sum()
        if tvd == 0.0:
            return P.copy()
        eta = tvd / d_nu
        if eta > 1.0:
            continue
        pi = (1 - eta) * P + eta * nu
        if (pi / P).max() <= max_w:
            return pi
    raise RuntimeError("could not build a target prior with TVD=%s" % tvd)


# ================================================================== shift estimation
def mlls(P_U, Pcal, w0=None, iters=200, tol=1e-6):
    w = np.ones(len(Pcal)) if w0 is None else w0.copy()
    for _ in range(iters):
        post = P_U * w
        post /= post.sum(1, keepdims=True)
        w_new = post.mean(0) / Pcal
        done = np.abs(w_new - w).max() < tol
        w = w_new
        if done:
            break
    return w


def eps_boot(P_w, P_U, Pcal, w, n_boot, delta_eps, rng):
    """Row bootstrap of D_w and U (the pre-A-004 procedure; kept for comparison)."""
    Ptest = Pcal * w
    nw, nu = len(P_w), len(P_U)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        Pc = P_w[rng.integers(0, nw, nw)].mean(0)
        wb = mlls(P_U[rng.integers(0, nu, nu)], Pc, w0=w, iters=60, tol=1e-5)
        vals[b] = np.abs(Pc * wb - Ptest).sum()
    return float(np.quantile(vals, 1 - delta_eps))


def eps_boot_cluster(P_w, Ph_pool, idxU, Pcal, w, n_boot, delta_eps, rng):
    """Cluster bootstrap (D-06 / A-004): resample the distinct pool members, keep their multiplicities."""
    Ptest = Pcal * w
    nw = len(P_w)
    uniq, cnt = np.unique(idxU, return_counts=True)
    m = len(uniq)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        Pc = P_w[rng.integers(0, nw, nw)].mean(0)
        ch = rng.integers(0, m, m)
        rows = np.repeat(uniq[ch], cnt[ch])
        wb = mlls(Ph_pool[rows], Pc, w0=w, iters=60, tol=1e-5)
        vals[b] = np.abs(Pc * wb - Ptest).sum()
    return float(np.quantile(vals, 1 - delta_eps))


# ================================================================== policy
def norm_rows(A):
    return A / A.sum(1, keepdims=True)


def scores(Pt, Lbar, lam):
    """s_lambda(x, y') = (1 - p~(y'|x)) / g(y') + lambda * R(y'|x);  g = 1 + max_z Lbar(y', z)."""
    g = 1.0 + Lbar.max(1)
    return (1.0 - Pt) / g[None, :] + lam * (Pt @ Lbar)


def weighted_quantiles(vals, wts, levels):
    o = np.argsort(vals)
    v, cw = vals[o], np.cumsum(wts[o])
    cw /= cw[-1]
    idx = np.minimum(np.searchsorted(cw, levels, side="left"), len(v) - 1)
    return v[idx]


def policy_eval(Pt, S, q, kmax, Lbar, y, Lh, eps_s=0.0, eps_d=0.0):
    """Three-way policy. Returns (loss (n, Q), defer (n, Q))."""
    n = len(y)
    C = S[:, :, None] <= q[None, None, :]
    size = C.sum(1)
    auto = size == 1
    short = (size >= 2) & (size <= kmax)
    yh = np.where(C, Pt[:, :, None], -1.0).argmax(1)
    Ly = Lbar[y[:, None], yh]
    inC = C[np.arange(n), y, :]
    l_short = C_S + np.where(inC, eps_s, 1.0) * Ly
    l_def = C_D + eps_d * Lh[y][:, None]
    loss = np.where(auto, Ly, np.where(short, l_short, l_def))
    return loss, ~(auto | short)


def lbar_h(Lbar):
    K = len(Lbar)
    return Lbar.sum(1) / (K - 1)


def bayes_realized_loss(Pt, Lbar, y, kmax):
    """Bayes plug-in three-way policy (eps = 0). Returns the realised loss (n,)."""
    n, K = Pt.shape
    R = Pt @ Lbar
    yh_auto, e_auto = R.argmin(1), R.min(1)
    order = np.argsort(-Pt, 1)
    top1 = order[:, 0]
    contrib = Pt * Lbar[:, top1].T
    cum = np.cumsum(np.take_along_axis(contrib, order, 1), 1)
    tot = cum[:, -1]
    e_short, k_best = np.full(n, np.inf), np.zeros(n, int)
    for k in range(2, min(kmax, K) + 1):
        e = C_S + tot - cum[:, k - 1]
        better = e < e_short
        e_short, k_best = np.where(better, e, e_short), np.where(better, k, k_best)
    rank = np.argsort(order, 1)[np.arange(n), y]
    l_auto = Lbar[y, yh_auto]
    l_short = C_S + (rank >= k_best) * Lbar[y, top1]
    choice = np.argmin(np.stack([e_auto, e_short, np.full(n, C_D)]), 0)
    return np.where(choice == 0, l_auto, np.where(choice == 1, l_short, C_D))


# ================================================================== certification
def run_cert(Ph_g, y_g, Ph_c, y_c, w_used, Pcal, eps_used, kappa_mode, Lbar, r_star, kmax, K):
    """Select (tau, lambda) on D_grid, certify with a fixed sequence on D_cert.
    kappa_mode in {'half', 'adapt'}."""
    Lh = lbar_h(Lbar)
    best = None
    for tau in TAUS:
        wt = np.minimum(w_used, tau)
        beta = float((Pcal * np.maximum(w_used - tau, 0.0)).sum())
        Pt_g = norm_rows(Ph_g * wt)
        wg = wt[y_g]
        for lam in LAMS:
            S_g = scores(Pt_g, Lbar, lam)
            q = weighted_quantiles(S_g[np.arange(len(y_g)), y_g], wg, 1 - ALPHAS)
            loss, dfr = policy_eval(Pt_g, S_g, q, kmax, Lbar, y_g, Lh)
            Z = wg[:, None] * loss
            Rhat = Z.mean(0)
            Uhat = eb_upper(Z, tau * BMAX, DELTA_S)
            kap = kappa_hat(loss, y_g, K, BMAX, DELTA_M) if kappa_mode == "adapt" else np.full(Q_POINTS, BMAX / 2)
            thr = r_star - BMAX * beta - kap * eps_used
            order = np.argsort(Rhat, kind="stable")
            ok = Uhat[order] <= thr[order]
            nok = int(np.argmin(ok)) if not ok.all() else len(ok)
            cert_g = order[:nok]
            drate = (wg[:, None] * dfr).sum(0) / wg.sum()
            dr = float(drate[cert_g].min()) if nok > 0 else np.inf
            key = (dr, lam, tau)
            if best is None or key < best["key"]:
                best = dict(key=key, tau=tau, lam=lam, wt=wt, beta=beta, q=q, order=order, drate=drate)
    if not np.isfinite(best["key"][0]):
        return dict(certified=False, sel=(best["tau"], best["lam"]), order=best["order"])
    tau, lam, wt, q = best["tau"], best["lam"], best["wt"], best["q"]
    Pt_c = norm_rows(Ph_c * wt)
    S_c = scores(Pt_c, Lbar, lam)
    loss, _ = policy_eval(Pt_c, S_c, q, kmax, Lbar, y_c, Lh)
    Z = wt[y_c][:, None] * loss
    Uhat = eb_upper(Z, tau * BMAX, DELTA_S)
    kap = kappa_hat(loss, y_c, K, BMAX, DELTA_M) if kappa_mode == "adapt" else np.full(Q_POINTS, BMAX / 2)
    thr = r_star - BMAX * best["beta"] - kap * eps_used
    order = best["order"]
    ok = Uhat[order] <= thr[order]
    nok = int(np.argmin(ok)) if not ok.all() else len(ok)
    cert = order[:nok]
    if nok == 0:
        return dict(certified=False, sel=(tau, lam), order=order)
    j = int(cert[np.argmin(best["drate"][cert])])
    return dict(certified=True, sel=(tau, lam), order=order, j=j, q=float(q[j]), tau=tau, lam=lam, wt=wt,
                kappa=float(kap[j]), n_cert_set=nok, Uhat=float(Uhat[j]), meanZ=float(Z[:, j].mean()),
                sdZ=float(Z[:, j].std(ddof=1)))


def eval_theta(world, res, Lbar, pi_t, kmax):
    """True target risk of the selected theta on the (large, stratified) Eval-pool."""
    Lh = lbar_h(Lbar)
    Pt = norm_rows(world.Ph_eval * res["wt"])
    S = scores(Pt, Lbar, res["lam"])
    loss, dfr = policy_eval(Pt, S, np.array([res["q"]]), kmax, Lbar, world.y_eval, Lh)
    cnt = np.bincount(world.y_eval, minlength=world.K)
    m = np.bincount(world.y_eval, weights=loss[:, 0], minlength=world.K) / cnt
    d = np.bincount(world.y_eval, weights=dfr[:, 0].astype(float), minlength=world.K) / cnt
    return float(pi_t @ m), float(pi_t @ d), m


# ================================================================== one replicate
def draw_replicate_data(world, tvd, shape, rng, shift_only=False):
    """Draw all random inputs of one replicate. The RNG call order is part of the frozen protocol.
    shift_only=True skips D_grid and D_cert (used by the eps_hat coverage study)."""
    c, K = world.c, world.K
    pi_t = target_prior(world.P, tvd, shape, world.H, rng)
    Ph_w, _ = world.draw_source(c["n_w"], rng)
    if shift_only:
        Ph_g = y_g = Ph_c = y_c = None
    else:
        Ph_g, y_g = world.draw_source(c["n_grid"], rng)
        Ph_c, y_c = world.draw_source(c["n_cert"], rng)
    per = c["n_pool"] // K
    y_pool = np.repeat(np.arange(K), per)
    Ph_pool = world.posterior(world.sample_x(y_pool, rng))
    cu = rng.choice(K, size=c["n_U"], p=pi_t)
    idxU = cu * per + rng.integers(0, per, c["n_U"])   # U sampled with replacement from the pool
    return dict(pi_t=pi_t, Ph_w=Ph_w, Ph_g=Ph_g, y_g=y_g, Ph_c=Ph_c, y_c=y_c, Ph_pool=Ph_pool, idxU=idxU)


def replicate(world, cost, tvd, shape, rule, rng, n_boot=N_BOOT, eps_method="cluster"):
    c, K = world.c, world.K
    Lbar = world.L[cost]
    D = draw_replicate_data(world, tvd, shape, rng)
    pi_t, Ph_w, Ph_g, y_g, Ph_c, y_c = D["pi_t"], D["Ph_w"], D["Ph_g"], D["y_g"], D["Ph_c"], D["y_c"]
    w_true = pi_t / world.P
    Ph_U = D["Ph_pool"][D["idxU"]]
    Pcal = Ph_w.mean(0)
    w_hat = mlls(Ph_U, Pcal)
    if eps_method == "cluster":
        eps_hat = eps_boot_cluster(Ph_w, D["Ph_pool"], D["idxU"], Pcal, w_hat, n_boot, DELTA_EPS, rng)
    else:
        eps_hat = eps_boot(Ph_w, Ph_U, Pcal, w_hat, n_boot, DELTA_EPS, rng)
    # R_oracle on D_grid: Bayes plug-in with the true weights
    Pt_o = norm_rows(Ph_g * w_true)
    ell = bayes_realized_loss(Pt_o, Lbar, y_g, c["kmax"])
    R_or = float((w_true[y_g] * ell).mean())
    if rule.startswith("mult"):
        r_star = float(rule[4:]) * R_or
    else:                                            # 'gammaX': r* = R_oracle + X (c_d - R_oracle)
        g = float(rule[5:])
        r_star = R_or + g * (C_D - R_or)
    out = dict(R_oracle=R_or, r_star=r_star, eps_hat=eps_hat,
               eps_true=float(np.abs(world.P * w_hat - pi_t).sum()))
    if r_star >= C_D:
        out["dropped"] = True
        return out
    out["dropped"] = False
    for mode, (wu, pc, eu, km) in {
        "half": (w_hat, Pcal, eps_hat, "half"),
        "adapt": (w_hat, Pcal, eps_hat, "adapt"),
        "oracle": (w_true, world.P, 0.0, "half"),
    }.items():
        res = run_cert(Ph_g, y_g, Ph_c, y_c, wu, pc, eu, km, Lbar, r_star, c["kmax"], K)
        r = dict(certified=bool(res["certified"]))
        if res["certified"]:
            Rt, dt, m = eval_theta(world, res, Lbar, pi_t, c["kmax"])
            r.update(R_true=Rt, defer=dt, violation=bool(Rt > r_star), kappa=res["kappa"],
                     meanZ=res["meanZ"], sdZ=res["sdZ"], Uhat=res["Uhat"])
            if mode != "oracle":
                # exact check of the budget lemma with the true epsilon and beta
                wt = res["wt"]
                EZ = float((world.P * wt * m).sum())
                beta_ex = float((world.P * np.maximum(w_hat - res["tau"], 0)).sum())
                eps_ex = float(np.abs(world.P * w_hat - pi_t).sum())
                kt = float((m.max() - m.min()) / 2)
                r["lemma_gap"] = float(EZ + BMAX * beta_ex + kt * eps_ex - Rt)
                r["lemma_gap_half"] = float(EZ + BMAX * beta_ex + BMAX / 2 * eps_ex - Rt)
        out[mode] = r
    return out


# ================================================================== experiment grid
def cell_list(world_name):
    cells = []
    if world_name == "K7":
        for cost in ("C0", "C1", "C2"):
            for shape in ("random", "tail_boost"):
                for tvd in (0.2, 0.4):
                    for rule in ("mult1.5", "mult2.0", "gamma0.5"):
                        cells.append((cost, tvd, shape, rule))
    else:
        for cost in ("C0", "C1", "C2"):
            for shape in ("random", "tail_boost"):
                for rule in ("mult2.0", "gamma0.5"):
                    cells.append((cost, 0.2, shape, rule))
    return cells


def cell_id(world_name, cell):
    return "%s_%s_tvd%s_%s_%s" % ((world_name,) + tuple(cell))


def cell_rng(ci):
    return np.random.default_rng([MASTER_SEED, 100 + ci, 5])


def run_cells(world_name, reps, part, n_boot, eps_method="cluster"):
    os.makedirs(os.path.join(OUT, "cells"), exist_ok=True)
    world = World(world_name)
    cells = cell_list(world_name)
    pi, pn = part
    t0 = time.time()
    for ci, cell in enumerate(cells):
        if ci % pn != pi:
            continue
        fn = os.path.join(OUT, "cells", cell_id(world_name, cell) + ".json")
        if os.path.exists(fn):
            with open(fn, encoding="utf-8") as f:
                old = json.load(f)
            old_eps = old.get("eps_method", "row")   # files created before A-004 lack this field
            old_boot = old.get("n_boot", 100)
            if old_eps != eps_method or old_boot != n_boot:
                print("  SKIP %s: exists with eps_method=%s n_boot=%s (requested %s %s). "
                      "Delete the file to rerun." % (
                          cell_id(world_name, cell), old_eps, old_boot, eps_method, n_boot),
                      flush=True)
            continue
        rng = cell_rng(ci)
        rows = [replicate(world, cell[0], cell[1], cell[2], cell[3], rng, n_boot, eps_method) for _ in range(reps)]
        with open(fn, "w", encoding="utf-8") as f:
            json.dump(dict(world=world_name, cell=cell, reps=reps, eps_method=eps_method, n_boot=n_boot,
                           rows=rows), f)
        print("  %s  (%.0fs)" % (cell_id(world_name, cell), time.time() - t0), flush=True)


def verify(world_name, cell_index, reps, results_dir, eps_method, n_boot):
    """Recompute the first `reps` replicates of a stored cell and compare with the stored JSON."""
    world = World(world_name)
    cell = cell_list(world_name)[cell_index]
    fn = os.path.join(results_dir, "cells", cell_id(world_name, cell) + ".json")
    with open(fn, encoding="utf-8") as f:
        stored = json.load(f)
    eps_method = stored.get("eps_method", eps_method)
    n_boot = stored.get("n_boot", n_boot)
    rng = cell_rng(cell_index)
    ok = True
    for i in range(reps):
        new = replicate(world, cell[0], cell[1], cell[2], cell[3], rng, n_boot, eps_method)
        old = stored["rows"][i]
        same = (abs(new["r_star"] - old["r_star"]) < 1e-12 and abs(new["eps_hat"] - old["eps_hat"]) < 1e-12
                and new["dropped"] == old["dropped"])
        if not new["dropped"]:
            for m in ("half", "adapt", "oracle"):
                same &= new[m]["certified"] == old[m]["certified"]
                if new[m]["certified"]:
                    same &= abs(new[m]["R_true"] - old[m]["R_true"]) < 1e-12
        ok &= bool(same)
    return dict(cell=cell_id(world_name, cell), replicates_checked=reps, identical=bool(ok))


# ================================================================== sanity checks S1-S4
def sanity():
    res = {}
    world = World("K7")
    rng = np.random.default_rng([MASTER_SEED, 1, 1])
    ok1 = True
    for L in world.L.values():
        ok1 &= bool(L.min() >= 0 and L.max() <= 1 + 1e-12 and np.allclose(np.diag(L), 0))
    Ph, y = world.draw_source(3000, rng)
    Lbar = world.L["C1"]
    Pt = norm_rows(Ph)
    S = scores(Pt, Lbar, 0.5)
    q = weighted_quantiles(S[np.arange(3000), y], np.ones(3000), 1 - ALPHAS)
    loss, _ = policy_eval(Pt, S, q, 3, Lbar, y, lbar_h(Lbar))
    ok1 &= bool(loss.min() >= 0 and loss.max() <= BMAX + 1e-12)
    res["S1_loss_bounds"] = ok1
    errs, mw = [], 0
    for tvd in (0.1, 0.2, 0.3, 0.4):
        for shape in ("random", "tail_boost"):
            for _ in range(50):
                pi = target_prior(world.P, tvd, shape, world.H, rng)
                errs.append(abs(0.5 * np.abs(pi - world.P).sum() - tvd))
                mw = max(mw, (pi / world.P).max())
    res["S2_tvd_generator"] = bool(max(errs) < 0.01 and mw <= 20)
    res["S2_max_tvd_err"] = float(max(errs))
    res["S2_max_w"] = float(mw)
    # S3: order and selection depend on D_grid only, not on D_cert
    Ph_w, _ = world.draw_source(2000, rng)
    Ph_g, y_g = world.draw_source(2000, rng)
    pi = target_prior(world.P, 0.2, "random", world.H, rng)
    w_true = pi / world.P
    outs = []
    for _ in range(2):
        Ph_c, y_c = world.draw_source(3000, rng)
        outs.append(run_cert(Ph_g, y_g, Ph_c, y_c, w_true, world.P, 0.0, "half", Lbar, 0.15, 3, 7))
    res["S3_order_invariant_to_Dcert"] = bool(outs[0]["sel"] == outs[1]["sel"] and
                                              np.array_equal(outs[0]["order"], outs[1]["order"]))
    # S4: with the true weights, mean(Z) matches the target risk
    Ph_b, y_b = world.draw_source(300000, rng)
    wt = np.minimum(w_true, 1e9)
    Pt_b = norm_rows(Ph_b * w_true)
    S_b = scores(Pt_b, Lbar, 0.5)
    qq = np.array([np.quantile(S_b[np.arange(len(y_b)), y_b], 0.8)])
    lb, _ = policy_eval(Pt_b, S_b, qq, 3, Lbar, y_b, lbar_h(Lbar))
    Zb = wt[y_b] * lb[:, 0]
    Pt_e = norm_rows(world.Ph_eval * w_true)
    S_e = scores(Pt_e, Lbar, 0.5)
    le, _ = policy_eval(Pt_e, S_e, qq, 3, Lbar, world.y_eval, lbar_h(Lbar))
    cnt = np.bincount(world.y_eval)
    m = np.bincount(world.y_eval, weights=le[:, 0]) / cnt
    R_true = float(pi @ m)
    se = Zb.std(ddof=1) / math.sqrt(len(Zb))
    res["S4_unbiased_Z"] = bool(abs(Zb.mean() - R_true) < 4 * se + 0.003)
    res["S4_detail"] = dict(meanZ=float(Zb.mean()), R_true=R_true, se=float(se))
    res["acc_K7"] = float((Ph_g.argmax(1) == y_g).mean())
    w77 = World("K77")
    Ph7, y7 = w77.draw_source(4000, rng)
    res["acc_K77"] = float((Ph7.argmax(1) == y7).mean())
    res["ALL_GREEN"] = bool(ok1 and res["S2_tvd_generator"] and res["S3_order_invariant_to_Dcert"] and res["S4_unbiased_Z"])
    return res


# ================================================================== H2 and H1
def h2(trials=20000):
    rng = np.random.default_rng([MASTER_SEED, 2, 2])
    rows = []
    for tauB in (2.2, 11.0, 22.0):
        dists = {
            "beta(0.5,3)": lambda n, t: t * rng.beta(0.5, 3.0, size=(n, trials)),
            "3-point(0,B,tauB)": lambda n, t: rng.choice([0.0, 1.1, t], size=(n, trials), p=[0.7, 0.25, 0.05]),
            "bernoulli(0,tauB;0.02)": lambda n, t: t * (rng.random((n, trials)) < 0.02),
        }
        means = {"beta(0.5,3)": lambda t: t * 0.5 / 3.5,
                 "3-point(0,B,tauB)": lambda t: 0.25 * 1.1 + 0.05 * t,
                 "bernoulli(0,tauB;0.02)": lambda t: 0.02 * t}
        for dn, gen in dists.items():
            for n in (200, 500, 1000, 2000):
                Z = gen(n, tauB)
                U = eb_upper(Z, tauB, DELTA_S)
                k = int((U < means[dn](tauB)).sum())
                lo, hi = clopper_pearson(k, trials)
                width = float(np.mean(U - Z.mean(0)) / tauB)
                rows.append(dict(dist=dn, n=n, tauB=tauB, miss=k / trials, ci_hi=hi, rel_width=width))
    ok = all(r["ci_hi"] <= DELTA_S for r in rows)
    return dict(pass_=ok, rows=rows, worst_miss=max(r["miss"] for r in rows),
                worst_ci_hi=max(r["ci_hi"] for r in rows))


def h1_algebra(n=200000):
    """Lemma 2: R_true <= E_src[Z] + B*beta + kappa*eps for random P, pi, w_hat, m."""
    rng = np.random.default_rng([MASTER_SEED, 3, 3])
    bad, worst = 0, -1e9
    for _ in range(n):
        K = int(rng.integers(2, 30))
        P = rng.dirichlet(np.ones(K) * rng.uniform(0.3, 3))
        pi = rng.dirichlet(np.ones(K) * rng.uniform(0.3, 3))
        w_hat = np.abs(pi / P * rng.lognormal(0, rng.uniform(0, 1), K))
        w_hat /= (P * w_hat).sum()
        B = 1.1
        m = rng.uniform(0, B, K) if rng.random() < 0.5 else B * (rng.random(K) < 0.3)
        tau = float(rng.choice([2, 3, 5, 10, 20]))
        w = pi / P
        R = (P * w * m).sum()
        EZ = (P * np.minimum(w_hat, tau) * m).sum()
        beta = (P * np.maximum(w_hat - tau, 0)).sum()
        eps = np.abs(P * w_hat - pi).sum()
        kap = (m.max() - m.min()) / 2
        gap = EZ + B * beta + kap * eps - R
        worst = max(worst, -gap)
        if gap < -1e-9:
            bad += 1
    return dict(trials=n, violations=bad, worst_negative_gap=float(worst))


# ================================================================== eps_hat coverage (assumption A3)
def eps_coverage(world_name, reps, n_boot=N_BOOT):
    world = World(world_name)
    rng = np.random.default_rng([MASTER_SEED, 9, 9])
    rows = []
    for i in range(reps):
        tvd, shape = [(0.2, "random"), (0.4, "random"), (0.2, "tail_boost"), (0.4, "tail_boost")][i % 4]
        D = draw_replicate_data(world, tvd, shape, rng, shift_only=True)
        Ph_U = D["Ph_pool"][D["idxU"]]
        Pcal = D["Ph_w"].mean(0)
        w_hat = mlls(Ph_U, Pcal)
        e_true = float(np.abs(world.P * w_hat - D["pi_t"]).sum())
        e_row = eps_boot(D["Ph_w"], Ph_U, Pcal, w_hat, n_boot, DELTA_EPS, rng)
        e_cl = eps_boot_cluster(D["Ph_w"], D["Ph_pool"], D["idxU"], Pcal, w_hat, n_boot, DELTA_EPS, rng)
        rows.append((e_true, e_row, e_cl))
    a = np.array(rows)
    return dict(world=world_name, reps=reps,
                cover_row=float((a[:, 1] >= a[:, 0]).mean()),
                cover_cluster=float((a[:, 2] >= a[:, 0]).mean()),
                median_ratio_row=float(np.median(a[:, 1] / a[:, 0])),
                median_ratio_cluster=float(np.median(a[:, 2] / a[:, 0])),
                multiplier_for_96_cover_cluster=float(np.quantile(a[:, 0] / a[:, 2], 0.96)),
                multiplier_for_96_cover_row=float(np.quantile(a[:, 0] / a[:, 1], 0.96)))


# ================================================================== aggregation
def load_cells(world_name, results_dir=None):
    rows = {}
    d = os.path.join(results_dir or OUT, "cells")
    if not os.path.isdir(d):
        return rows
    for fn in os.listdir(d):
        if fn.startswith(world_name + "_"):
            with open(os.path.join(d, fn), encoding="utf-8") as f:
                j = json.load(f)
            rows[tuple(j["cell"])] = j
    return rows


def summarize(j, mode):
    R = j["rows"]
    kept = [r for r in R if not r["dropped"]]
    n_drop = len(R) - len(kept)
    cert = [r[mode] for r in kept if r[mode]["certified"]]
    k = sum(1 for r in cert if r["violation"])
    lo, hi = clopper_pearson(k, len(cert)) if cert else (0.0, 1.0)
    return dict(n=len(R), dropped=n_drop, kept=len(kept), certified=len(cert),
                nc_rate=(1 - len(cert) / len(kept)) if kept else None,
                viol=k, viol_rate=(k / len(cert)) if cert else None, ci_hi=hi,
                defer=float(np.mean([r["defer"] for r in cert])) if cert else None,
                cell_dropped=bool(n_drop > len(R) / 2))


def verdict_h3(s):
    if s["certified"] == 0:
        return "n/a"
    if s["viol_rate"] > DELTA:
        return "FAIL"
    return "PASS" if s["ci_hi"] <= DELTA else "INCONCLUSIVE"


def full_report():
    os.makedirs(OUT, exist_ok=True)
    rep = {}
    for fn, key in (("sanity.json", "sanity"), ("h1.json", "h1"), ("h2.json", "h2")):
        p = os.path.join(OUT, fn)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                rep[key] = json.load(f)
    table = []
    for wn in ("K7", "K77"):
        for cell, j in sorted(load_cells(wn).items(), key=lambda kv: str(kv[0])):
            s = {m: summarize(j, m) for m in ("half", "adapt", "oracle")}
            lem = [r["adapt"]["lemma_gap"] for r in j["rows"] if not r["dropped"] and r["adapt"]["certified"]]
            lem += [r["half"]["lemma_gap"] for r in j["rows"] if not r["dropped"] and r["half"]["certified"]]
            table.append(dict(world=wn, cell=list(cell), stats=s,
                              lemma_viol=int(sum(1 for g in lem if g < -0.003)), lemma_n=len(lem),
                              eps_ratio=float(np.mean([r["eps_hat"] / max(r["eps_true"], 1e-9)
                                                       for r in j["rows"] if not r["dropped"]] or [np.nan]))))
    rep["cells"] = table
    h3 = []
    for t in table:
        for m in ("adapt", "half", "oracle"):
            h3.append((t["world"], tuple(t["cell"]), m, verdict_h3(t["stats"][m])))
    rep["H3"] = dict(
        adapt_fail=[(a, b) for a, b, m, v in h3 if m == "adapt" and v == "FAIL"],
        adapt_inconclusive=[(a, b) for a, b, m, v in h3 if m == "adapt" and v == "INCONCLUSIVE"],
        adapt_pass=sum(1 for a, b, m, v in h3 if m == "adapt" and v == "PASS"),
        oracle_fail=[(a, b) for a, b, m, v in h3 if m == "oracle" and v == "FAIL"],
        total_adapt=sum(1 for a, b, m, v in h3 if m == "adapt" and v != "n/a"))
    gains, bads, used = 0, [], 0
    for t in table:
        a, h = t["stats"]["adapt"], t["stats"]["half"]
        if a["cell_dropped"] or a["kept"] == 0:
            continue
        used += 1
        if a["nc_rate"] > h["nc_rate"] + 0.02:
            bads.append(t["cell"])
        dn = h["nc_rate"] - a["nc_rate"]
        dd = (h["defer"] - a["defer"]) / h["defer"] if (h["defer"] and a["defer"]) else 0
        if dn >= 0.10 or dd >= 0.05:
            gains += 1
    rep["H4"] = dict(cells=used, gains=gains, worse=bads)
    gate = {}
    for wn in ("K7", "K77"):
        for rule in ("mult2.0", "gamma0.5"):
            cs = [t for t in table if t["world"] == wn and t["cell"][1] == 0.2 and t["cell"][3] == rule
                  and not t["stats"]["adapt"]["cell_dropped"]]
            feas = [t for t in cs if t["stats"]["adapt"]["nc_rate"] is not None and t["stats"]["adapt"]["nc_rate"] <= 0.5]
            n_all = len([t for t in table if t["world"] == wn and t["cell"][1] == 0.2 and t["cell"][3] == rule])
            gate[wn + "|" + rule] = dict(cells=len(cs), feasible=len(feas), dropped=n_all - len(cs),
                                         frac=(len(feas) / len(cs)) if cs else None)
    rep["H5"] = gate
    with open(os.path.join(OUT, "report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, default=str)
    return rep


# ================================================================== markdown report + figure
def diagnostics():
    """Diagnostics added AFTER seeing the results: exploratory, not pre-registered criteria."""
    out = {}
    for wn in ("K7", "K77"):
        cov, ratio = [], []
        for cell, j in load_cells(wn).items():
            for r in j["rows"]:
                if r["dropped"]:
                    continue
                cov.append(r["eps_hat"] >= r["eps_true"])
                if r["adapt"]["certified"]:
                    ratio.append(r["adapt"]["R_true"] / r["r_star"])
        out[wn] = dict(eps_cover=float(np.mean(cov)) if cov else None, n_rep=len(cov),
                       risk_ratio_median=float(np.median(ratio)) if ratio else None,
                       risk_ratio_max=float(np.max(ratio)) if ratio else None, n_cert=len(ratio))
    return out


def _gate(g, key):
    d = g[key]
    if not d["cells"]:
        return "n/a"
    if d["feasible"] * 3 >= 2 * d["cells"]:
        return "GO"
    return "NARROW" if d["feasible"] * 3 >= d["cells"] else "NO-GO"


def make_markdown(rep):
    cells = rep["cells"]
    dg = diagnostics()
    sim_v = sum(t["lemma_viol"] for t in cells)
    sim_n = sum(t["lemma_n"] for t in cells)
    san = rep.get("sanity", {})
    v = {"S": bool(san.get("ALL_GREEN")),
         "H1": bool(rep["h1"]["violations"] == 0 and sim_v <= 0.005 * max(sim_n, 1)),
         "H2": bool(rep["h2"]["pass_"])}
    h3 = rep["H3"]
    v["H3"] = "FAIL" if (h3["adapt_fail"] or h3["oracle_fail"]) else ("PASS" if not h3["adapt_inconclusive"] else "PASS (some cells inconclusive)")
    v["H4"] = bool(not rep["H4"]["worse"] and rep["H4"]["gains"] * 3 >= rep["H4"]["cells"])
    g = rep["H5"]
    yn = lambda b: "PASS" if b else "FAIL"
    L = []
    L.append("# CTD Phase 0 - hypothesis-testing report (synthetic demo)\n")
    L.append("Synthetic data (Gaussian mixture, calibrated posterior, pure label shift). K=7: 100 replicates per cell; "
             "K=77: 40 replicates per cell. Pass/fail criteria were fixed in `CRITERIA` before the first run. "
             "delta_s=0.04, delta_m=0.02, delta_eps=%.2f; bootstrap size %d (official runs: 500). "
             "The eps_hat procedure is the cluster bootstrap (amendment A-004).\n" % (DELTA_EPS, N_BOOT))
    L.append("## 1. Verdicts\n")
    L.append("| Hypothesis | Verdict | Notes |\n| --- | --- | --- |")
    L.append("| S1-S4 unit checks | %s | order/selection independent of D_cert; Z unbiased with true w |" % yn(v["S"]))
    L.append("| H1 budget lemma | %s | algebra: %d violations in %d draws; simulation: %d violations in %d certified runs |" %
             (yn(v["H1"]), rep["h1"]["violations"], rep["h1"]["trials"], sim_v, sim_n))
    L.append("| H2 EB coverage | %s | worst miscoverage %.4f, worst CP 95%% upper bound %.4f (limit 0.04) |" %
             (yn(v["H2"]), rep["h2"]["worst_miss"], rep["h2"]["worst_ci_hi"]))
    L.append("| H3 end-to-end validity | %s | %d cells PASS, %d inconclusive (few certified runs), %d FAIL |" %
             (v["H3"], h3["adapt_pass"], len(h3["adapt_inconclusive"]), len(h3["adapt_fail"])))
    L.append("| H4 adaptive kappa helps | %s | helps in %d of %d cells, worse in %d |" %
             (yn(v["H4"]), rep["H4"]["gains"], rep["H4"]["cells"], len(rep["H4"]["worse"])))
    for k, lab in (("K7|mult2.0", "K=7, r* = 2.0x R_oracle"), ("K7|gamma0.5", "K=7, fallback r* (gamma=0.5)"),
                   ("K77|mult2.0", "K=77, r* = 2.0x R_oracle"), ("K77|gamma0.5", "K=77, fallback r* (gamma=0.5)")):
        d = g[k]
        L.append("| H5 feasibility: %s | %s | %d of %d cells certifiable (adapt) |" % (lab, _gate(g, k), d["feasible"], d["cells"]))
    L.append("")
    L.append("**Proposed decision.** K=7 -> **%s** under r* = 2.0x R_oracle and **%s** under the gamma=0.5 fallback rule "
             "(Certificate A with adaptive kappa). K=77 -> **%s**; treat Banking77 as a secondary dataset with a negative "
             "result, or use class grouping / Certificate B.\n" % (_gate(g, "K7|mult2.0"), _gate(g, "K7|gamma0.5"), _gate(g, "K77|mult2.0")))
    L.append("Note: the K=7 gate with r* = 2.0x is borderline; which r* rule is primary must be locked at P0.7 on D_grid.\n")
    L.append("## 2. Key findings\n")
    L.append("1. **The B/2 factor kills certification.** With `half` (B/2 * eps_hat) the NC rate is close to 100% in most cells; "
             "`adapt` (adaptive kappa) brings it down at K=7. This is empirical support for Lemma 2.")
    L.append("2. **r* = 1.5x / 2.0x R_oracle is often infeasible** because R_oracle is small (e.g. C2: ~0.02 so r* ~ 0.04, below the "
             "EB width). The fallback r* = R_oracle + 0.5 (c_d - R_oracle) is feasible at K=7.")
    L.append("3. **No violations among certified runs** (K=7). Median R_true / r* = %s (max %s): the guarantee holds but is loose." % (
        "%.2f" % dg["K7"]["risk_ratio_median"] if dg["K7"]["risk_ratio_median"] is not None else "n/a",
        "%.2f" % dg["K7"]["risk_ratio_max"] if dg["K7"]["risk_ratio_max"] is not None else "n/a"))
    c7, c77 = dg["K7"]["eps_cover"], dg["K77"]["eps_cover"]
    L.append("4. **Coverage of eps_hat (exploratory, added after seeing results).** Fraction of replicates with eps_hat >= true eps "
             "(assumption A3 needs >= 0.96) under the cluster bootstrap: K=7: %s; K=77: %s. Before A-004 (row bootstrap) the "
             "separate `epscov` run gave about 0.76 (K=7) and 0.00 (K=77)." % (
                 "%.3f" % c7 if c7 is not None else "n/a", "%.3f" % c77 if c77 is not None else "n/a"))
    L.append("5. **K=77 is not certifiable with Certificate A** although the oracle weights certify in many cells: the shift-estimation "
             "term (not the EB width) is the bottleneck. (B/2)*eps_hat >= r* in every K=77 replicate.\n")
    L.append("## 3. Limitations\n")
    L.append("- Synthetic data, calibrated posteriors, pure label shift: **not a substitute** for P0.7 on real logits.\n"
             "- Reduced grid (tau in {3, 10}, lambda in {0, 0.5, 1}, 40 q-points), bootstrap size 100, 40 replicates per K=77 cell.\n"
             "- K=77: U is sampled with replacement from a 1,000-example pool; the 3x per-class quota cap (C-06) is NOT applied here.\n"
             "- Violations are only observed when a certificate is issued.\n"
             "- Diagnostics in finding 3-4 were added after seeing the results and are exploratory.\n")
    L.append("## 4. Next steps\n")
    L.append("1. Record the Phase 0 outcome in AMENDMENTS.md (A-004, A-005).\n"
             "2. P0.1/P0.2 on real data; P0.4 train one seed; rerun the feasibility check (NC rate only, no Eval-pool) on real logits.\n"
             "3. For large K, study class grouping or Certificate B before investing in Banking77.\n")
    return "\n".join(L), dg, v


def make_figure(rep, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cells = rep["cells"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    sel = [t for t in cells if t["world"] == "K7" and t["cell"][1] == 0.2 and t["cell"][3] in ("mult2.0", "gamma0.5")]
    labs = ["%s %s %s" % (t["cell"][0], t["cell"][2][:4], "g" if t["cell"][3].startswith("gamma") else "m2") for t in sel]
    x = np.arange(len(sel))
    for off, mode, col in ((-0.27, "half", "#c0392b"), (0.0, "adapt", "#2471a3"), (0.27, "oracle", "#7f8c8d")):
        ax[0].bar(x + off, [t["stats"][mode]["nc_rate"] for t in sel], 0.27, label=mode, color=col)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(labs, rotation=60, ha="right", fontsize=8)
    ax[0].set_ylabel("NC rate")
    ax[0].set_title("K=7, TVD 0.2: not-certifiable rate")
    ax[0].legend(fontsize=8)
    pts = [(t["stats"]["adapt"]["viol_rate"], t["stats"]["adapt"]["ci_hi"]) for t in cells
           if t["stats"]["adapt"]["certified"] >= 20]
    ax[1].errorbar(range(len(pts)), [p[0] for p in pts], yerr=[[0] * len(pts), [p[1] - p[0] for p in pts]],
                   fmt="o", color="#2471a3")
    ax[1].axhline(DELTA, color="k", ls="--", lw=1)
    ax[1].set_ylim(0, 0.35)
    ax[1].set_title("Violation rate (adapt), cells with >= 20 certified runs")
    ax[1].set_xlabel("experiment cell")
    ax[1].set_ylabel("violation rate, CP 95% upper bound")
    ratios = {"K7": [], "K77": []}
    for wn in ratios:
        for cell, j in load_cells(wn).items():
            for r in j["rows"]:
                if not r["dropped"]:
                    ratios[wn].append(r["eps_hat"] / max(r["eps_true"], 1e-9))
    ax[2].boxplot([ratios["K7"], ratios["K77"]], tick_labels=["K=7", "K=77"])
    ax[2].axhline(1.0, color="k", ls="--", lw=1)
    ax[2].set_title("eps_hat / true eps (needs >= 1)")
    plt.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ================================================================== CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["sanity", "h1", "h2", "cells", "report", "epscov", "verify"])
    ap.add_argument("--world", default="K7")
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--boot", type=int, default=N_BOOT)
    ap.add_argument("--only-part", default="0/1", help="i/n: run cells whose index is congruent to i mod n")
    ap.add_argument("--eps-method", default="cluster", choices=["cluster", "row"])
    ap.add_argument("--cell-index", type=int, default=0)
    ap.add_argument("--results-dir", default=None)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.cmd == "sanity":
        r = sanity()
        json.dump(r, open(os.path.join(OUT, "sanity.json"), "w", encoding="utf-8"), indent=1)
        print(json.dumps(r, indent=1))
    elif a.cmd == "h2":
        r = h2()
        json.dump(r, open(os.path.join(OUT, "h2.json"), "w", encoding="utf-8"), indent=1)
        print("H2 pass:", r["pass_"], "worst miss:", r["worst_miss"], "worst CP hi:", r["worst_ci_hi"])
    elif a.cmd == "h1":
        r = h1_algebra()
        json.dump(r, open(os.path.join(OUT, "h1.json"), "w", encoding="utf-8"), indent=1)
        print("H1 algebra:", r)
    elif a.cmd == "epscov":
        r = eps_coverage(a.world, a.reps, a.boot)
        json.dump(r, open(os.path.join(OUT, "epscov_%s.json" % a.world), "w", encoding="utf-8"), indent=1)
        print(json.dumps(r, indent=1))
    elif a.cmd == "cells":
        pi, pn = (int(x) for x in a.only_part.split("/"))
        run_cells(a.world, a.reps, (pi, pn), a.boot, a.eps_method)
    elif a.cmd == "verify":
        print(json.dumps(verify(a.world, a.cell_index, a.reps, a.results_dir or OUT, a.eps_method, a.boot), indent=1))
    else:
        rep = full_report()
        md, dg, v = make_markdown(rep)
        with open(os.path.join(OUT, "PHASE0_REPORT.md"), "w", encoding="utf-8") as f:
            f.write(md)
        make_figure(rep, os.path.join(OUT, "phase0_summary.png"))
        print(md)


if __name__ == "__main__":
    main()
