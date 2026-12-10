"""CTD v3 certificate: Label-Shift Prediction-Powered Inference (LS-PPI) with betting bounds.

STATUS: exploratory redesign (A-014, Tier 0, post-hoc). NOT part of the frozen v2/v3.0 protocol.

Identity (exact; see docs/CTD_V3_METHOD.md for the proof)
---------------------------------------------------------
Label shift: Q(x,y) = Q(y) P(x|y).  The class-conditional risks R_k(theta) = E_P[l_theta(x,y) | y=k]
do not depend on the target prior, so  R_Q(theta) = sum_k pi_k R_k(theta).  For ANY fixed measurable
h(x) in [0, B]:

    R_Q(theta) = E_Q[h_theta(x)] + sum_k pi_k * Delta_k(theta),
    Delta_k(theta) = E_P[ l_theta(x, k) - h_theta(x) | y = k ].

Take h_theta(x) = sum_y p~(y|x) l_theta(x, y) (the model's own expected loss).  Then
  * T1 = upper confidence bound of E_Q[h] from the UNLABELED target sample (betting bound),
  * T2 = sup over the L1 ball {pi : ||pi - pi_hat||_1 <= eps_hat} of sum_k pi_k * UCB(Delta_k),
         UCB(Delta_k) from the LABELED source set D_cert (betting bound, delta_c / K per class).
The certificate is  UB = T1 + T2.  When the model is calibrated Delta_k ~ 0 and UB ~ the plug-in risk;
miscalibration is *paid for* only through the (small) rectifier Delta_k, not through importance weights.

Independence structure (what makes the bound rigorous; everything else is a stated assumption)
------------------------------------------------------------------------------------------------
  U_A  (unlabeled target, part A) -> w_hat, pi_hat, eps_hat           (fixed afterwards)
  U_B  (unlabeled target, part B) -> mean of h                       (iid given A, D_w, D_grid)
  D_grid (labeled source)         -> conformal thresholds q, ordering of candidates
  D_cert (labeled source)         -> Delta_k (iid within class given the class counts)
Assumption A3 (as in CTD v2): ||pi_Q - pi_hat||_1 <= eps_hat, with eps_hat calibrated empirically
(p07c).  A3 is NOT proved; it is checked by a coverage study.
"""
import numpy as np

from . import phase0 as P


# ----------------------------------------------------------------------------------------------
# betting upper confidence bound (Waudby-Smith & Ramdas 2024, hedged-capital style, predictable plug-in)
# ----------------------------------------------------------------------------------------------
def wsr_upper(X, delta, M=400, c=0.75):
    """One-sided (1-delta) upper confidence bound for E[X], X in [0,1].
    X: (n, Q) iid draws (row order = processing order; the bets are predictable).  Returns (Q,).
    Validity: for each fixed m, K_t(m) = prod (1 - lam_i (X_i - m)) is a nonnegative supermartingale for
    any predictable lam_i in [0, c/(1-m)] whenever E[X] >= m; Ville's inequality gives P(sup K >= 1/delta) <= delta.
    The returned bound is the largest grid m that is not rejected, rounded UP to the grid (conservative)."""
    n, Q = X.shape
    if n < 2:
        return np.ones(Q)
    m = (np.arange(1, M + 1) / M)[None, :]
    cap = c / np.maximum(1.0 - m, 1.0 / M)
    logK = np.zeros((Q, M))
    s1 = np.zeros(Q); s2 = np.zeros(Q)
    var = np.full(Q, 0.25)
    L = 2.0 * np.log(1.0 / delta)
    for t in range(1, n + 1):
        lam = np.minimum(np.sqrt(L / (var * t * np.log(1.0 + t)))[:, None], cap)
        x = X[t - 1][:, None]
        logK += np.log1p(-lam * (x - m))
        s1 += X[t - 1]
        mu = (0.5 + s1) / (t + 1)
        s2 += (X[t - 1] - mu) ** 2
        var = (0.25 + s2) / (t + 1)
    ok = ~(logK >= np.log(1.0 / delta))
    idx = np.where(ok.any(1), M - 1 - np.argmax(ok[:, ::-1], axis=1), M - 1)
    return np.where(ok.any(1), (idx + 1) / M, 1.0)


def sup_l1_ball(a, pi_hat, eps):
    """max over {pi in simplex, ||pi - pi_hat||_1 <= eps} of pi . a   (exact greedy)."""
    pi = pi_hat.astype(float).copy()
    top = int(np.argmax(a))
    d = min(eps / 2.0, 1.0 - pi[top])
    pi[top] += d
    rem = d
    for k in np.argsort(a):
        if k == top:
            continue
        t = min(pi[k], rem)
        pi[k] -= t
        rem -= t
        if rem <= 1e-15:
            break
    return float(pi @ a)


def class_loss_tensor(Pt, S, q, kmax, Lbar, K, Lh):
    """(n, K, Q): loss of the three-way policy if the true label were k, for every k."""
    n = len(Pt)
    out = np.empty((n, K, len(q)))
    for k in range(K):
        out[:, k, :], _ = P.policy_eval(Pt, S, q, kmax, Lbar, np.full(n, k), Lh)
    return out


# ----------------------------------------------------------------------------------------------
# candidates, Pareto ordering, fixed-sequence testing
# ----------------------------------------------------------------------------------------------
def build_candidates(D, w_hat, pi_hat, eps, U_x, Lbar, kmax, delta_u=0.03, delta_c=0.03,
                     taus=None, lams=None, alphas=None):
    """All candidate policies theta = (tau, lambda, alpha) with their LS-PPI upper bound.
    `U_x`: model probabilities of the unlabeled target sample used for T1 (part B, independent of the
    sample that produced w_hat / pi_hat / eps).  Returns a list of dicts sorted by D_grid plug-in risk."""
    taus = P.TAUS if taus is None else taus
    lams = P.LAMS if lams is None else lams
    alphas = P.ALPHAS if alphas is None else alphas
    K, Lh = D["K"], P.lbar_h(Lbar)
    yg, yc = D["y_dgrid"], D["y_dcert"]
    B = P.BMAX
    cnt_g = np.bincount(yg, minlength=K)
    out = []
    for tau in taus:
        wt = np.minimum(w_hat, tau)
        Pg = P.norm_rows(D["P_dgrid"] * wt)
        Pc = P.norm_rows(D["P_dcert"] * wt)
        Pu = P.norm_rows(U_x * wt)
        for lam in lams:
            Sg = P.scores(Pg, Lbar, lam)
            q = P.weighted_quantiles(Sg[np.arange(len(yg)), yg], pi_hat[yg] / np.maximum(cnt_g[yg], 1), 1 - alphas)
            lg, dg = P.policy_eval(Pg, Sg, q, kmax, Lbar, yg, Lh)
            rhat = pi_hat @ np.stack([lg[yg == k].mean(0) for k in range(K)])
            dhat = pi_hat @ np.stack([dg[yg == k].mean(0) for k in range(K)])
            Sc = P.scores(Pc, Lbar, lam)
            Su = P.scores(Pu, Lbar, lam)
            Lc = class_loss_tensor(Pc, Sc, q, kmax, Lbar, K, Lh)
            Lu = class_loss_tensor(Pu, Su, q, kmax, Lbar, K, Lh)
            hc = np.einsum("nk,nkq->nq", Pc, Lc)
            hu = np.einsum("nk,nkq->nq", Pu, Lu)
            T1 = B * wsr_upper(np.clip(hu / B, 0, 1), delta_u)
            Dk = np.zeros((K, len(q)))
            for k in range(K):
                m = yc == k
                if m.sum() < 2:
                    Dk[k] = B                      # no information on this class: worst case
                    continue
                Z = (Lc[m, k, :] - hc[m] + B) / (2 * B)
                Dk[k] = 2 * B * wsr_upper(np.clip(Z, 0, 1), delta_c / K) - B
            T2 = np.array([sup_l1_ball(Dk[:, j], pi_hat, eps) for j in range(len(q))])
            point = hu.mean(0) + np.array([pi_hat @ np.array([(Lc[yc == k, k, j] - hc[yc == k, j]).mean()
                                                              if (yc == k).any() else 0.0 for k in range(K)])
                                           for j in range(len(q))])
            for j in range(len(q)):
                out.append(dict(tau=float(tau), lam=float(lam), alpha=float(alphas[j]), rhat=float(rhat[j]),
                                defer_hat=float(dhat[j]), T1=float(T1[j]), T2=float(T2[j]),
                                ub=float(T1[j] + T2[j]), point=float(point[j])))
    out.sort(key=lambda c: (c["rhat"], c["defer_hat"]))
    return out


def pareto_order(cands):
    """Pareto frontier of (D_grid plug-in risk, D_grid deferral rate), ordered by increasing risk
    (= decreasing deferral).  Depends only on D_grid / part A: data-independent w.r.t. D_cert and U_B."""
    front, best_def = [], np.inf
    for c in sorted(cands, key=lambda c: (c["rhat"], c["defer_hat"])):
        if c["defer_hat"] < best_def - 1e-12:
            front.append(c)
            best_def = c["defer_hat"]
    return front


def fixed_sequence(front, r_star):
    """Fixed-sequence testing (Learn-then-Test, Pareto Testing): walk the frontier from the safest candidate
    and stop at the first one whose upper bound is not below r_star.  The whole prefix is certified at the
    single level delta_u + delta_c (no multiplicity correction needed).  Returns (n_passed, last_passed|None)."""
    passed = []
    for c in front:
        if c["ub"] < r_star:
            passed.append(c)
        else:
            break
    return len(passed), (passed[-1] if passed else None)


def split_unlabeled(idx_or_n, seed):
    """Random 50/50 split of the unlabeled target indices into parts A and B."""
    idx = np.arange(idx_or_n) if np.isscalar(idx_or_n) else np.asarray(idx_or_n)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(idx))
    h = len(idx) // 2
    return idx[perm[:h]], idx[perm[h:]]
