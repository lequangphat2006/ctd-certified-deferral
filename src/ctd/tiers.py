"""CTD v3 two-tier guarantees (EXPLORATORY, A-015 draft).  Who gives what:

  Tier S  SAFETY      labels from the SOURCE (D_cal) only.  Class-conditional (Mondrian) conformal sets.
                      Guarantee, exact in finite samples:  P(y in C(x) | y=k) >= 1-beta_k  for every class k.
                      Consequence: P(auto action is wrong | y=k) <= beta_k  (an auto action is a singleton set; if it is wrong, y is not in the set).
                      Under label shift P(x|y) is unchanged, so this holds in the target verbatim: NO prior estimate, NO eps, NO A3.
  Tier E  EFFICIENCY  UNLABELED target sample U only.  The action (auto / shortlist / defer) is a function of x, so the target
                      workload E_Q[cost(x)] is a plain mean over U, bounded with a betting bound.  No labels, no prior estimate, no A3.
  Tier C  AGGREGATE   (optional) the LS-PPI certificate of lsppi.py: needs source labels + U + the prior estimate (A3).

Sets: C(x) = { j : 1 - p_j(x) <= q_j },  q_j = the ceil((n_j+1)(1-beta_j))-th smallest calibration score of class j (inf if it does not exist).
Action: |C|=1 -> auto, 2..kmax -> shortlist, 0 or >kmax -> defer.
"""
import numpy as np

from . import lsppi as L
from . import phase0 as P

AUTO, SHORT, DEFER = 0, 1, 2


def mondrian_thresholds(P_cal, y_cal, beta):
    """beta: scalar or (K,) miscoverage level per class.  Returns q (K,)."""
    K = P_cal.shape[1]
    beta = np.broadcast_to(np.asarray(beta, float), (K,))
    q = np.full(K, np.inf)
    for k in range(K):
        s = np.sort(1.0 - P_cal[y_cal == k][:, k])
        n = len(s)
        i = int(np.ceil((n + 1) * (1.0 - beta[k]))) - 1        # 0-based index of the order statistic
        if i < n:
            q[k] = s[i]
    return q


def mondrian_thresholds_pac(P_cal, y_cal, beta, delta):
    """Calibration-conditional (PAC / training-conditional, Vovk 2012) variant: with probability >= 1-delta over the calibration set
    the class-conditional coverage is >= 1-beta_k.  For the i-th order statistic (1-indexed) of n scores the coverage of the
    threshold is Beta(i, n+1-i); take the smallest i with P(Beta >= 1-beta) >= 1-delta.  delta is PER CLASS (use delta/|classes| for a union)."""
    from scipy.stats import beta as B
    K = P_cal.shape[1]
    beta = np.broadcast_to(np.asarray(beta, float), (K,))
    q = np.full(K, np.inf)
    for k in range(K):
        s = np.sort(1.0 - P_cal[y_cal == k][:, k])
        n = len(s)
        for i in range(1, n + 1):
            if B.sf(1.0 - beta[k], i, n + 1 - i) >= 1.0 - delta:
                q[k] = s[i - 1]
                break
    return q


def marginal_threshold(P_cal, y_cal, beta, weights=None):
    """Single threshold on the score of the TRUE label (marginal split conformal); optional per-sample weights."""
    s = 1.0 - P_cal[np.arange(len(y_cal)), y_cal]
    n = len(s)
    if weights is None:
        i = int(np.ceil((n + 1) * (1.0 - beta))) - 1
        return float(np.sort(s)[i]) if i < n else np.inf
    w = np.asarray(weights, float)
    return float(P.weighted_quantiles(s, w, np.array([1.0 - beta]))[0])


def prediction_sets(Pm, q):
    """(n,K) bool.  q may be (K,) (class-wise) or scalar (marginal)."""
    return (1.0 - Pm) <= np.asarray(q, float)


def actions(C, kmax):
    size = C.sum(1)
    out = np.full(len(C), DEFER)
    out[size == 1] = AUTO
    out[(size >= 2) & (size <= kmax)] = SHORT
    return out


def workload(act, c_short=P.C_S, c_defer=P.C_D):
    return np.where(act == SHORT, c_short, np.where(act == DEFER, c_defer, 0.0))


def class_rates(Pm, y, q, kmax, K):
    """Per-class rates on labeled rows: coverage, auto-error, shortlist, defer, workload."""
    C = prediction_sets(Pm, q)
    act = actions(C, kmax)
    cov = C[np.arange(len(y)), y]
    out = dict(cov=np.full(K, np.nan), auto_err=np.full(K, np.nan), short=np.full(K, np.nan), defer=np.full(K, np.nan),
               auto=np.full(K, np.nan), work=np.full(K, np.nan))
    for k in range(K):
        m = y == k
        if not m.any():
            continue
        out["cov"][k] = cov[m].mean()
        out["auto_err"][k] = ((act[m] == AUTO) & ~cov[m]).mean()
        out["short"][k] = (act[m] == SHORT).mean()
        out["defer"][k] = (act[m] == DEFER).mean()
        out["auto"][k] = (act[m] == AUTO).mean()
        out["work"][k] = workload(act[m]).mean()
    return out


def tier_e_upper(U_P, q, kmax, delta=0.05, c_short=P.C_S, c_defer=P.C_D):
    """(1-delta) upper confidence bound on the target workload E_Q[cost(x)] from an unlabeled target sample.
    cost in [0, c_defer] (requires c_short <= c_defer); betting bound on cost / c_defer."""
    cost = workload(actions(prediction_sets(U_P, q), kmax), c_short, c_defer) / c_defer
    return float(c_defer * L.wsr_upper(cost[:, None], delta)[0]), float(c_defer * cost.mean())
