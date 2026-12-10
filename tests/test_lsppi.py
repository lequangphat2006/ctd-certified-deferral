"""Tests for the LS-PPI certificate (src/ctd/lsppi.py): identity, betting-bound coverage, violation rate in a
synthetic label-shift world with a deliberately miscalibrated model. No data / GPU needed."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402

from ctd import lsppi as L  # noqa: E402
from ctd import phase0 as P  # noqa: E402

K, DIM = 4, 4
MU = 1.6 * np.eye(K, DIM)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def model_probs(x, temp=0.55):                     # temp<1 => over-confident, deliberately miscalibrated
    return softmax((x @ MU.T - 0.5 * (MU ** 2).sum(1)) / temp)


def sample_class(k, n, rng):
    x = MU[k] + rng.normal(size=(n, DIM))
    return x


def make_world(rng, n_dw=600, n_grid=600, n_cert=900, n_u=800, pi_src=None, pi_tgt=None):
    pi_src = np.array([0.4, 0.3, 0.2, 0.1]) if pi_src is None else pi_src
    pi_tgt = np.array([0.2, 0.2, 0.3, 0.3]) if pi_tgt is None else pi_tgt

    def lab(n, pi):
        y = rng.choice(K, size=n, p=pi)
        x = np.stack([MU[c] + rng.normal(size=DIM) for c in y])
        return model_probs(x), y
    Pdw, ydw = lab(n_dw, pi_src)
    Pg, yg = lab(n_grid, pi_src)
    Pc, yc = lab(n_cert, pi_src)
    PuA, _ = lab(n_u, pi_tgt)
    PuB, _ = lab(n_u, pi_tgt)
    D = dict(K=K, P_dw=Pdw, y_dw=ydw, P_dgrid=Pg, y_dgrid=yg, P_dcert=Pc, y_dcert=yc, Pcal=Pdw.mean(0), H=np.array([0]))
    return D, PuA, PuB, pi_tgt


class TestLSPPI(unittest.TestCase):
    def test_wsr_coverage(self):
        rng = np.random.default_rng(1)
        viol = sum(L.wsr_upper(rng.beta(0.5, 8, size=(80, 1)), 0.05)[0] < 0.5 / 8.5 for _ in range(300))
        self.assertLessEqual(viol / 300, 0.05)

    def test_sup_ball(self):
        a = np.array([0.3, 0.1, 0.5]); pi = np.array([0.5, 0.3, 0.2])
        self.assertAlmostEqual(L.sup_l1_ball(a, pi, 0.2), 0.32)
        self.assertAlmostEqual(L.sup_l1_ball(a, pi, 0.0), float(pi @ a))

    def test_identity_exact_in_population(self):
        """R_Q = E_Q[h] + sum_k pi_k Delta_k with large Monte-Carlo samples (up to MC error)."""
        rng = np.random.default_rng(3)
        Lbar = P.build_cost(K, [0], "C2"); Lh = P.lbar_h(Lbar); kmax = 3
        pi_tgt = np.array([0.2, 0.2, 0.3, 0.3]); n = 40000
        xs = [sample_class(k, n, rng) for k in range(K)]
        Pk = [model_probs(x) for x in xs]
        q = np.array([0.5])
        lhs = 0.0; e_h = 0.0; rect = 0.0
        for k in range(K):
            S = P.scores(Pk[k], Lbar, 0.5)
            Lall = L.class_loss_tensor(Pk[k], S, q, kmax, Lbar, K, Lh)       # (n,K,1)
            h = np.einsum("nk,nkq->nq", Pk[k], Lall)[:, 0]
            lk = Lall[:, k, 0]
            lhs += pi_tgt[k] * lk.mean()
            e_h += pi_tgt[k] * h.mean()
            rect += pi_tgt[k] * (lk - h).mean()
        self.assertAlmostEqual(lhs, e_h + rect, places=10)

    def test_violation_rate_synthetic(self):
        """With oracle eps (A3 exact) the certificate must not be violated more often than delta_u+delta_c."""
        rng = np.random.default_rng(7)
        Lbar = P.build_cost(K, [0], "C2"); kmax = 3
        alphas = np.geomspace(0.02, 0.4, 8)
        n_rep, bad = 24, 0
        for rep in range(n_rep):
            D, PuA, PuB, pi_tgt = make_world(rng)
            w_hat = np.ones(K)                      # identity weights: isolates the statistical part
            pi_hat = D["Pcal"] * w_hat; pi_hat /= pi_hat.sum()
            eps = float(np.abs(pi_hat - pi_tgt).sum())
            cands = L.build_candidates(D, w_hat, pi_hat, eps, PuB, Lbar, kmax, 0.03, 0.03,
                                       taus=(10.0,), lams=(0.5,), alphas=alphas)
            # true class-conditional risks for each candidate (rebuild q exactly as build_candidates does)
            Lh = P.lbar_h(Lbar); yg = D["y_dgrid"]; cnt = np.bincount(yg, minlength=K)
            wt = np.minimum(w_hat, 10.0)
            Pg = P.norm_rows(D["P_dgrid"] * wt)
            Sg = P.scores(Pg, Lbar, 0.5)
            q = P.weighted_quantiles(Sg[np.arange(len(yg)), yg], pi_hat[yg] / np.maximum(cnt[yg], 1), 1 - alphas)
            Rk = np.zeros((K, len(q)))
            for k in range(K):
                Pk = P.norm_rows(model_probs(sample_class(k, 20000, rng)) * wt)
                lk, _ = P.policy_eval(Pk, P.scores(Pk, Lbar, 0.5), q, kmax, Lbar, np.full(len(Pk), k), Lh)
                Rk[k] = lk.mean(0)
            Rtrue = pi_tgt @ Rk
            by_alpha = {round(c["alpha"], 9): c for c in cands}
            bad += any(by_alpha[round(float(a), 9)]["ub"] < Rtrue[j] - 0.004 for j, a in enumerate(alphas))
        self.assertLessEqual(bad / n_rep, 0.06 + 0.12)     # nominal 0.06; slack for 24 replicates

    def test_fixed_sequence_prefix(self):
        front = [dict(ub=0.05), dict(ub=0.09), dict(ub=0.2), dict(ub=0.07)]
        n, last = L.fixed_sequence(front, 0.1)
        self.assertEqual(n, 2); self.assertEqual(last["ub"], 0.09)
        self.assertEqual(L.fixed_sequence([dict(ub=0.3)], 0.1), (0, None))


if __name__ == "__main__":
    unittest.main()
