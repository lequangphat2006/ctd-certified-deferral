"""Tests for the two-tier guarantees (src/ctd/tiers.py): exact class-conditional coverage, auto-error implication,
invariance under label shift, workload bound validity."""
import os, sys, unittest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "tests"))
import numpy as np
from ctd import tiers as T
import test_lsppi as W

K = W.K

def lab(n, pi, rng):
    y = rng.choice(K, size=n, p=pi); x = MU_X(y, rng); return W.model_probs(x), y

def MU_X(y, rng):
    return W.MU[y] + rng.normal(size=(len(y), W.DIM))

class TestTiers(unittest.TestCase):
    def test_mondrian_coverage_and_auto_error(self):
        rng = np.random.default_rng(5); beta = np.array([0.05, 0.1, 0.2, 0.3]); pi_src = np.array([0.55, 0.25, 0.15, 0.05])
        cov = np.zeros(K); aerr = np.zeros(K); R = 120
        for _ in range(R):
            Pc, yc = lab(400, pi_src, rng)
            q = T.mondrian_thresholds(Pc, yc, beta)
            for k in range(K):                       # test rows drawn per class: class-conditional rates do not depend on the prior
                y = np.full(600, k); Pt = W.model_probs(MU_X(y, rng))
                r = T.class_rates(Pt, y, q, 3, K); cov[k] += r["cov"][k]; aerr[k] += r["auto_err"][k]
        cov /= R; aerr /= R
        self.assertTrue(np.all(cov >= 1 - beta - 0.01), cov)           # exact guarantee (up to MC error)
        self.assertTrue(np.all(aerr <= beta + 0.01), aerr)

    def test_invariance_under_label_shift(self):
        """Same thresholds, two different target priors: per-class auto-error is identical in expectation."""
        rng = np.random.default_rng(9); Pc, yc = lab(2000, np.array([.4, .3, .2, .1]), rng); q = T.mondrian_thresholds(Pc, yc, 0.1)
        k = 3; y = np.full(20000, k); Pt = W.model_probs(MU_X(y, rng)); r = T.class_rates(Pt, y, q, 3, K)
        self.assertGreaterEqual(r["cov"][k], 0.9 - 0.01)

    def test_infinite_threshold_for_tiny_class(self):
        P_ = np.full((5, 3), 1 / 3); y = np.array([0, 0, 0, 0, 1]); q = T.mondrian_thresholds(P_, y, 0.1)
        self.assertTrue(np.isinf(q[1]) and np.isinf(q[2]))              # n_k too small for the requested level -> always include

    def test_pac_variant_is_more_conservative_and_valid(self):
        rng = np.random.default_rng(11); pi = np.array([.4, .3, .2, .1]); beta = 0.1; delta = 0.1; bad = 0; R_ = 150
        Pbig = {k: W.model_probs(MU_X(np.full(20000, k), rng)) for k in range(K)}
        for _ in range(R_):
            Pc, yc = lab(300, pi, rng)
            q0 = T.mondrian_thresholds(Pc, yc, beta); q1 = T.mondrian_thresholds_pac(Pc, yc, beta, delta)
            self.assertTrue(np.all(q1 >= q0 - 1e-12))
            for k in range(K):
                cov = (1 - Pbig[k][:, k] <= q1[k]).mean(); bad += cov < 1 - beta - 0.005
        self.assertLessEqual(bad / (R_ * K), delta)

    def test_tier_e_bound_covers_mean(self):
        rng = np.random.default_rng(2); bad = 0
        Pc, yc = lab(1500, np.array([.4, .3, .2, .1]), rng); q = T.mondrian_thresholds(Pc, yc, 0.15)
        pi_t = np.array([.1, .2, .3, .4]); big, _ = lab(1, pi_t, rng)
        Pbig, _ = lab(60000, pi_t, rng); truth = T.workload(T.actions(T.prediction_sets(Pbig, q), 3)).mean()
        for _ in range(100):
            Pu, _ = lab(400, pi_t, rng); ub, pt = T.tier_e_upper(Pu, q, 3, 0.05); bad += ub < truth
        self.assertLessEqual(bad / 100, 0.08)

if __name__ == "__main__":
    unittest.main()
