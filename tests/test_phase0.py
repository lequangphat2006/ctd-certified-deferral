"""Unit tests. Run from the repo root:  python -m unittest discover -s tests -v
(the stored-evidence tests need results/phase0 to be present)."""
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from ctd import phase0 as P  # noqa: E402


class TestCore(unittest.TestCase):
    def test_sanity_checks_green(self):
        r = P.sanity()
        self.assertTrue(r["S1_loss_bounds"])
        self.assertTrue(r["S2_tvd_generator"])
        self.assertTrue(r["S3_order_invariant_to_Dcert"])
        self.assertTrue(r["S4_unbiased_Z"])

    def test_lemma_algebra(self):
        r = P.h1_algebra(n=20000)
        self.assertEqual(r["violations"], 0)

    def test_eb_coverage_small(self):
        rng = np.random.default_rng(0)
        trials, n, tauB = 4000, 500, 11.0
        Z = tauB * (rng.random((n, trials)) < 0.02)
        k = int((P.eb_upper(Z, tauB, P.DELTA_S) < 0.02 * tauB).sum())
        _, ci_hi = P.clopper_pearson(k, trials)
        self.assertLessEqual(ci_hi, P.DELTA_S * 1.2)

    def test_kappa_never_exceeds_half_B(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 7, 3000)
        loss = rng.random((3000, 5)) * P.BMAX
        k = P.kappa_hat(loss, y, 7, P.BMAX, P.DELTA_M)
        self.assertTrue((k <= P.BMAX / 2 + 1e-12).all())

    def test_cost_matrices_normalised(self):
        w = P.World("K7")
        for L in w.L.values():
            self.assertTrue(L.min() >= 0 and L.max() <= 1 and np.allclose(np.diag(L), 0))


class TestStoredEvidence(unittest.TestCase):
    """Stored Phase 0 cells must reproduce bit-for-bit (seeded)."""

    def test_reproduce_post_A004_cell(self):
        d = os.path.join(ROOT, "results", "phase0")
        if not os.path.isdir(os.path.join(d, "cells")):
            self.skipTest("results/phase0 not present")
        r = P.verify("K7", 7, 1, d, "cluster", 100)
        self.assertTrue(r["identical"])

    def test_reproduce_pre_A004_cell(self):
        d = os.path.join(ROOT, "results", "phase0_pre_A004")
        if not os.path.isdir(os.path.join(d, "cells")):
            self.skipTest("results/phase0_pre_A004 not present")
        r = P.verify("K7", 7, 1, d, "row", 100)
        self.assertTrue(r["identical"])


class TestConfig(unittest.TestCase):
    def test_yaml_loads_and_deltas_add_up(self):
        with open(os.path.join(ROOT, "configs", "ctd_config_v2.0.yaml"), encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        c = cfg["certification"]
        self.assertAlmostEqual(c["delta_s"] + c["delta_m"] + c["delta_eps"], c["delta"], places=9)
        self.assertFalse(cfg["meta"]["eval_pool_opened"])


class TestNearDuplicates(unittest.TestCase):
    def test_groups(self):
        from p01_check_data import near_duplicate_groups
        texts = ["i lost my card yesterday", "i lost my card yesterday!", "what is the exchange rate today",
                 "why was i charged twice for one payment", "why was i charged twice for one payment?"]
        labels, sizes = near_duplicate_groups(texts, threshold=0.95)
        self.assertEqual(labels[0], labels[1])
        self.assertEqual(labels[3], labels[4])
        self.assertNotEqual(labels[0], labels[2])
        self.assertNotEqual(labels[0], labels[3])


if __name__ == "__main__":
    unittest.main()
