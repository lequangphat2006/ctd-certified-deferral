"""Tests for the real-data pipeline (splits, leak detection, loaders, eps threshold probe, Eval-pool guard).
No internet and no GPU needed. Run from the repo root:  python -m unittest discover -s tests -v"""
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np  # noqa: E402

from ctd import phase0 as P  # noqa: E402
from ctd import realdata as R  # noqa: E402

GE28 = ["admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion", "curiosity", "desire",
        "disappointment", "disapproval", "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief", "joy",
        "love", "nervousness", "optimism", "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral"]


def synthetic_universe(n_src=9000, n_tgt=4590, n_classes=7, seed=0, dup_pairs=0):
    rng = np.random.default_rng(seed)
    ids = [f"ge_train_{i}" for i in range(n_src)] + [f"ge_test_{i}" for i in range(n_tgt)]
    origin = ["train"] * n_src + ["test"] * n_tgt
    y = rng.integers(0, n_classes, len(ids))
    groups = np.arange(len(ids))
    # dup_pairs: make source example i and target example j share a group (a cross-boundary near-duplicate)
    for k in range(dup_pairs):
        groups[n_src + k] = groups[k]
    return ids, origin, y, groups


class TestEkman(unittest.TestCase):
    def test_all_28_labels_mapped_and_high_risk_order(self):
        self.assertEqual(sorted(R.GE28_TO_EKMAN), sorted(GE28))
        self.assertEqual(set(R.GE28_TO_EKMAN.values()), set(R.EKMAN_ORDER))
        self.assertEqual(R.EKMAN_ORDER[:4], ["anger", "disgust", "fear", "sadness"])    # H = classes 0..3
        self.assertEqual(list(R.high_risk_indices("goemotions", R.EKMAN_ORDER)), [0, 1, 2, 3])

    def test_banking_high_risk_by_name_not_by_position(self):
        names = sorted(R.BANKING77_H + [f"other_{i}" for i in range(69)])
        H = R.high_risk_indices("banking77", names)
        self.assertEqual(sorted(names[i] for i in H), sorted(R.BANKING77_H))
        with self.assertRaises(RuntimeError):
            R.high_risk_indices("banking77", ["a", "b"])

    def test_kmax(self):
        self.assertEqual(R.kmax_for(7), 3)
        self.assertEqual(R.kmax_for(77), 5)


class TestSplits(unittest.TestCase):
    def test_old_construction_is_detected_as_leak(self):
        """The retracted code: train_pool = items[7000:], test_pool = items[-3000:] of ONE list."""
        ids, origin, y, groups = synthetic_universe()
        meta = dict(origin=dict(zip(ids, origin)), group={i: g for i, g in zip(ids, groups.tolist())})
        train_pool, test_pool = ids[7000:], ids[-3000:]
        old = dict(D_w=ids[:2000], D_grid=ids[2000:4000], D_cert=ids[4000:7000], Train=train_pool[:-500],
                   Train_val=train_pool[-500:], U_pool=test_pool[:1000], Eval=test_pool[1000:], U_ext=[])
        errs = R.verify_splits(old, meta, "goemotions")
        self.assertTrue(any("LEAK" in e or "overlap" in e for e in errs), errs)

    def test_new_construction_is_clean(self):
        ids, origin, y, groups = synthetic_universe(dup_pairs=30)
        splits, meta = R.build_splits("goemotions", ids, None, y, origin, groups)
        self.assertEqual(R.verify_splits(splits, meta, "goemotions"), [])
        sizes = {k: len(v) for k, v in splits.items()}
        self.assertEqual((sizes["D_w"], sizes["D_grid"], sizes["D_cert"]), (2000, 2000, 3000))
        self.assertEqual((sizes["U_pool"], sizes["Eval"], sizes["U_ext"]), (1000, 2000, 1590))     # 4590 test rows
        self.assertTrue(all(i.startswith("ge_test_") for k in ("U_pool", "Eval", "U_ext") for i in splits[k]))
        self.assertTrue(all(i.startswith("ge_train_") for k in R.SOURCE_SETS for i in splits[k]))
        # 30 source examples were near-duplicates of test examples: they are removed, the test data stay whole
        self.assertEqual(len(meta["source_examples_dropped_for_crossing_groups"]), 30)
        self.assertEqual(sizes["Train_val"], round(0.08 * (9000 - 30 - 7000)))

    def test_groups_are_never_cut(self):
        ids, origin, y, groups = synthetic_universe()
        groups = np.arange(len(ids))
        groups[:4000] = np.arange(4000) // 2                # pairs of near-duplicates in the source block
        groups[9000:9000 + 3000] = 10 ** 6 + (np.arange(3000) // 2)   # pairs in the target block; the rest stay singletons
        splits, meta = R.build_splits("goemotions", ids, None, y, origin, groups)
        self.assertEqual(R.verify_splits(splits, meta, "goemotions"), [])
        where = {i: k for k, v in splits.items() for i in v}
        by_group = {}
        for i, k in where.items():
            by_group.setdefault(meta["group"][i], set()).add(k)
        self.assertTrue(all(len(s) == 1 for s in by_group.values()))

    def test_classes_are_stratified(self):
        ids, origin, y, groups = synthetic_universe()
        splits, meta = R.build_splits("goemotions", ids, None, y, origin, groups)
        for k in ("D_w", "D_grid", "D_cert", "U_pool", "Eval"):
            lab = np.array([meta["label"][i] for i in splits[k]])
            frac = np.bincount(lab, minlength=7) / len(lab)
            self.assertTrue(np.abs(frac - 1 / 7).max() < 0.04, (k, frac))

    def test_provenance_violation_detected(self):
        ids, origin, y, groups = synthetic_universe()
        splits, meta = R.build_splits("goemotions", ids, None, y, origin, groups)
        splits["D_w"][0] = splits["Eval"][0]
        errs = R.verify_splits(splits, meta, "goemotions")
        self.assertTrue(any("overlap" in e for e in errs))
        self.assertTrue(any("D_w" in e and "test" in e for e in errs))

    def test_too_small_pool_raises(self):
        ids, origin, y, groups = synthetic_universe(n_src=5000)
        with self.assertRaises(ValueError):
            R.build_splits("goemotions", ids, None, y, origin, groups)

    def test_deterministic(self):
        ids, origin, y, groups = synthetic_universe()
        a, _ = R.build_splits("goemotions", ids, None, y, origin, groups)
        b, _ = R.build_splits("goemotions", ids, None, y, origin, groups)
        self.assertEqual(a, b)


class TestPipelineOnSyntheticLogits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import p00_smoke_test as S
        cls.tmp = tempfile.TemporaryDirectory()
        cls.splits_root, cls.ldir = S.make_synthetic(cls.tmp.name, 1)
        cls.path = os.path.join(cls.ldir, "seed0.npz")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_loader_shapes_and_no_eval(self):
        D = R.load_seed_data(self.path, self.splits_root)
        self.assertEqual(D["K"], 7)
        self.assertEqual(len(D["y_dw"]), 2000)
        self.assertEqual(len(D["y_dgrid"]), 2000)
        self.assertEqual(len(D["y_dcert"]), 3000)
        self.assertEqual(len(D["y_tgt"]), 1000)
        self.assertFalse(any("eval" in k.lower() for k in D))                    # the Eval-pool is not in the loaded data
        self.assertTrue(0.8 < D["temp"] < 1.6)
        self.assertEqual(R.health_warnings(D), [])

    def test_pool_n_uses_extra_rows_and_refuses_resampling(self):
        D = R.load_seed_data(self.path, self.splits_root, pool_n=2000)
        self.assertEqual(len(D["y_tgt"]), 2000)
        self.assertEqual(len(set(D["ids_tgt"].tolist())), 2000)                   # distinct real rows
        with self.assertRaises(RuntimeError):
            R.load_seed_data(self.path, self.splits_root, pool_n=5000)

    def test_split_hash_mismatch_is_refused(self):
        import json
        meta_path = self.path[:-4] + ".meta.json"
        with open(meta_path, encoding="utf-8") as fh:
            meta = json.load(fh)
        old = dict(meta)
        meta["split_sha256"] = "0" * 64
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(meta, fh)
        try:
            with self.assertRaises(RuntimeError):
                R.load_seed_data(self.path, self.splits_root)
        finally:
            with open(meta_path, "w", encoding="utf-8") as fh:
                json.dump(old, fh)

    def test_scenario_is_deterministic_and_u_has_duplicates(self):
        D = R.load_seed_data(self.path, self.splits_root)
        a = R.make_scenario(D, 0.2, "random", 1000, 30)
        b = R.make_scenario(D, 0.2, "random", 1000, 30)
        self.assertEqual(a["eps_hat"], b["eps_hat"])
        self.assertTrue(np.array_equal(a["idxU"], b["idxU"]))
        self.assertLess(a["u_unique"], 1000)                                      # sampling with replacement (C-06)
        c = R.make_scenario(D, 0.2, "tail_boost", 1000, 30)
        self.assertNotEqual(a["eps_hat"], c["eps_hat"])                           # shape is part of the seed

    def test_eps_threshold_is_consistent_with_certification(self):
        import p07_feasibility as F7
        rows = F7.run_seed(self.path, self.splits_root, n_boot=40, tvds=(0.0,), shapes=("random",), costs=("C1", "C2"),
                           rules=F7.parse_rules(["gamma0.5", "mult2"]), quiet=True)
        self.assertEqual(len(rows), 4)
        checked = 0
        for r in rows:
            if r["status"] == "DROPPED":
                continue
            es = r["eps_star"]
            if r["status"] == "NC":
                self.assertLess(r["diag_margin"], 0.0)                              # NC <=> the first tested theta has margin < 0
                self.assertIn(r["diag_stage"], ("D_grid", "D_cert"))
            if es is None:
                self.assertEqual(r["status"], "NC")                                # even eps = 0 fails
                continue
            if r["status"] == "CERTIFIED":
                self.assertGreaterEqual(es + 0.0101, r["eps_hat"])
            else:
                self.assertLess(es - 0.0101, r["eps_hat"])
            checked += 1
        self.assertGreater(checked, 0)

    def test_oracle_trivial_flag_at_tvd0(self):
        import p07_feasibility as F7
        rows = F7.run_seed(self.path, self.splits_root, n_boot=20, tvds=(0.0, 0.2), shapes=("random",), costs=("C2",),
                           rules=F7.parse_rules(["gamma0.5"]), probe=False, quiet=True)
        self.assertTrue(all(r["oracle_trivial"] == (r["tvd"] == 0.0) for r in rows))
        d0 = R.load_seed_data(self.path, self.splits_root)
        sc = R.make_scenario(d0, 0.0, "random", 1000, 20)
        self.assertTrue(np.allclose(sc["w_true"], 1.0))


class TestEvalPoolGuard(unittest.TestCase):
    def test_phase2_refuses_without_freeze(self):
        import p08_freeze as FR
        if os.path.exists(FR.FREEZE):
            self.skipTest("a freeze exists in this checkout")
        self.assertTrue(FR.check())                                                # non-empty error list => Eval-pool stays closed

    def test_phase2_requires_flag(self):
        import subprocess
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "p2_baseline_comparison.py")], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--open-eval-pool", r.stdout + r.stderr)


class TestConfigConsistency(unittest.TestCase):
    def test_config_matches_code(self):
        import yaml
        with open(os.path.join(ROOT, "configs", "ctd_config_v2.0.yaml"), encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        ge = cfg["datasets"]["goemotions"]
        self.assertEqual(ge["split"]["d_w"], dict(R.SPECS["goemotions"]["source_sets"])["D_w"])
        self.assertEqual(ge["split"]["d_cert"], 3000)
        self.assertEqual(dict(R.SPECS["goemotions"]["target_sets"])["U_pool"], 1000)
        self.assertEqual(ge["k_max"] if "k_max" in ge else cfg["policy"]["grid"]["k_max"]["k7"], [2, 3, 4])
        self.assertIn(R.kmax_for(7), cfg["policy"]["grid"]["k_max"]["k7"])
        b = cfg["datasets"]["banking77"]["split"]
        self.assertEqual(b["train"] + b["train_val"] + b["d_w"] + b["d_grid"] + b["d_cert"], 10003)
        self.assertEqual(b["u_pool"] + b["eval_pool"], 3080)


if __name__ == "__main__":
    unittest.main()


def test_calibrate_eps_rule():
    import importlib.util, os
    sp = os.path.join(os.path.dirname(__file__), "..", "scripts", "p07c_calibrate_eps.py")
    spec = importlib.util.spec_from_file_location("p07c", sp)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    rows = [dict(tvd=0.2, shape="random", eps_raw=0.2, eps_true=0.1) for _ in range(50)]
    assert m.calibrate(rows)["m"] == 1.0 and m.calibrate(rows)["coverage_m1"] == 1.0
    rows = [dict(tvd=0.2, shape="random", eps_raw=0.1, eps_true=0.2) for _ in range(50)]
    r = m.calibrate(rows)
    assert abs(r["m"] - 2.0) < 1e-9 and r["coverage_after_m"] == 1.0


def test_freeze_refuses_incomplete_project():
    import importlib.util, os
    sp = os.path.join(os.path.dirname(__file__), "..", "scripts", "p08_freeze.py")
    spec = importlib.util.spec_from_file_location("p08", sp)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    miss = " ".join(m.checklist())
    assert "A-012" in miss and "LITERATURE_CHECK" in miss
