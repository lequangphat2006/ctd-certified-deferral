"""Tests of the v4 module layer: contract, m07 (guarantee layer), PhishVN adapter roles, scorers, final-rows guard.
Synthetic data only; no dataset needed."""
import os, sys, tempfile, unittest
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ctd.contract import ScoreSet, MODULE_CONTRACT, contract_json
from ctd import m07, tiers as T
from ctd.adapters import phishvn as A
from ctd.scorers import url_char as S


def synth_scores(n=4000, seed=0, shift=0.0):
    rng = np.random.RandomState(seed)
    y = rng.binomial(1, 0.3, n)
    s = np.where(y == 1, rng.normal(1.0 - shift, 1, n), rng.normal(-1.0, 1, n))
    p1 = 1 / (1 + np.exp(-2 * s))
    return ScoreSet(np.arange(n), np.c_[1 - p1, p1], y, ("benign", "listed"))


class TestContract(unittest.TestCase):
    def test_contract_fields(self):
        for k in ("module_id", "version", "supported_tasks", "required_inputs", "assumptions", "failure_modes"):
            self.assertIn(k, MODULE_CONTRACT)
        self.assertEqual(MODULE_CONTRACT["module_id"], "M07-CTD")
        self.assertTrue(contract_json().startswith("{"))

    def test_scoreset_validation(self):
        s = synth_scores(50); s.validate()
        bad = ScoreSet(s.ids, s.P * 2, s.y, s.classes)
        with self.assertRaises(ValueError): bad.validate()
        dup = ScoreSet(np.zeros(50, int), s.P, s.y, s.classes)
        with self.assertRaises(ValueError): dup.validate()

    def test_save_load_roundtrip(self):
        s = synth_scores(60)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "s.npz"); s.save(p); t = ScoreSet.load(p)
        np.testing.assert_allclose(t.P, s.P); self.assertEqual(tuple(t.classes), tuple(s.classes))


class TestM07(unittest.TestCase):
    def test_class_conditional_guarantee_iid(self):
        cal, tgt = synth_scores(4000, 1), synth_scores(20000, 2)
        beta = np.array([0.10, 0.05]); cert = m07.certify(cal, beta)
        self.assertEqual(cert["status"], "CERTIFIED")
        C = T.prediction_sets(tgt.P, np.asarray(cert["q"]))
        for k in (0, 1):
            self.assertGreaterEqual(C[tgt.y == k, k].mean(), 1 - beta[k] - 0.02)

    def test_nc_fail_safe_defers_everything(self):
        cal = synth_scores(4000, 3); keep = (cal.y == 0) | (np.arange(cal.n) % 400 == 0)
        c = m07.certify(cal.subset(keep), np.array([0.10, 0.001]))
        self.assertEqual(c["status"], "NC")
        d = m07.decide(c, synth_scores(300, 4).P, kmax=1)
        self.assertTrue((d["action"] == T.DEFER).all()); self.assertEqual(d["rate_defer"], 1.0)

    def test_thresholds_hash_deterministic(self):
        cal = synth_scores(2000, 5)
        self.assertEqual(m07.certify(cal, 0.1)["thresholds_sha256"], m07.certify(cal, 0.1)["thresholds_sha256"])


def synth_table(n_groups=400, seed=0):
    rng = np.random.RandomState(seed); rows = []
    for g in range(n_groups):
        sz = 60 if g % 40 == 0 else rng.randint(1, 4)
        split = "test" if g % 5 == 0 else "train"
        for j in range(sz):
            rows.append(dict(id="%d_%d" % (g, j), y=int(g % 3 == 0), official_split=split, reg="dom%d.com" % g))
    # two pool groups that also occur in the test, to be excluded
    rows += [dict(id="x%d" % i, y=0, official_split="train", reg="dom0.com") for i in range(3)]
    return pd.DataFrame(rows)


class TestRoles(unittest.TestCase):
    def setUp(self):
        self.df = synth_table()
        self.role = A.assign_roles(self.df, "fixed", "part-0")

    def test_no_group_in_two_roles(self):
        d = self.df.assign(role=self.role); g = d[d.role != "excluded"].groupby("reg")["role"].nunique()  # excluded rows are never used
        self.assertEqual(int((g > 1).sum()), 0)

    def test_test_rows_only_dev_or_final_pool_rows_never(self):
        t = self.df["official_split"] == "test"
        self.assertTrue(set(self.role[t]) <= {"dev", "final"})
        self.assertTrue(set(self.role[~t]) <= {"fit", "cal", "sel", "excluded"})

    def test_overlap_with_test_excluded(self):
        pool_overlap = (self.df.official_split == "train") & self.df.reg.isin(set(self.df[self.df.official_split == "test"].reg))
        self.assertTrue((self.role[pool_overlap] == "excluded").all())

    def test_deterministic_and_dev_final_fixed_across_part_salts(self):
        r2 = A.assign_roles(self.df, "fixed", "part-0"); self.assertTrue((self.role == r2).all())
        r3 = A.assign_roles(self.df, "fixed", "part-1"); t = self.df.official_split == "test"
        self.assertTrue((self.role[t] == r3[t]).all())
        self.assertFalse((self.role[~t] == r3[~t]).all())

    def test_interleave_counts(self):
        p = A.interleave({"fit": 60, "cal": 25, "sel": 15})
        self.assertEqual((len(p), p.count("fit"), p.count("cal"), p.count("sel")), (100, 60, 25, 15))


class TestMaskAndScorer(unittest.TestCase):
    def test_mask_tld_removes_tld_keeps_path(self):
        df = pd.DataFrame(dict(url_norm=["http://a.example.vn/x/y", "http://shop-vn.com"], host=["a.example.vn", "shop-vn.com"], tld=["vn", "com"]))
        out = A.mask_tld(df).tolist()
        self.assertEqual(out, ["http://a.example/x/y", "http://shop-vn"])

    def test_registrable(self):
        self.assertEqual(A.registrable("a.b.example.com"), "example.com")
        self.assertEqual(A.registrable("x.gov.vn"), "x.gov.vn")

    def test_scorer_probabilities(self):
        urls = ["http://paypal-login-%d.xyz/verify" % i for i in range(60)] + ["http://university%d.edu.vn" % i for i in range(60)]
        y = np.array([1] * 60 + [0] * 60)
        m, _ = S.fit_selected("char_lr", urls, y, urls, y, random_state=0)
        P = m.predict_proba(urls); self.assertEqual(P.shape, (120, 2)); self.assertTrue(np.allclose(P.sum(1), 1))


class TestFinalGuard(unittest.TestCase):
    def test_final_closed_without_permission(self):
        from ctd.experiments import phishvn as E
        with self.assertRaises(PermissionError):
            E.run_partition(pd.DataFrame(), pd.Series(dtype=object), 0, "char_lr", False, {}, target="final")


class TestA017Fixes(unittest.TestCase):
    """Regression tests for the defects found in the A-016 review (A-017)."""

    def test_tier_e_sample_is_in_random_order_and_bound_covers(self):
        """A-016 fed the betting bound [all benign, then all listed]; coverage of the true rate was 0.797.  The sample must be exchangeable in order."""
        from ctd.experiments import phishvn as E
        from ctd import lsppi as L
        idx0, idx1 = np.arange(2500), np.arange(2500, 2750)
        cost = np.zeros(2750); cost[:2500] = np.random.default_rng(5).random(2500) < 0.02; cost[2500:] = np.random.default_rng(6).random(250) < 0.60
        truth, pv = cost.mean(), 250 / 2750
        rng = np.random.default_rng(1); cover = {True: 0, False: 0}; N = 100
        for shuf in (True, False):
            for _ in range(N):
                ii = E.draw_unlabeled_sample(rng, idx0, idx1, 1000, pv, shuffle=shuf)
                cover[shuf] += L.wsr_upper(cost[ii][:, None], 0.05)[0] >= truth
        self.assertGreaterEqual(cover[True] / N, 0.93)           # shuffled: valid
        self.assertLess(cover[False] / N, 0.5)                    # the old order: invalid (documents the bug)
        ii = E.draw_unlabeled_sample(np.random.default_rng(3), idx0, idx1, 1000, 0.5)
        y = (ii >= 2500).astype(float)
        self.assertAlmostEqual(y[:200].mean(), y[-200:].mean(), delta=0.15)   # listed rows are spread over the whole sequence

    def test_strip_scheme_www(self):
        self.assertEqual(A.strip_scheme_www("http://www.a.vn/x"), "a.vn/x")
        self.assertEqual(A.strip_scheme_www("https://a.vn/x"), "a.vn/x")
        self.assertEqual(A.strip_scheme_www("a.vn/x"), "a.vn/x")
        self.assertEqual(A.strip_scheme_www("http://wwwx.vn"), "wwwx.vn")        # only a real `www.` label is removed

    def test_model_text_hides_the_scheme_that_leaks_the_label(self):
        df = pd.DataFrame(dict(url_norm=["http://a.example.vn/p", "https://b.com/q"], host=["a.example.vn", "b.com"], tld=["vn", "com"]))
        self.assertEqual(A.model_text(df, False, "none"), ["http://a.example.vn/p", "https://b.com/q"])
        self.assertEqual(A.model_text(df, False, "strip_scheme_www"), ["a.example.vn/p", "b.com/q"])
        self.assertEqual(A.model_text(df, True, "strip_scheme_www"), ["a.example/p", "b/q"])      # TLD mask runs on the raw string, then the scheme goes
        with self.assertRaises(ValueError): A.model_text(df, False, "nope")

    def test_lexical_features_read_the_host_not_the_scheme(self):
        a = S.lexical_features(["http://a.b.example.vn/x?y=1", "a.b.example.vn/x?y=1"])
        np.testing.assert_allclose(a[0], a[1])                    # the scheme changes nothing
        self.assertEqual(a[0, 1], 14.0)                           # len("a.b.example.vn"); A-016 gave len("http:")
        self.assertEqual(a[0, 2], 3.0)                            # dots in the host

    def test_clopper_pearson(self):
        from ctd.experiments import phishvn as E
        lo, hi = E.clopper_pearson(46, 245); self.assertAlmostEqual(lo, 0.141, places=3); self.assertAlmostEqual(hi, 0.242, places=3)
        self.assertEqual(E.clopper_pearson(0, 10)[0], 0.0); self.assertEqual(E.clopper_pearson(10, 10)[1], 1.0)

    def test_certified_status_carries_its_scope_and_drift_report_sees_a_shift(self):
        cal, same, moved = synth_scores(4000, 1), synth_scores(4000, 2), synth_scores(4000, 3, shift=1.5)
        cert = m07.certify(cal, np.array([0.10, 0.05]))
        self.assertEqual(cert["status"], "CERTIFIED"); self.assertEqual(cert["status_meaning"], "enough_calibration_labels")
        self.assertIn("NOT a check", cert["scope"])
        self.assertEqual(m07.decide(cert, same.P, 1)["status_scope"], cert["scope"])
        r0 = m07.drift_report(cal, same.P, same.y, ks_warn=0.2); r1 = m07.drift_report(cal, moved.P, moved.y, ks_warn=0.2)
        self.assertFalse(r0["drift_warning"]); self.assertTrue(r1["drift_warning"])
        self.assertGreater(r1["per_class"]["listed"]["ks"], r0["per_class"]["listed"]["ks"] + 0.2)
        self.assertIsNone(m07.drift_report(cal, moved.P)["drift_warning"])      # no threshold given: no verdict

    def test_temporal_control_never_touches_dev_or_final(self):
        from ctd.experiments import phishvn as E
        rng = np.random.RandomState(0); rows = []
        for i in range(1500):
            y = int(rng.rand() < 0.3); role = ["fit", "cal", "sel", "dev", "final"][i % 5]
            rows.append(dict(id=str(i), y=y, reg="d%d.com" % i, tier=("gold" if i % 3 else "silver"), year=(2019 + i % 5) if y else np.nan, role=role,
                             url_norm=("http://pay-%d-login.xyz/verify" % i) if y else ("http://shop%d.vn/page" % i), host="x", tld="xyz"))
        d = pd.DataFrame(rows)
        cfg = dict(data=dict(input_normalization="strip_scheme_www"), primary=dict(beta_listed=0.1, beta_benign=0.1))
        out = E.run_temporal_control(d.drop(columns="role"), d["role"], 0, "char_lr", False, cfg, cutoff=2021, later=2022)
        self.assertTrue(len(out) > 0); self.assertTrue(all(r["period"].startswith(("same_period", "later_")) for r in out))
        d2 = d.copy(); d2.loc[d2.role.isin(["dev", "final"]), "url_norm"] = "http://SENTINEL.invalid"      # changing dev/final rows must not change the result
        out2 = E.run_temporal_control(d2.drop(columns="role"), d2["role"], 0, "char_lr", False, cfg, cutoff=2021, later=2022)
        self.assertEqual([r["auto_err_listed"] for r in out], [r["auto_err_listed"] for r in out2])


if __name__ == "__main__":
    unittest.main()
