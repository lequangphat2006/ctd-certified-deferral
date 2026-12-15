"""PhishVN experiment: orchestrates adapter -> scorer -> M07 for ONE partition seed.  v4 (A-016 draft, corrected by A-017).

Responsibility: wiring and metrics only.  Reads no files itself (the caller passes the table from `ctd.adapters.phishvn`), decides nothing
about the protocol (all choices come from the config dict), and never opens the `final` rows unless the caller sets `allow_final=True`
(only scripts/p14_phishvn_final.py does, after a valid freeze).

Reported per (partition seed, scorer, tld-mask, beta_listed, beta_benign, target prior, method):
  cov_*, auto_err_*, defer_*   class-conditional rates measured on the target rows (labels used OFFLINE only to measure)
  defer, auto, uncond_auto_err, selective_risk   weighted with the target prior (descriptive; no guarantee attached to these)
  Tier E: (1-delta) upper bound of the deferral rate from an unlabeled sample of size u_size, and whether it covered the true rate.
Methods: mondrian (Tier S), marginal (split conformal at beta_listed), softmax (empirical threshold on the calibration rows), always_auto.
"""
import numpy as np
from scipy.stats import ks_2samp

from .. import m07
from .. import tiers as T
from ..adapters import phishvn as A
from ..contract import ScoreSet
from ..scorers import url_char as S

K = 2
LISTED = 1


def _norm(cfg):
    """Input normalisation named by the config (`data.input_normalization`).  Missing key = `none` = the A-016 behaviour."""
    return (cfg.get("data") or {}).get("input_normalization", "none")


def _inputs(df, mask, norm="none"):
    return A.model_text(df, mask, norm)


def score_rows(model, df, mask, role_name, norm="none"):
    return ScoreSet(df["id"].values, model.predict_proba(_inputs(df, mask, norm)), df["y"].values, A.CLASSES,
                    np.array([role_name] * len(df)), df["reg"].values).validate()


def draw_unlabeled_sample(rng, idx0, idx1, u_size, prior, shuffle=True):
    """Row indices of ONE unlabeled target sample of size u_size with class mix ~ Binomial(prior), in a RANDOM order.
    The Tier E betting bound (`lsppi.wsr_upper`) is sequential: it is valid only when the processing order is exchangeable.  A-016 built the
    sample as [all benign, then all listed] and fed it in that order; the bound then saw a long run of zeros followed by a run of ones, and
    coverage of the true deferral rate was 0.797 instead of >= 0.95.  Shuffling fixes it (A-017)."""
    n1 = rng.binomial(u_size, prior)
    ii = np.concatenate([rng.choice(idx0, u_size - n1), rng.choice(idx1, n1)])
    if shuffle:                      # shuffle=False exists ONLY to reproduce the A-016 number in scripts/p15 (audit ablation); never use it elsewhere
        rng.shuffle(ii)
    return ii


def clopper_pearson(k, n, alpha=0.05):
    """Exact two-sided interval of a binomial proportion k/n (NaN if n == 0)."""
    from scipy.stats import beta as _B
    if n <= 0:
        return float("nan"), float("nan")
    lo = 0.0 if k <= 0 else float(_B.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k >= n else float(_B.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def soft_threshold(P_cal, y_cal, beta):
    """smallest t such that, with 'auto iff max p >= t', the empirical auto-error of every class k on the calibration rows is <= beta_k."""
    conf, pred = P_cal.max(1), P_cal.argmax(1)
    for t in np.unique(np.round(conf, 4)):
        auto = conf >= t
        if all((((auto & (pred != k))[y_cal == k]).mean() <= beta[k]) for k in range(K) if (y_cal == k).any()):
            return float(t)
    return 1.01


def _rates_from_auto(auto, pred, y):
    r = dict(cov=np.full(K, np.nan), auto_err=np.full(K, np.nan), auto=np.full(K, np.nan), defer=np.full(K, np.nan))
    for k in range(K):
        m = y == k
        if m.any():
            r["auto_err"][k] = (auto & (pred != k))[m].mean(); r["auto"][k] = auto[m].mean(); r["defer"][k] = (~auto)[m].mean()
    return r


def method_rates(name, P_cal, y_cal, P_t, y_t, beta_vec, beta_h):
    if name == "mondrian":
        q = T.mondrian_thresholds(P_cal, y_cal, beta_vec)
        r = T.class_rates(P_t, y_t, q, 1, K)
    elif name == "marginal":
        q = T.marginal_threshold(P_cal, y_cal, beta_h)
        r = T.class_rates(P_t, y_t, q, 1, K)
    elif name == "softmax":
        q = soft_threshold(P_cal, y_cal, beta_vec)
        r = _rates_from_auto(P_t.max(1) >= q, P_t.argmax(1), y_t)
    elif name == "always_auto":
        q = None
        r = _rates_from_auto(np.ones(len(y_t), bool), P_t.argmax(1), y_t)
    else:
        raise ValueError(name)
    return q, r


def weighted(r, prior_listed):
    w = np.array([1.0 - prior_listed, prior_listed])
    f = lambda v: float(np.nansum(w * np.nan_to_num(v)))
    auto, err = f(r["auto"]), f(r["auto_err"])
    return dict(defer=f(r["defer"]), auto=auto, uncond_auto_err=err, selective_risk=(err / auto) if auto > 0 else float("nan"))


def run_partition(df, role, seed, kind, mask, cfg, target="dev", allow_final=False, bronze=None, u_shuffle=True):
    """One partition seed x scorer x tld-mask.  Returns (rows, strata, diag).  `df`: table of the adapter, `role`: Series aligned with df."""
    if target == "final" and not allow_final:
        raise PermissionError("the final rows are closed: only scripts/p14_phishvn_final.py may open them, after a valid freeze (A-016)")
    d = df.assign(role=role.values)
    if target != "final":
        d = d[d["role"] != "final"]
    fit, sel, cal, tgt = (d[d["role"] == r] for r in ("fit", "sel", "cal", target))
    norm = _norm(cfg)
    model, params = S.fit_selected(kind, _inputs(fit, mask, norm), fit["y"].values, _inputs(sel, mask, norm), sel["y"].values, random_state=seed)
    cal_s, tgt_s = score_rows(model, cal, mask, "cal", norm), score_rows(model, tgt, mask, target, norm)
    G, Gc = cfg["guarantees"], cfg["priors"]
    nat = float(tgt["y"].mean())
    priors = [("natural", nat)] + [("p%g" % p, float(p)) for p in Gc["grid"]]
    rows, tag = [], dict(seed=seed, scorer=kind, mask_tld=bool(mask), target=target)
    idx0, idx1 = np.where(tgt_s.y == 0)[0], np.where(tgt_s.y == 1)[0]
    for bh in G["beta_listed"]:
        for bb in G["beta_benign"]:
            beta_vec = np.array([bb, bh])
            cert = m07.certify(cal_s, beta_vec)
            for meth in ("mondrian", "marginal", "softmax", "always_auto"):
                q, r = method_rates(meth, cal_s.P, cal_s.y, tgt_s.P, tgt_s.y, beta_vec, bh)
                for pname, pv in priors:
                    row = dict(tag, beta_listed=bh, beta_benign=bb, prior=pname, prior_listed=pv, method=meth, status=cert["status"],
                               cov_listed=float(r["cov"][1]), cov_benign=float(r["cov"][0]),
                               auto_err_listed=float(r["auto_err"][1]), auto_err_benign=float(r["auto_err"][0]),
                               defer_listed=float(r["defer"][1]), defer_benign=float(r["defer"][0]), **weighted(r, pv))
                    if meth == "mondrian":
                        rng = np.random.default_rng([seed, int(round(pv * 1000)), int(round(bh * 1000)), int(round(bb * 1000)), 7])
                        cover, ubs = 0, []
                        for _ in range(Gc["u_draws"]):
                            ii = draw_unlabeled_sample(rng, idx0, idx1, Gc["u_size"], pv, shuffle=u_shuffle)
                            dec = m07.decide(cert, tgt_s.P[ii], 1, G["c_short"], G["c_defer"], G["delta_e"], fail_safe=False)
                            ubs.append(dec["workload_ub"]); cover += dec["workload_ub"] >= row["defer"] * G["c_defer"]
                        row.update(tierE_cover=cover / Gc["u_draws"], tierE_ub=float(np.mean(ubs)), tierE_truth=row["defer"] * G["c_defer"])
                    rows.append(row)
    # strata (primary beta pair only)
    pb = cfg["primary"]; beta_vec = np.array([pb["beta_benign"], pb["beta_listed"]])
    cert = m07.certify(cal_s, beta_vec); C = T.prediction_sets(tgt_s.P, cert["q"]); act = T.actions(C, 1)
    cov = C[np.arange(len(tgt_s.y)), tgt_s.y]; auto = act == T.AUTO
    strata = []
    for src, g in tgt.assign(i=np.arange(len(tgt))).query("y == 0").groupby("source"):
        i = g["i"].values; strata.append(dict(tag, stratum="benign:" + src, n=int(len(i)), auto_err=float((auto[i] & ~cov[i]).mean()), defer=float((~auto[i]).mean())))
    for (yy, tr), g in tgt.assign(i=np.arange(len(tgt))).groupby(["y", "tier"]):      # A-017: label quality (gold = verified, silver = in process) is a stratum
        i = g["i"].values; strata.append(dict(tag, stratum="%s:tier=%s" % ("listed" if yy == 1 else "benign", tr), n=int(len(i)),
                                            auto_err=float((auto[i] & ~cov[i]).mean()), defer=float((~auto[i]).mean())))
    for yr, g in tgt.assign(i=np.arange(len(tgt))).query("y == 1").groupby("year", dropna=False):
        i = g["i"].values; strata.append(dict(tag, stratum="listed:year=%s" % (int(yr) if yr == yr else "undated"), n=int(len(i)),
                                            auto_err=float((auto[i] & ~cov[i]).mean()), defer=float((~auto[i]).mean())))
    sil = lambda g: float((g["tier"] == "silver").mean()) if len(g) else float("nan")
    diag = dict(tag, input_normalization=norm, silver_share_cal_listed=sil(cal[cal["y"] == 1]), silver_share_target_listed=sil(tgt[tgt["y"] == 1]), params=params, n_fit=int(len(fit)), n_cal=int(len(cal)), n_sel=int(len(sel)), n_target=int(len(tgt)),
                n_cal_listed=int((cal_s.y == 1).sum()), n_target_listed=int(len(idx1)), accuracy_target=float((tgt_s.P.argmax(1) == tgt_s.y).mean()),
                ks_benign=float(ks_2samp(cal_s.P[cal_s.y == 0, 1], tgt_s.P[idx0, 1]).statistic),
                ks_listed=float(ks_2samp(cal_s.P[cal_s.y == 1, 1], tgt_s.P[idx1, 1]).statistic),
                mean_p_listed_cal=float(cal_s.P[cal_s.y == 1, 1].mean()), mean_p_listed_target=float(tgt_s.P[idx1, 1].mean()))
    if bronze is not None and len(bronze):
        b_s = score_rows(model, bronze, mask, "bronze", norm)
        diag["bronze_n"] = int(len(bronze))
        for bh in G["beta_listed"]:
            beta_vec = np.array([pb["beta_benign"], bh])
            for meth in ("mondrian", "marginal", "softmax"):
                q, r = method_rates(meth, cal_s.P, cal_s.y, b_s.P, b_s.y, beta_vec, bh)
                strata.append(dict(tag, stratum="bronze:%s" % meth, beta_listed=bh, n=int(len(bronze)), cov_listed=float(r["cov"][1]),
                                   auto_err=float(r["auto_err"][1]), defer=float(r["defer"][1])))
    return rows, strata, diag


def run_temporal_control(df, role, seed, kind, mask, cfg, cutoff=2021, later=2022):
    """A-017 diagnostic: temporal drift measured INSIDE the official train+val (never touches `dev` / `final`), so it is not confounded with
    the larger silver share of the official test.  The scorer and the thresholds see only `listed` rows with year <= cutoff (benign rows are
    mostly undated and are kept).  Targets: (same) the `sel` rows of the same period; (later) `listed` rows of year `later` taken from the pool
    whose registrable domain does not occur in any row used above.  Reports the listed auto-error at the primary beta pair, overall and by tier."""
    d = df.assign(role=role.values)
    d = d[d["role"].isin(("fit", "sel", "cal"))]
    keep = (d["y"] == 0) | (d["year"] <= cutoff)
    use = d[keep]
    fit, sel, cal = (use[use["role"] == r] for r in ("fit", "sel", "cal"))
    norm = _norm(cfg); pb = cfg["primary"]
    model, params = S.fit_selected(kind, _inputs(fit, mask, norm), fit["y"].values, _inputs(sel, mask, norm), sel["y"].values, random_state=seed)
    cal_s = score_rows(model, cal, mask, "cal", norm)
    cert = m07.certify(cal_s, np.array([pb["beta_benign"], pb["beta_listed"]]))
    used_groups = set(use["reg"])
    lat = d[(d["y"] == 1) & (d["year"] == later) & (~d["reg"].isin(used_groups))]
    same = sel[sel["y"] == 1]
    out = []
    for period, g in (("same_period_cutoff%d" % cutoff, same), ("later_%d" % later, lat)):
        if not len(g):
            continue
        s_ = score_rows(model, g, mask, "target", norm)
        C = T.prediction_sets(s_.P, cert["q"]); auto = T.actions(C, 1) == T.AUTO; cov = C[np.arange(len(g)), g["y"].values]
        err = auto & ~cov
        for tr in ("all", "gold", "silver"):
            m = np.ones(len(g), bool) if tr == "all" else (g["tier"] == tr).values
            if not m.any():
                continue
            lo, hi = clopper_pearson(int(err[m].sum()), int(m.sum()))
            out.append(dict(seed=seed, scorer=kind, mask_tld=bool(mask), period=period, tier=tr, n=int(m.sum()), auto_err_listed=float(err[m].mean()),
                            ci_lo=lo, ci_hi=hi, defer_listed=float((~auto[m]).mean()), cov_listed=float(cov[m].mean()), n_cal_listed=int((cal_s.y == 1).sum()),
                            beta_listed=pb["beta_listed"], status=cert["status"]))
    return out

