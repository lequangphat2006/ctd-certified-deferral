"""M07 (CTD): certify thresholds on a labeled calibration ScoreSet, then decide on target rows.  v4 (A-016 draft, A-017 scope fix).

Responsibility: turn probabilities into Auto / Shortlist / Defer decisions with the two guarantees of `ctd.tiers`
(Tier S safety, Tier E efficiency) and the NOT-CERTIFIABLE (NC) state of the architecture draft.  No dataset names, no model code,
no file reading here: inputs are `ScoreSet` objects (see `ctd.contract`).

NC rule: if some class has too few calibration rows for the requested level, its threshold is infinite (the class is always in the
set), nothing can be certified for it, the status is NC and `decide` returns the fail-safe decision (every row deferred).
"""
import hashlib
import json

import numpy as np

from . import tiers as T
from .contract import CONTRACT_VERSION, ScoreSet

CERTIFIED, NC = "CERTIFIED", "NC"
# A-017: the word CERTIFIED was read as "the error target is met".  It only says the labelled calibration set is large enough for a finite
# threshold.  On PhishVN `dev` the module printed CERTIFIED while the realised listed auto-error was about 4x the target.
SCOPE = ("CERTIFIED = every class has enough labelled calibration rows for a finite threshold (status_meaning: enough_calibration_labels). "
         "It is NOT a check that the target rows are exchangeable with the calibration rows; under drift the realised auto-error can exceed beta. "
         "Run drift_report() and keep labelled recent rows for a re-check.")
ACTION_NAMES = {T.AUTO: "AUTO", T.SHORT: "SHORT", T.DEFER: "DEFER"}


def certify(cal: ScoreSet, beta, pac_delta=None):
    """Class-conditional (Mondrian) conformal thresholds.  beta: scalar or (K,).  pac_delta: optional calibration-conditional
    variant (Vovk 2012 style), delta shared equally between the classes."""
    cal.validate()
    K = cal.K
    beta = np.broadcast_to(np.asarray(beta, float), (K,)).copy()
    lab = cal.y >= 0
    P, y = cal.P[lab], cal.y[lab]
    q = T.mondrian_thresholds(P, y, beta) if pac_delta is None else T.mondrian_thresholds_pac(P, y, beta, pac_delta / K)
    n = np.bincount(y, minlength=K)
    classes = []
    for k in range(K):
        fin = bool(np.isfinite(q[k]))
        classes.append(dict(cls=str(cal.classes[k]), n_cal=int(n[k]), beta=float(beta[k]), q=float(q[k]) if fin else None,
                            status=CERTIFIED if fin else NC))
    status = CERTIFIED if all(c["status"] == CERTIFIED for c in classes) else NC
    body = json.dumps([[c["cls"], c["n_cal"], c["beta"], c["q"]] for c in classes], sort_keys=True)
    return dict(module_id="M07-CTD", version=CONTRACT_VERSION, status=status, status_meaning="enough_calibration_labels", scope=SCOPE,
                classes=classes, q=q, pac_delta=pac_delta,
                thresholds_sha256=hashlib.sha256(body.encode()).hexdigest(), calibration_meta=dict(cal.meta),
                statement="P(auto action wrong | true class k) <= beta_k for every certified class k, "
                          "for target rows exchangeable with the calibration rows within each class")


def decide(cert, P_target, kmax, c_short=0.1, c_defer=1.0, delta_e=0.05, fail_safe=True):
    """Actions for the rows of P_target (n,K) + Tier E bound of the workload.  c_short <= c_defer."""
    P_target = np.asarray(P_target, float)
    n, K = P_target.shape
    q = np.asarray(cert["q"], float)
    C = T.prediction_sets(P_target, q)
    act = T.actions(C, kmax)
    if cert["status"] != CERTIFIED and fail_safe:
        act = np.full(n, T.DEFER)
        ub, pt = float(c_defer), float(c_defer)
    else:
        ub, pt = T.tier_e_upper(P_target, q, kmax, delta_e, c_short, c_defer)
    return dict(action=act, sets=C, rate_auto=float((act == T.AUTO).mean()), rate_short=float((act == T.SHORT).mean()),
                rate_defer=float((act == T.DEFER).mean()), workload_point=pt, workload_ub=ub, delta_e=delta_e,
                status=cert["status"], status_scope=cert.get("scope", SCOPE), thresholds_sha256=cert["thresholds_sha256"])


def drift_report(cal, P_target, y_target=None, ks_warn=None):
    """Diagnostic only (no guarantee attached).  Two-sample KS between the calibration scores and the target scores.
    With y_target (offline evaluation) it is done per class on the score of the TRUE class, which is the quantity the guarantee is about.
    Without labels only the distribution of the largest probability can be compared, which also moves when the class prior moves: indicative.
    `ks_warn` (e.g. 0.2) is chosen by the caller; no default is imposed here because any default would be tuned on the same data."""
    from scipy.stats import ks_2samp
    cal.validate()
    P_target = np.asarray(P_target, float)
    rep = dict(unlabeled_maxprob_ks=float(ks_2samp(cal.P.max(1), P_target.max(1)).statistic), per_class=None, drift_warning=None)
    if y_target is not None:
        y_target = np.asarray(y_target)
        pc = {}
        for k in range(cal.K):
            a, b = cal.P[cal.y == k][:, k], P_target[y_target == k][:, k]
            if len(a) and len(b):
                r = ks_2samp(a, b)
                pc[str(cal.classes[k])] = dict(ks=float(r.statistic), pvalue=float(r.pvalue), n_cal=int(len(a)), n_target=int(len(b)),
                                               mean_p_true_cal=float(a.mean()), mean_p_true_target=float(b.mean()))
        rep["per_class"] = pc
        if ks_warn is not None:
            rep["drift_warning"] = bool(any(v["ks"] > ks_warn for v in pc.values()))
    elif ks_warn is not None:
        rep["drift_warning"] = bool(rep["unlabeled_maxprob_ks"] > ks_warn)
    return rep


def audit_record(cert, decision, data_version, model_version, extra=None):
    """Small JSON-able record for traceability (M18): what was certified, from what, with which model.  No row content."""
    rec = dict(module_id=cert["module_id"], version=cert["version"], status=cert["status"], status_meaning=cert.get("status_meaning"),
               thresholds_sha256=cert["thresholds_sha256"],
               classes=cert["classes"], data_version=data_version, model_version=model_version,
               rate_auto=decision["rate_auto"], rate_short=decision["rate_short"], rate_defer=decision["rate_defer"],
               workload_point=decision["workload_point"], workload_ub=decision["workload_ub"], delta_e=decision["delta_e"])
    if extra:
        rec.update(extra)
    return rec
