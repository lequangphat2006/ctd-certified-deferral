"""Module contract of M07 (CTD) and the score-set data contract.  v4 (A-016 draft).

Responsibility of this file: define the ONLY interface between a scorer (any model that turns an input into class probabilities,
e.g. a URL classifier = a threat-detection module M03) and the guarantee layer (M07 = `ctd.m07`).

  * a scorer never sees guarantee levels, thresholds or target labels;
  * M07 never sees raw text / URLs, only a `ScoreSet` (ids, probabilities, optional labels, role, group);
  * dataset-specific code lives in `ctd.adapters`, model-specific code in `ctd.scorers`.

`MODULE_CONTRACT` follows section 4.3 of the architecture draft (module_id, version, supported_tasks, required_inputs, allowed_data,
output_schema, confidence/uncertainty, evidence_refs, execution_cost, latency, permissions, failure_modes).
"""
import json
from dataclasses import dataclass, field

import numpy as np

CONTRACT_VERSION = "4.1-draft"

MODULE_CONTRACT = {
    "module_id": "M07-CTD",
    "version": CONTRACT_VERSION,
    "supported_tasks": [
        "certified Auto/Shortlist/Defer decision for a K-class classifier",
        "class-conditional miss-rate guarantee for automatic actions (Tier S)",
        "upper confidence bound on the deferral workload from an unlabeled sample (Tier E)",
    ],
    "required_inputs": {
        "calibration": "ScoreSet with labels: class probabilities + y from the SOURCE distribution, disjoint from the scorer's training rows",
        "target": "ScoreSet without labels needed: class probabilities of the rows to decide on",
        "levels": "beta_k per class (maximum tolerated miss rate of an automatic action when the true class is k); delta for Tier E",
        "policy": "kmax (largest shortlist), costs c_short <= c_defer",
    },
    "allowed_data": "probabilities, ids, roles, group ids; no raw text, no URLs, no personal data",
    "output_schema": {
        "certificate": "per-class thresholds, n_cal, status CERTIFIED | NC, sha256 of the thresholds",
        "decision": "per row: action AUTO | SHORT | DEFER and the prediction set",
        "tier_e": "point estimate and (1-delta) upper confidence bound of the target workload",
        "status": "CERTIFIED or NC (not certifiable); NC => fail-safe: every row is deferred.  CERTIFIED only means enough labelled calibration rows (A-017); it is not a drift check",
        "drift_report": "m07.drift_report(): two-sample KS of calibration vs target scores per class (needs target labels) or of max-probability (unlabeled, indicative); diagnostic, no guarantee",
    },
    "confidence": "Tier S: P(y in C(x) | y=k) >= 1-beta_k, hence P(auto wrong | y=k) <= beta_k; Tier E: workload UCB with level 1-delta",
    "assumptions": [
        "calibration rows and target rows of class k are exchangeable (holds under label shift; NOT under drift in P(x|y=k): then measure the gap)",
        "labels of the calibration set are the labels the guarantee is stated for (observed labels, not an unknown truth)",
        "scorer trained on rows disjoint from the calibration rows",
    ],
    "evidence_refs": ["docs/CTD_V3_METHOD.md sections 6-7", "docs/PHISHVN_PROTOCOL.md", "AMENDMENTS.md A-015, A-016, A-017"],
    "execution_cost": "O(n log n) sorting, negligible next to the scorer",
    "latency": "milliseconds for 10^5 rows on one CPU core",
    "permissions": "read-only on scores; no network; no file writes except the caller's audit record",
    "failure_modes": [
        "class with too few calibration rows for the requested level: threshold infinite => status NC",
        "drift in P(x|y) between calibration and target: guarantee not covered; status stays CERTIFIED (A-017: measured on PhishVN dev, listed auto-error 0.19-0.22 vs target 0.05)",
        "calibration and target rows that differ in label quality (gold = verified, silver = in process) look like drift and are not separable by the scorer",
        "adaptive adversary: out of scope (architecture draft section 9)",
        "label noise in calibration rows: the guarantee refers to the observed labels",
    ],
}


def contract_json():
    return json.dumps(MODULE_CONTRACT, indent=2, sort_keys=True, ensure_ascii=False)


@dataclass
class ScoreSet:
    """Rows scored by one model.  `P` (n,K) class probabilities, `y` (n,) int labels or -1 if unknown."""
    ids: np.ndarray
    P: np.ndarray
    y: np.ndarray
    classes: tuple
    role: np.ndarray = None
    group: np.ndarray = None
    meta: dict = field(default_factory=dict)

    @property
    def n(self):
        return len(self.ids)

    @property
    def K(self):
        return len(self.classes)

    def validate(self, tol=1e-6):
        n, K = self.P.shape
        if len(self.classes) != K:
            raise ValueError("classes does not match the number of probability columns")
        for name in ("ids", "y", "role", "group"):
            v = getattr(self, name)
            if v is not None and len(v) != n:
                raise ValueError("%s has length %d, expected %d" % (name, len(v), n))
        if not np.all(np.isfinite(self.P)) or (self.P < -tol).any() or (self.P > 1 + tol).any():
            raise ValueError("P must be finite and inside [0,1]")
        if not np.allclose(self.P.sum(1), 1.0, atol=1e-4):
            raise ValueError("rows of P must sum to 1")
        if len(set(map(str, self.ids))) != n:
            raise ValueError("ids must be unique")
        if self.y is not None and ((self.y < -1) | (self.y >= K)).any():
            raise ValueError("labels must be in {-1,0,..,K-1}")
        return self

    def subset(self, mask):
        m = np.asarray(mask)
        pick = lambda a: None if a is None else a[m]
        return ScoreSet(self.ids[m], self.P[m], self.y[m], self.classes, pick(self.role), pick(self.group), dict(self.meta))

    def save(self, path):
        np.savez_compressed(path, ids=self.ids.astype(str), P=self.P, y=self.y, classes=np.array(self.classes, dtype=str),
                            role=np.array([] if self.role is None else self.role, dtype=str),
                            group=np.array([] if self.group is None else self.group, dtype=str),
                            meta=np.array(json.dumps(self.meta, sort_keys=True)))

    @staticmethod
    def load(path):
        z = np.load(path, allow_pickle=False)
        role = z["role"] if len(z["role"]) else None
        group = z["group"] if len(z["group"]) else None
        return ScoreSet(z["ids"], z["P"], z["y"], tuple(str(c) for c in z["classes"]), role, group, json.loads(str(z["meta"]))).validate()
