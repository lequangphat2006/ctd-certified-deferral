"""URL scorers (M03 side): strings -> class probabilities.  v4 (A-016 draft).

Responsibility: map URL strings to probabilities (n, 2), class order (benign, listed).  No guarantee levels, no thresholds, no target labels,
no dataset code (the caller passes plain strings).  Two small CPU scorers, so the guarantee layer is demonstrated to be model-agnostic:

  UrlCharLR   character n-gram TF-IDF + logistic regression
  UrlLexGBM   17 lexical features computed from the string itself + gradient boosting (HistGradientBoostingClassifier)
"""
import math
import re

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

_IP = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
_SCHEME = re.compile(r"^[a-z][a-z0-9+.\-]*://")


def _entropy(s):
    if not s:
        return 0.0
    cnt = {}
    for ch in s:
        cnt[ch] = cnt.get(ch, 0) + 1
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in cnt.values())


def lexical_features(urls):
    """(n, 17) float matrix computed from the URL string only (a leading scheme such as http:// is ignored; host = text before the first /)."""
    rows = []
    for u in urls:
        u = _SCHEME.sub("", str(u).lower())      # A-017: without this `http:` was read as the host and every host feature was wrong
        host, _, rest = u.partition("/")
        host = host.split(":")[0]
        path, _, query = rest.partition("?")
        letters = sum(c.isalpha() for c in u); digits = sum(c.isdigit() for c in u); n = max(len(u), 1)
        rows.append([len(u), len(host), host.count("."), max(host.count(".") - 1, 0), letters, digits, n - letters - digits,
                     u.count("-"), u.count("_"), u.count("/"), u.count("?"), u.count("="), u.count("&"), digits / n,
                     _entropy(u), len(path), len(query)])
    return np.asarray(rows, float)


class UrlCharLR:
    name = "char_lr"

    def __init__(self, C=4.0, ngram=(2, 5), min_df=3, max_features=300000, max_len=300, random_state=0):
        self.C, self.ngram, self.min_df, self.max_features, self.max_len, self.random_state = C, ngram, min_df, max_features, max_len, random_state

    def _prep(self, urls):
        return [str(u)[: self.max_len] for u in urls]

    def fit(self, urls, y):
        self.vec_ = TfidfVectorizer(analyzer="char", ngram_range=self.ngram, min_df=self.min_df, max_features=self.max_features, sublinear_tf=True)
        X = self.vec_.fit_transform(self._prep(urls))
        self.clf_ = LogisticRegression(C=self.C, max_iter=500, random_state=self.random_state).fit(X, np.asarray(y))
        return self

    def predict_proba(self, urls):
        return self.clf_.predict_proba(self.vec_.transform(self._prep(urls)))


class UrlLexGBM:
    name = "lex_gbm"

    def __init__(self, max_leaf_nodes=31, learning_rate=0.1, max_iter=200, random_state=0):
        self.max_leaf_nodes, self.learning_rate, self.max_iter, self.random_state = max_leaf_nodes, learning_rate, max_iter, random_state

    def fit(self, urls, y):
        self.clf_ = HistGradientBoostingClassifier(max_leaf_nodes=self.max_leaf_nodes, learning_rate=self.learning_rate, max_iter=self.max_iter,
                                                   random_state=self.random_state).fit(lexical_features(urls), np.asarray(y))
        return self

    def predict_proba(self, urls):
        return self.clf_.predict_proba(lexical_features(urls))


GRIDS = {"char_lr": [dict(C=c) for c in (1.0, 4.0, 16.0)], "lex_gbm": [dict(max_leaf_nodes=m) for m in (15, 31)]}
KINDS = {"char_lr": UrlCharLR, "lex_gbm": UrlLexGBM}


def logloss(P, y):
    return float(-np.mean(np.log(np.clip(P[np.arange(len(y)), np.asarray(y)], 1e-12, 1.0))))


def fit_selected(kind, urls_fit, y_fit, urls_sel, y_sel, random_state=0):
    """Fit every setting of GRIDS[kind] on the fit rows, keep the one with the lowest log-loss on the `sel` rows.  Returns (model, params)."""
    best = None
    for params in GRIDS[kind]:
        m = KINDS[kind](random_state=random_state, **params).fit(urls_fit, y_fit)
        ll = logloss(m.predict_proba(urls_sel), y_sel)
        if best is None or ll < best[0]:
            best = (ll, m, params)
    return best[1], dict(best[2], sel_logloss=best[0])
