"""Five unsupervised anomaly detectors behind one interface.

Every detector exposes fit(X) and score(X), where a higher score means more
anomalous. score() is row-independent (a record's score never depends on the
other records in the batch), which KernelSHAP and LIME both need.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import skew
from sklearn.ensemble import IsolationForest
from sklearn.exceptions import ConvergenceWarning
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import OneClassSVM

DETECTOR_NAMES = {
    "iforest": "Isolation Forest",
    "lof": "LOF",
    "ocsvm": "One-Class SVM",
    "autoencoder": "Autoencoder",
    "ecod": "ECOD",
}


def _subsample(X, n, seed):
    if len(X) <= n:
        return X
    return X[np.random.default_rng(seed).choice(len(X), n, replace=False)]


class Detector:
    name = "base"
    deterministic = False   # True when the fitted model does not depend on the seed

    def __init__(self, seed: int, params: dict):
        self.seed, self.params = seed, params

    def fit(self, X):
        raise NotImplementedError

    def score(self, X):
        raise NotImplementedError


class IForest(Detector):
    name = "iforest"

    def fit(self, X):
        self.m = IsolationForest(n_estimators=self.params.get("iforest_n_estimators", 100),
                                 random_state=self.seed, n_jobs=1).fit(X)
        return self

    def score(self, X):
        return -self.m.score_samples(X)


class LOF(Detector):
    name = "lof"

    def fit(self, X):
        Xs = _subsample(X, self.params.get("lof_max_train", 5000), self.seed)
        self.m = LocalOutlierFactor(n_neighbors=self.params.get("lof_n_neighbors", 20),
                                    novelty=True, n_jobs=1).fit(Xs)
        return self

    def score(self, X):
        return -self.m.score_samples(X)


class OCSVM(Detector):
    name = "ocsvm"

    def fit(self, X):
        Xs = _subsample(X, self.params.get("ocsvm_max_train", 3000), self.seed)
        self.m = OneClassSVM(nu=self.params.get("ocsvm_nu", 0.05), gamma="scale").fit(Xs)
        return self

    def score(self, X):
        return -self.m.decision_function(X)


class Autoencoder(Detector):
    """A symmetric multilayer perceptron trained to reconstruct normal records.
    The anomaly score is the mean squared reconstruction error."""
    name = "autoencoder"

    def fit(self, X):
        d = X.shape[1]
        h1, h2 = max(8, d // 2), max(4, d // 4)
        self.m = MLPRegressor(hidden_layer_sizes=(h1, h2, h1), activation="relu",
                              max_iter=self.params.get("ae_max_iter", 200), early_stopping=True,
                              random_state=self.seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.m.fit(X, X)
        return self

    def score(self, X):
        return np.mean((self.m.predict(X) - X) ** 2, axis=1)


class ECOD(Detector):
    """ECOD (Li et al., 2022) with the empirical CDFs fitted on training data only.

    The PyOD version recomputes the CDFs on every scored batch, which makes a
    record's score depend on its batch and breaks KernelSHAP; fitting on the
    training data keeps the method's logic and makes scoring row-independent.
    """
    name = "ecod"
    deterministic = True

    def fit(self, X):
        self.sorted = np.sort(X, axis=0)
        self.n = len(X)
        self.skew_sign = np.sign(skew(X, axis=0))
        return self

    def score(self, X):
        n = self.n
        left = np.empty_like(X, dtype=float)
        right = np.empty_like(X, dtype=float)
        for j in range(X.shape[1]):
            col = self.sorted[:, j]
            left[:, j] = (np.searchsorted(col, X[:, j], side="right") + 1) / (n + 2)
            right[:, j] = (n - np.searchsorted(col, X[:, j], side="left") + 1) / (n + 2)
        ol, orr = -np.log(left), -np.log(right)
        oa = np.where(self.skew_sign < 0, ol, orr)
        return np.maximum.reduce([ol.sum(1), orr.sum(1), oa.sum(1)])


_REGISTRY = {c.name: c for c in (IForest, LOF, OCSVM, Autoencoder, ECOD)}


def make_detector(name: str, seed: int, params: dict) -> Detector:
    return _REGISTRY[name](seed, params)
