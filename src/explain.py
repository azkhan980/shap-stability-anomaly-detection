"""KernelSHAP and LIME wrappers.

Both explain the detector's anomaly score directly, so a positive attribution
means the feature pushed the record towards being flagged.
"""
from __future__ import annotations

import warnings

import numpy as np


def min_nsamples(d):
    """KernelSHAP solves a weighted regression with d unknowns, so it needs
    clearly more coalitions than features; below ~2d the solve is unreliable."""
    return 2 * d + 10


def shap_values(score_fn, X_explain, background, nsamples, seed):
    import shap
    nsamples = max(int(nsamples), min_nsamples(X_explain.shape[1]))
    np.random.seed(seed)  # KernelSHAP samples coalitions with numpy's global generator
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        explainer = shap.KernelExplainer(score_fn, background)
        phi = explainer.shap_values(X_explain, nsamples=nsamples, l1_reg=False, silent=True)
    return np.asarray(phi, dtype=float).reshape(len(X_explain), -1)


def lime_values(score_fn, X_explain, X_reference, feature_names, num_samples, seed):
    from lime.lime_tabular import LimeTabularExplainer
    explainer = LimeTabularExplainer(
        X_reference, mode="regression", feature_names=feature_names,
        discretize_continuous=False, sample_around_instance=True, random_state=seed)
    d = X_explain.shape[1]
    out = np.zeros((len(X_explain), d))
    for i, x in enumerate(X_explain):
        exp = explainer.explain_instance(x, score_fn, num_features=d, num_samples=num_samples)
        for j, w in list(exp.local_exp.values())[0]:
            out[i, j] = w
    return out


def background_sample(X_train, n, seed):
    rng = np.random.default_rng(seed)
    return X_train[rng.choice(len(X_train), size=min(n, len(X_train)), replace=False)]


def tree_shap_iforest(iforest_model, X_explain):
    """Exact TreeSHAP attributions for a fitted scikit-learn IsolationForest.

    TreeSHAP explains the forest's average path length, which falls as a
    record becomes more anomalous. The values are negated so that, as with
    KernelSHAP on the anomaly score, a positive attribution pushes the record
    towards being flagged. The units differ from KernelSHAP's (path length vs
    score), so only rankings and signs are compared between the two.
    """
    import shap
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sv = shap.TreeExplainer(iforest_model).shap_values(X_explain)
    return -np.asarray(sv, dtype=float).reshape(len(X_explain), -1)
