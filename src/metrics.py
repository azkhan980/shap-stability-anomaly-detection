"""Detection and explanation-quality metrics."""
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score


# ---------------- detection ----------------
def detection_scores(y, s):
    return {"roc_auc": float(roc_auc_score(y, s)), "pr_auc": float(average_precision_score(y, s))}


# ---------------- rankings ----------------
def global_importance(phi):
    """Mean absolute attribution per feature across the explained records."""
    return np.abs(phi).mean(axis=0)


def topk(v, k):
    return set(np.argsort(-np.asarray(v))[:k].tolist())


def jaccard(a, b):
    return len(a & b) / len(a | b) if (a or b) else 1.0


def _tau(a, b):
    t = kendalltau(a, b).statistic
    return 0.0 if np.isnan(t) else float(t)


# ---------------- stability across runs ----------------
def stability(phis, k):
    """phis: list of (n, d) attribution arrays from different runs on the same records.

    Returns group-level summaries and a per-run consistency score (each run's
    mean agreement with every other run), which is what the paired tests use.
    """
    R = len(phis)
    G = [global_importance(p) for p in phis]
    abs_phis = [np.abs(p) for p in phis]
    n = phis[0].shape[0]
    tau = np.full((R, R), np.nan)
    jac = np.full((R, R), np.nan)
    inst = np.full((R, R), np.nan)
    for a, b in combinations(range(R), 2):
        tau[a, b] = tau[b, a] = _tau(G[a], G[b])
        jac[a, b] = jac[b, a] = jaccard(topk(G[a], k), topk(G[b], k))
        inst[a, b] = inst[b, a] = np.mean([jaccard(topk(abs_phis[a][i], k), topk(abs_phis[b][i], k))
                                           for i in range(n)])
    off = ~np.eye(R, dtype=bool)
    summary = {
        "global_tau": float(np.nanmean(tau[off])) if R > 1 else np.nan,
        "global_jaccard_topk": float(np.nanmean(jac[off])) if R > 1 else np.nan,
        "instance_jaccard_topk": float(np.nanmean(inst[off])) if R > 1 else np.nan,
    }
    per_run = {
        "run_global_tau": np.nanmean(np.where(off, tau, np.nan), axis=1) if R > 1 else np.full(R, np.nan),
        "run_instance_jaccard": np.nanmean(np.where(off, inst, np.nan), axis=1) if R > 1 else np.full(R, np.nan),
    }
    return summary, per_run


# ---------------- noise ----------------
def noise_attribution(phi, noise_idx, k):
    """How much explanation weight lands on features known to be pure noise."""
    if len(noise_idx) == 0:
        return {"noise_mass": 0.0, "noise_in_topk_rate": 0.0, "noise_topk_share": 0.0}
    a = np.abs(phi)
    mass = a[:, noise_idx].sum(1) / np.maximum(a.sum(1), 1e-12)
    noise = set(noise_idx.tolist())
    in_top = [len(topk(row, k) & noise) for row in a]
    return {
        "noise_mass": float(mass.mean()),
        "noise_in_topk_rate": float(np.mean([c > 0 for c in in_top])),
        "noise_topk_share": float(np.mean(in_top) / k),
    }


# ---------------- faithfulness ----------------
def deletion_faithfulness(score_fn, X, phi, background, score_scale, k, seed):
    """Replace the k features that pushed each score up the most with values
    from normal background records, and measure how far the anomaly score
    falls. The same is done for k random features. A faithful explanation
    should cause a clearly bigger drop than random removal.

    Each record is "repaired" against every background row and the drops are
    averaged, so the result does not hinge on one arbitrary reference point.
    Drops are divided by the spread of scores on the test set (score_scale) so
    numbers are comparable across detectors.
    """
    rng = np.random.default_rng(seed)
    n, d = X.shape
    B = len(background)
    s0 = score_fn(X)
    top_idx = [np.argsort(-phi[i])[:k] for i in range(n)]
    rnd_idx = [rng.choice(d, size=min(k, d), replace=False) for _ in range(n)]
    X_top = np.repeat(X, B, axis=0)
    X_rnd = X_top.copy()
    for i in range(n):
        rows = slice(i * B, (i + 1) * B)
        X_top[rows, top_idx[i]] = background[:, top_idx[i]]
        X_rnd[rows, rnd_idx[i]] = background[:, rnd_idx[i]]
    s_top = score_fn(X_top).reshape(n, B).mean(1)
    s_rnd = score_fn(X_rnd).reshape(n, B).mean(1)
    scale = max(float(score_scale), 1e-12)
    drop_top = (s0 - s_top) / scale
    drop_rnd = (s0 - s_rnd) / scale
    return {
        "deletion_drop_topk": float(np.mean(drop_top)),
        "deletion_drop_random": float(np.mean(drop_rnd)),
        "faithfulness_gap": float(np.mean(drop_top - drop_rnd)),
        "faithfulness_win_rate": float(np.mean(drop_top > drop_rnd)),
    }


# ---------------- SHAP vs LIME ----------------
def agreement(phi_a, phi_b, k):
    a, b = np.abs(phi_a), np.abs(phi_b)
    rho = []
    for i in range(len(a)):
        r = spearmanr(a[i], b[i]).statistic
        rho.append(0.0 if np.isnan(r) else r)
    return {
        "spearman_abs": float(np.mean(rho)),
        "jaccard_topk": float(np.mean([jaccard(topk(a[i], k), topk(b[i], k)) for i in range(len(a))])),
        "sign_agreement_topk": float(np.mean([
            np.mean(np.sign(phi_a[i, list(topk(a[i], k))]) == np.sign(phi_b[i, list(topk(a[i], k))]))
            for i in range(len(a))])),
        "global_tau": _tau(global_importance(phi_a), global_importance(phi_b)),
    }


# ---------------- drift ----------------
def explanation_shift(phi_ref, phi_new, k):
    gr, gn = global_importance(phi_ref), global_importance(phi_new)
    pr, pn = gr / max(gr.sum(), 1e-12), gn / max(gn.sum(), 1e-12)
    return {
        "tau_vs_reference": _tau(gr, gn),
        "jaccard_topk_vs_reference": jaccard(topk(gr, k), topk(gn, k)),
        "l1_shift": float(np.abs(pr - pn).sum()),
    }
