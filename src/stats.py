"""Statistical tests on the per-run results."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def _wilcoxon(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if len(a) < 5 or np.allclose(a, b):
        return np.nan, np.nan
    r = wilcoxon(a, b, zero_method="zsplit")
    return float(r.statistic), float(r.pvalue)


def detector_comparison(runs, metrics):
    """Friedman test across detectors (blocks = seeds) at noise level 0, per
    dataset and metric, followed by Holm-corrected pairwise Wilcoxon tests."""
    rows = []
    base = runs[runs.noise_level == 0]
    for (ds, metric) in [(d, m) for d in base.dataset.unique() for m in metrics]:
        piv = base[base.dataset == ds].pivot_table(index="seed", columns="detector", values=metric).dropna()
        if piv.shape[0] < 5 or piv.shape[1] < 3:
            continue
        stat, p = friedmanchisquare(*[piv[c] for c in piv.columns])
        pairs = list(combinations(piv.columns, 2))
        raw = [_wilcoxon(piv[a], piv[b])[1] for a, b in pairs]
        valid = [i for i, v in enumerate(raw) if not np.isnan(v)]
        adj = np.full(len(raw), np.nan)
        if valid:
            adj[valid] = holm([raw[i] for i in valid])
        rows.append({"test": "friedman", "dataset": ds, "metric": metric, "comparison": "all detectors",
                     "statistic": float(stat), "p_value": float(p), "p_holm": np.nan,
                     "mean_ranks": "; ".join(f"{c}={r:.2f}" for c, r in
                                             piv.rank(axis=1, ascending=False).mean().items())})
        for (a, b), pr, pa in zip(pairs, raw, adj):
            rows.append({"test": "wilcoxon", "dataset": ds, "metric": metric, "comparison": f"{a} vs {b}",
                         "statistic": np.nan, "p_value": pr, "p_holm": pa,
                         "mean_ranks": f"median diff={np.median(piv[a] - piv[b]):.4f}"})
    return pd.DataFrame(rows)


def noise_effect(runs, metrics):
    """For each dataset and detector: does adding noise change the metric?
    Compares each noise level with level 0 on matching seeds (Wilcoxon, Holm
    correction within each dataset-detector-metric family)."""
    rows = []
    for (ds, det), g in runs.groupby(["dataset", "detector"]):
        levels = sorted(l for l in g.noise_level.unique() if l > 0)
        for metric in metrics:
            fam = []
            for lvl in levels:
                a = g[g.noise_level == 0].set_index("seed")[metric]
                b = g[g.noise_level == lvl].set_index("seed")[metric]
                common = a.index.intersection(b.index)
                stat, p = _wilcoxon(a.loc[common], b.loc[common])
                fam.append({"test": "wilcoxon", "dataset": ds, "detector": det, "metric": metric,
                            "comparison": f"noise 0 vs {lvl:g}", "n_pairs": len(common),
                            "mean_at_0": float(a.loc[common].mean()),
                            "mean_at_level": float(b.loc[common].mean()),
                            "statistic": stat, "p_value": p})
            ps = [f["p_value"] for f in fam]
            ok = [i for i, v in enumerate(ps) if not np.isnan(v)]
            adj = np.full(len(ps), np.nan)
            if ok:
                adj[ok] = holm([ps[i] for i in ok])
            for f, pa in zip(fam, adj):
                f["p_holm"] = pa
            rows.extend(fam)
    return pd.DataFrame(rows)


def accuracy_vs_explanation(groups):
    """The core question in one table: relative change in ROC-AUC against the
    relative change in explanation stability when noise is added."""
    rows = []
    for (ds, det), g in groups.groupby(["dataset", "detector"]):
        g = g.set_index("noise_level")
        if 0 not in g.index:
            continue
        b = g.loc[0]
        for lvl in g.index:
            if lvl == 0:
                continue
            r = g.loc[lvl]
            rows.append({"dataset": ds, "detector": det, "noise_level": lvl,
                         "roc_auc_change_pct": 100 * (r.roc_auc_mean - b.roc_auc_mean) / b.roc_auc_mean,
                         "instance_jaccard_change_pct": 100 * (r.instance_jaccard_topk - b.instance_jaccard_topk)
                         / max(b.instance_jaccard_topk, 1e-12),
                         "noise_mass": r.noise_mass_mean,
                         "noise_in_topk_rate": r.noise_in_topk_rate_mean})
    return pd.DataFrame(rows)


def instability_sources(groups, budget, default_nsamples):
    """Explanation overlap when only KernelSHAP's coalition sampling changes
    (model and background fixed) next to the overlap when the whole pipeline is
    rerun with a new seed (new model, new background sample, new coalitions).
    For deterministic detectors (ECOD) the difference isolates the effect of
    the background sample; for the others it adds retraining."""
    b = budget.copy()
    b["dist"] = (b.nsamples - default_nsamples).abs()
    b = b.sort_values("dist").groupby(["dataset", "detector"]).head(1)
    g = groups[groups.noise_level == 0][["dataset", "detector", "instance_jaccard_topk", "global_tau"]]
    m = b[["dataset", "detector", "nsamples", "instance_jaccard_topk", "global_tau"]].merge(
        g, on=["dataset", "detector"], suffixes=("_shap_sampling_only", "_full_rerun"))
    m["overlap_lost_to_rerun"] = (m.instance_jaccard_topk_shap_sampling_only
                                  - m.instance_jaccard_topk_full_rerun)
    return m


def treeshap_vs_kernelshap(tree_runs, runs, metrics=("run_instance_jaccard", "noise_in_topk_rate",
                                                     "faithfulness_gap")):
    """Isolation Forest only: TreeSHAP vs KernelSHAP on the same models
    (matched by dataset, noise level and seed), Wilcoxon signed-rank tests with
    Holm correction within each dataset and metric."""
    k = runs[runs.detector == "iforest"]
    rows = []
    for (ds, metric), _ in pd.DataFrame([(d, m) for d in tree_runs.dataset.unique() for m in metrics],
                                        columns=["d", "m"]).groupby(["d", "m"]):
        fam = []
        for lvl in sorted(tree_runs[tree_runs.dataset == ds].noise_level.unique()):
            if metric == "noise_in_topk_rate" and lvl == 0:
                continue
            a = tree_runs[(tree_runs.dataset == ds) & (tree_runs.noise_level == lvl)].set_index("seed")[metric]
            b = k[(k.dataset == ds) & (k.noise_level == lvl)].set_index("seed")[metric]
            common = a.index.intersection(b.index)
            stat, p = _wilcoxon(a.loc[common], b.loc[common])
            fam.append({"dataset": ds, "metric": metric, "noise_level": lvl, "n_pairs": len(common),
                        "treeshap_mean": float(a.loc[common].mean()),
                        "kernelshap_mean": float(b.loc[common].mean()),
                        "statistic": stat, "p_value": p})
        ps = [f["p_value"] for f in fam]
        ok = [i for i, v in enumerate(ps) if not np.isnan(v)]
        adj = np.full(len(ps), np.nan)
        if ok:
            adj[ok] = holm([ps[i] for i in ok])
        for f, pa in zip(fam, adj):
            f["p_holm"] = pa
        rows.extend(fam)
    return pd.DataFrame(rows)
