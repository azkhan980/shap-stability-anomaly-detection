"""The three experiments: stability (with noise and SHAP-LIME agreement),
and temporal drift. Each run is cached to disk so an interrupted job picks up
where it stopped."""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .data import add_noise_features, load_raw, make_drift_splits, make_split
from .detectors import make_detector
from .explain import background_sample, lime_values, shap_values, tree_shap_iforest
from .metrics import (agreement, deletion_faithfulness, detection_scores, explanation_shift,
                      noise_attribution, stability)


def _log(msg):
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def _cache_path(root, *parts):
    p = os.path.join(root, "cache", *parts[:-1])
    os.makedirs(p, exist_ok=True)
    return os.path.join(p, parts[-1] + ".npz")


def _save(path, arrays, meta):
    np.savez_compressed(path, meta=json.dumps(meta), **arrays)


def _load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files if k != "meta"}, json.loads(str(z["meta"]))


# --------------------------------------------------------------------------
# One stability run (optionally with LIME)
# --------------------------------------------------------------------------
def _stability_task(cache, X_train, X_test, y_test, explain_idx, feature_names, noise_idx,
                    det_name, seed, level, ecfg, dparams, with_lime):
    if os.path.exists(cache):
        arrays, meta = _load(cache)
        if not with_lime or "phi_lime" in arrays:
            return arrays, meta

    t0 = time.time()
    det = make_detector(det_name, seed, dparams).fit(X_train)
    fit_s = time.time() - t0
    meta = {"detector": det_name, "seed": seed, "noise_level": level, "n_noise": int(len(noise_idx)),
            "n_features": int(X_train.shape[1]), "fit_seconds": fit_s}
    s_test = det.score(X_test)
    meta.update(detection_scores(y_test, s_test))
    scale = float(np.std(s_test))

    X_exp = X_test[explain_idx]
    bg = background_sample(X_train, ecfg["n_background"], seed)
    t0 = time.time()
    phi = shap_values(det.score, X_exp, bg, ecfg["shap_nsamples"], seed)
    meta["shap_seconds"] = time.time() - t0
    meta.update(noise_attribution(phi, noise_idx, ecfg["top_k"]))
    meta.update(deletion_faithfulness(det.score, X_exp, phi, bg, scale, ecfg["top_k"], seed))
    arrays = {"phi": phi}

    if with_lime:
        ref = background_sample(X_train, 2000, seed)
        t0 = time.time()
        phi_l = lime_values(det.score, X_exp, ref, feature_names, ecfg["lime_num_samples"], seed)
        meta["lime_seconds"] = time.time() - t0
        meta["agreement"] = agreement(phi, phi_l, ecfg["top_k"])
        lf = deletion_faithfulness(det.score, X_exp, phi_l, bg, scale, ecfg["top_k"], seed)
        meta["lime_faithfulness_gap"] = lf["faithfulness_gap"]
        arrays["phi_lime"] = phi_l

    _save(cache, arrays, meta)
    return arrays, meta


def run_stability(cfg, dataset, raw):
    """Seed stability at each noise level, plus LIME agreement at noise level 0."""
    df, y, _ = raw
    s, e, x = cfg["split"], cfg["explain"], cfg["experiments"]
    split = make_split(dataset, df, y, s["n_train"], s["n_test"], s["test_contamination"],
                       e["n_explain"], seed=s["seed"])
    _log(f"{dataset}: train {split.X_train.shape}, test {split.X_test.shape} "
         f"({int(split.y_test.sum())} anomalies), explaining {len(split.explain_idx)} records")

    run_rows, group_rows, agree_rows = [], [], []
    for level in x["stability"]["noise_levels"]:
        Xtr, Xte, names, noise_idx = add_noise_features(split.X_train, split.X_test, level,
                                                        split.feature_names)
        n_seeds = x["stability"]["seeds"] if level == 0 else x["stability"]["noise_level_seeds"]
        tasks = []
        for det in cfg["detectors"]:
            for seed in range(n_seeds):
                with_lime = level == 0 and seed < x["agreement"]["seeds"]
                cache = _cache_path(cfg["results_dir"], "stability", dataset,
                                    f"{det}_noise{level:g}_seed{seed}")
                tasks.append(delayed(_stability_task)(cache, Xtr, Xte, split.y_test, split.explain_idx,
                                                      names, noise_idx, det, seed, level, e,
                                                      cfg["detector_params"], with_lime))
        _log(f"{dataset}: noise level {level:g} ({len(noise_idx)} noise features), "
             f"{len(tasks)} runs")
        results = Parallel(n_jobs=cfg["n_jobs"], verbose=0)(tasks)

        for det in cfg["detectors"]:
            res = [(a, m) for a, m in results if m["detector"] == det]
            res.sort(key=lambda r: r[1]["seed"])
            summary, per_run = stability([a["phi"] for a, _ in res], e["top_k"])
            for i, (arrays, m) in enumerate(res):
                row = {"dataset": dataset, **{k: v for k, v in m.items() if k != "agreement"}}
                row["run_global_tau"] = float(per_run["run_global_tau"][i])
                row["run_instance_jaccard"] = float(per_run["run_instance_jaccard"][i])
                run_rows.append(row)
                if "agreement" in m:
                    agree_rows.append({"dataset": dataset, "detector": det, "seed": m["seed"],
                                       **m["agreement"],
                                       "shap_faithfulness_gap": m["faithfulness_gap"],
                                       "lime_faithfulness_gap": m["lime_faithfulness_gap"]})
            metas = pd.DataFrame([m for _, m in res])
            group_rows.append({
                "dataset": dataset, "detector": det, "noise_level": level,
                "n_noise": int(len(noise_idx)), "n_runs": len(res),
                "roc_auc_mean": metas.roc_auc.mean(), "roc_auc_std": metas.roc_auc.std(),
                "pr_auc_mean": metas.pr_auc.mean(),
                **summary,
                "noise_mass_mean": metas.noise_mass.mean(),
                "noise_in_topk_rate_mean": metas.noise_in_topk_rate.mean(),
                "faithfulness_gap_mean": metas.faithfulness_gap.mean(),
            })
    return run_rows, group_rows, agree_rows


# --------------------------------------------------------------------------
# Sampling budget: how much instability comes from KernelSHAP itself?
# --------------------------------------------------------------------------
def _budget_task(cache, X_train, X_exp, det_name, model_seed, nsamples, shap_seed, ecfg, dparams):
    if os.path.exists(cache):
        return _load(cache)
    det = make_detector(det_name, model_seed, dparams).fit(X_train)
    bg = background_sample(X_train, ecfg["n_background"], model_seed)  # fixed background
    t0 = time.time()
    phi = shap_values(det.score, X_exp, bg, nsamples, shap_seed)
    meta = {"detector": det_name, "nsamples": nsamples, "shap_seed": shap_seed,
            "shap_seconds": time.time() - t0}
    _save(cache, {"phi": phi}, meta)
    return {"phi": phi}, meta


def run_budget(cfg, dataset, raw):
    """Model and background fixed (seed 0); only KernelSHAP's coalition
    sampling changes between repeats. Any instability left here is estimator
    noise, which separates it from instability caused by retraining."""
    df, y, _ = raw
    s, e, b = cfg["split"], cfg["explain"], cfg["experiments"]["budget"]
    split = make_split(dataset, df, y, s["n_train"], s["n_test"], s["test_contamination"],
                       e["n_explain"], seed=s["seed"])
    X_exp = split.X_test[split.explain_idx]
    tasks = [delayed(_budget_task)(
        _cache_path(cfg["results_dir"], "budget", dataset, f"{det}_ns{ns}_seed{sd}"),
        split.X_train, X_exp, det, 0, ns, sd, e, cfg["detector_params"])
        for det in cfg["detectors"] for ns in b["nsamples"] for sd in range(b["shap_seeds"])]
    _log(f"{dataset}: sampling-budget experiment, {len(tasks)} runs")
    results = Parallel(n_jobs=cfg["n_jobs"])(tasks)
    rows = []
    for det in cfg["detectors"]:
        for ns in b["nsamples"]:
            res = [r for r in results if r[1]["detector"] == det and r[1]["nsamples"] == ns]
            summary, _ = stability([a["phi"] for a, _ in res], e["top_k"])
            rows.append({"dataset": dataset, "detector": det, "nsamples": ns, "n_repeats": len(res),
                         "shap_seconds_mean": float(np.mean([m["shap_seconds"] for _, m in res])),
                         **summary})
    return rows


# --------------------------------------------------------------------------
# TreeSHAP check for Isolation Forest
# --------------------------------------------------------------------------
def _treeshap_task(cache, kernel_cache, X_train, X_test, y_test, explain_idx, noise_idx,
                   seed, level, ecfg, dparams):
    if os.path.exists(cache):
        return _load(cache)
    det = make_detector("iforest", seed, dparams).fit(X_train)   # same model as the KernelSHAP run
    s_test = det.score(X_test)
    X_exp = X_test[explain_idx]
    t0 = time.time()
    phi = tree_shap_iforest(det.m, X_exp)
    meta = {"seed": seed, "noise_level": level, "treeshap_seconds": time.time() - t0,
            **detection_scores(y_test, s_test)}
    meta.update(noise_attribution(phi, noise_idx, ecfg["top_k"]))
    bg = background_sample(X_train, ecfg["n_background"], seed)
    meta.update(deletion_faithfulness(det.score, X_exp, phi, bg, float(np.std(s_test)),
                                      ecfg["top_k"], seed))
    if os.path.exists(kernel_cache):
        phi_k = _load(kernel_cache)[0]["phi"]
        meta["vs_kernelshap"] = agreement(phi, phi_k, ecfg["top_k"])
    _save(cache, {"phi": phi}, meta)
    return {"phi": phi}, meta


def run_treeshap(cfg, dataset, raw):
    """Re-explain the exact Isolation Forest models of the stability experiment
    with TreeSHAP, which has no sampling noise. Any instability left across
    seeds therefore comes from the model, not from the explainer."""
    df, y, _ = raw
    s, e, x = cfg["split"], cfg["explain"], cfg["experiments"]
    split = make_split(dataset, df, y, s["n_train"], s["n_test"], s["test_contamination"],
                       e["n_explain"], seed=s["seed"])
    run_rows, group_rows = [], []
    for level in x["stability"]["noise_levels"]:
        Xtr, Xte, names, noise_idx = add_noise_features(split.X_train, split.X_test, level,
                                                        split.feature_names)
        n_seeds = x["stability"]["seeds"] if level == 0 else x["stability"]["noise_level_seeds"]
        tasks = []
        for seed in range(n_seeds):
            tag = f"iforest_noise{level:g}_seed{seed}"
            tasks.append(delayed(_treeshap_task)(
                _cache_path(cfg["results_dir"], "treeshap", dataset, tag),
                os.path.join(cfg["results_dir"], "cache", "stability", dataset, tag + ".npz"),
                Xtr, Xte, split.y_test, split.explain_idx, noise_idx, seed, level, e,
                cfg["detector_params"]))
        _log(f"{dataset}: TreeSHAP, noise level {level:g}, {len(tasks)} runs")
        res = sorted(Parallel(n_jobs=cfg["n_jobs"])(tasks), key=lambda r: r[1]["seed"])
        summary, per_run = stability([a["phi"] for a, _ in res], e["top_k"])
        for i, (_, m) in enumerate(res):
            row = {"dataset": dataset, **{k: v for k, v in m.items() if k != "vs_kernelshap"},
                   "run_instance_jaccard": float(per_run["run_instance_jaccard"][i])}
            for k, v in m.get("vs_kernelshap", {}).items():
                row[f"vs_kernelshap_{k}"] = v
            run_rows.append(row)
        runs = pd.DataFrame(run_rows[-len(res):])
        g = {"dataset": dataset, "noise_level": level, "n_runs": len(res),
             "roc_auc_mean": runs.roc_auc.mean(), **summary,
             "noise_in_topk_rate_mean": runs.noise_in_topk_rate.mean(),
             "noise_mass_mean": runs.noise_mass.mean(),
             "faithfulness_gap_mean": runs.faithfulness_gap.mean(),
             "faithfulness_win_rate_mean": runs.faithfulness_win_rate.mean()}
        if "vs_kernelshap_spearman_abs" in runs:
            g["vs_kernelshap_spearman_abs"] = runs.vs_kernelshap_spearman_abs.mean()
            g["vs_kernelshap_jaccard_topk"] = runs.vs_kernelshap_jaccard_topk.mean()
        group_rows.append(g)
    return run_rows, group_rows


# --------------------------------------------------------------------------
# Drift
# --------------------------------------------------------------------------
def _drift_task(cache, X_train, X_ref, per_month, det_name, seed, ecfg, dparams):
    if os.path.exists(cache):
        return _load(cache)[1]
    det = make_detector(det_name, seed, dparams).fit(X_train)
    bg = background_sample(X_train, ecfg["n_background"], seed)
    phi_ref = shap_values(det.score, X_ref, bg, ecfg["shap_nsamples"], seed)
    rows = []
    for m, (X_t, y_t, e_idx) in per_month.items():
        phi = shap_values(det.score, X_t[e_idx], bg, ecfg["shap_nsamples"], seed)
        rows.append({"month": int(m), **detection_scores(y_t, det.score(X_t)),
                     **explanation_shift(phi_ref, phi, ecfg["top_k"])})
    meta = {"detector": det_name, "seed": seed, "months": rows}
    _save(cache, {"phi_ref": phi_ref}, meta)
    return meta


def run_drift(cfg, raw):
    df, y, month = raw
    d, s, e = cfg["experiments"]["drift"], cfg["split"], cfg["explain"]
    X_train, names, X_ref, per_month = make_drift_splits(
        df, y, month, d["train_months"], d["test_months"], s["n_train"], d["n_test_per_month"],
        s["test_contamination"], e["n_explain"], seed=s["seed"])
    _log(f"drift: train months {d['train_months']} -> {X_train.shape}, "
         f"test months {d['test_months']}")
    tasks = [delayed(_drift_task)(_cache_path(cfg["results_dir"], "drift", f"{det}_seed{seed}"),
                                  X_train, X_ref, per_month, det, seed, e, cfg["detector_params"])
             for det in cfg["detectors"] for seed in range(d["seeds"])]
    _log(f"drift: {len(tasks)} runs")
    metas = Parallel(n_jobs=cfg["n_jobs"])(tasks)
    return [{"dataset": d["dataset"], "detector": m["detector"], "seed": m["seed"], **r}
            for m in metas for r in m["months"]]
