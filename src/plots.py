"""Figures for the paper (PNG at 300 dpi and PDF)."""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .detectors import DETECTOR_NAMES

COLORS = {"iforest": "#257de0", "lof": "#f47230", "ocsvm": "#00b894",
          "autoencoder": "#f2a600", "ecod": "#ee7fac"}
MARKERS = {"iforest": "o", "lof": "s", "ocsvm": "^", "autoencoder": "D", "ecod": "v"}
DATASET_NAMES = {"creditcard": "Credit Card Fraud", "baf": "Bank Account Fraud",
                 "unsw": "UNSW-NB15", "cicids2017": "CIC-IDS2017"}
TEXT, GRID = "#191919", "#dddddd"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": TEXT, "xtick.color": "#666666",
    "ytick.color": "#666666", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})


def _save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, name + ".png"))
    fig.savefig(os.path.join(out, name + ".pdf"))
    plt.close(fig)


def _detectors(df):
    return [d for d in COLORS if d in set(df.detector)]


def _legend(fig, dets):
    handles = [plt.Line2D([], [], color=COLORS[d], marker=MARKERS[d], lw=2, ms=6) for d in dets]
    fig.legend(handles, [DETECTOR_NAMES[d] for d in dets], loc="lower center",
               ncol=len(dets), bbox_to_anchor=(0.5, -0.04))


def lines_by_noise(groups, y, ylabel, out, name, err=None, levels_from=0.0):
    ds_list = [d for d in DATASET_NAMES if d in set(groups.dataset)]
    fig, axes = plt.subplots(1, len(ds_list), figsize=(3.0 * len(ds_list), 2.8), squeeze=False)
    dets = _detectors(groups)
    for ax, ds in zip(axes[0], ds_list):
        g = groups[(groups.dataset == ds) & (groups.noise_level >= levels_from)]
        for det in dets:
            h = g[g.detector == det].sort_values("noise_level")
            x = 100 * h.noise_level.to_numpy()
            ax.plot(x, h[y], color=COLORS[det], marker=MARKERS[det], lw=2, ms=6)
            if err is not None:
                ax.fill_between(x, h[y] - h[err], h[y] + h[err], color=COLORS[det], alpha=0.12, lw=0)
        ax.set_title(DATASET_NAMES[ds], color=TEXT)
        ax.set_xlabel("Added noise features (% of real)")
    axes[0][0].set_ylabel(ylabel)
    _legend(fig, dets)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, out, name)


def drift_plots(drift, out):
    if drift is None or drift.empty:
        return
    dets = _detectors(drift)
    agg = drift.groupby(["detector", "month"]).mean(numeric_only=True).reset_index()
    for metric, ylabel, name in [("roc_auc", "ROC-AUC", "fig_drift_auc"),
                                 ("tau_vs_reference", "Kendall's tau vs reference explanation",
                                  "fig_drift_explanation")]:
        fig, ax = plt.subplots(figsize=(6.0, 3.2))
        for det in dets:
            h = agg[agg.detector == det].sort_values("month")
            ax.plot(h.month, h[metric], color=COLORS[det], marker=MARKERS[det], lw=2, ms=6)
        ax.set_xlabel("Test month (BAF)")
        ax.set_ylabel(ylabel)
        _legend(fig, dets)
        fig.tight_layout(rect=(0, 0.1, 1, 1))
        _save(fig, out, name)


def grouped_bars(df, value, ylabel, out, name):
    if df is None or df.empty:
        return
    agg = df.groupby(["dataset", "detector"])[value].agg(["mean", "std"]).reset_index()
    ds_list = [d for d in DATASET_NAMES if d in set(agg.dataset)]
    dets = _detectors(agg)
    w = 0.8 / len(dets)
    fig, ax = plt.subplots(figsize=(1.6 * len(ds_list) + 1.5, 3.0))
    for i, det in enumerate(dets):
        h = agg[agg.detector == det].set_index("dataset").reindex(ds_list)
        x = np.arange(len(ds_list)) + (i - (len(dets) - 1) / 2) * w
        ax.bar(x, h["mean"], width=w * 0.9, color=COLORS[det], yerr=h["std"],
               error_kw={"elinewidth": 0.8, "ecolor": "#666666", "capsize": 0})
    ax.set_xticks(np.arange(len(ds_list)))
    ax.set_xticklabels([DATASET_NAMES[d] for d in ds_list])
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[d]) for d in dets]
    fig.legend(handles, [DETECTOR_NAMES[d] for d in dets], loc="lower center", ncol=len(dets),
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save(fig, out, name)


def budget_plot(budget, out):
    if budget is None or budget.empty:
        return
    ds_list = [d for d in DATASET_NAMES if d in set(budget.dataset)]
    dets = _detectors(budget)
    fig, axes = plt.subplots(1, len(ds_list), figsize=(3.0 * len(ds_list), 2.8), squeeze=False)
    for ax, ds in zip(axes[0], ds_list):
        g = budget[budget.dataset == ds]
        for det in dets:
            h = g[g.detector == det].sort_values("nsamples")
            ax.plot(h.nsamples, h.instance_jaccard_topk, color=COLORS[det], marker=MARKERS[det], lw=2, ms=6)
        ax.set_xscale("log")
        ax.set_title(DATASET_NAMES[ds], color=TEXT)
        ax.set_xlabel("KernelSHAP samples per record")
    axes[0][0].set_ylabel("Top-k overlap, model fixed")
    _legend(fig, dets)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, out, "fig_sampling_budget")


def treeshap_plot(tree_groups, groups, out):
    if tree_groups is None or tree_groups.empty:
        return
    k = groups[groups.detector == "iforest"]
    ds_list = [d for d in DATASET_NAMES if d in set(tree_groups.dataset)]
    top = max(tree_groups.noise_level)
    panels = [("instance_jaccard_topk", 0.0, "Top-5 overlap across seeds\n(no added noise)"),
              ("noise_in_topk_rate_mean", top, f"Explanations with noise in top 5\n({100 * top:g}% added noise)")]
    series = [("KernelSHAP", "#257de0", k), ("TreeSHAP (exact)", "#f47230", tree_groups)]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.0))
    x = np.arange(len(ds_list))
    for ax, (col, lvl, title) in zip(axes, panels):
        for i, (name, color, df) in enumerate(series):
            h = df[df.noise_level == lvl].set_index("dataset").reindex(ds_list)
            ax.bar(x + (i - 0.5) * 0.38, h[col], width=0.36, color=color)
        ax.set_xticks(x)
        ax.set_xticklabels([DATASET_NAMES[d].replace(" Fraud", "\nFraud") for d in ds_list], fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_title(title, color=TEXT)
        ax.grid(axis="x", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c, _ in series]
    fig.legend(handles, [n for n, _, _ in series], loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    _save(fig, out, "fig_treeshap_vs_kernelshap")


def make_all(groups, runs, agree, drift, budget, out, tree_groups=None):
    lines_by_noise(groups, "roc_auc_mean", "ROC-AUC", out, "fig_auc_vs_noise", err="roc_auc_std")
    lines_by_noise(groups, "instance_jaccard_topk", "Top-k explanation overlap across seeds",
                   out, "fig_stability_vs_noise")
    lines_by_noise(groups, "noise_in_topk_rate_mean", "Share of explanations with noise in top-k",
                   out, "fig_noise_in_topk")
    grouped_bars(runs[runs.noise_level == 0], "faithfulness_gap",
                 "Deletion faithfulness gap (top-k minus random)", out, "fig_faithfulness")
    grouped_bars(agree, "spearman_abs", "SHAP-LIME rank agreement (Spearman)", out, "fig_shap_lime_agreement")
    drift_plots(drift, out)
    budget_plot(budget, out)
    treeshap_plot(tree_groups, groups, out)
