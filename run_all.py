"""Run every experiment and write tables, statistics and figures.

    python run_all.py                     # full run with config.yaml
    python run_all.py --quick             # short smoke test (a few minutes)
    python run_all.py --data-dir ..       # data files are somewhere else
    python run_all.py --datasets unsw     # only some datasets
    python run_all.py --skip-drift        # leave out the drift experiment
    python run_all.py --only-treeshap     # just the TreeSHAP check on top of a finished run
    python run_all.py --report-only       # rebuild tables and figures from finished runs

Finished runs are cached under results/cache, so if the job stops you can start
it again with the same command and it continues from where it was.
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
import time

# One thread per worker; parallelism comes from joblib across runs.
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import pandas as pd
import yaml

from src.data import load_raw
from src.experiments import _log, run_budget, run_drift, run_stability, run_treeshap
from src.plots import make_all
from src.stats import (accuracy_vs_explanation, detector_comparison, instability_sources,
                       noise_effect, treeshap_vs_kernelshap)

HERE = os.path.dirname(os.path.abspath(__file__))


def deep_update(base, extra):
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path, quick):
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    quick_cfg = cfg.pop("quick", {})
    if quick:
        cfg = deep_update(cfg, copy.deepcopy(quick_cfg))
        cfg["results_dir"] = cfg["results_dir"].rstrip("/\\") + "_quick"
    for key in ("data_dir", "results_dir"):
        if not os.path.isabs(cfg[key]):
            cfg[key] = os.path.join(HERE, cfg[key])
    return cfg


def report(cfg):
    out = cfg["results_dir"]
    tables = os.path.join(out, "tables")
    read = lambda n: pd.read_csv(os.path.join(tables, n)) if os.path.exists(os.path.join(tables, n)) else None
    runs, groups, agree, drift, budget = (read("runs.csv"), read("stability_summary.csv"),
                                          read("shap_lime_agreement.csv"), read("drift.csv"),
                                          read("sampling_budget.csv"))
    tree_runs, tree_groups = read("treeshap_runs.csv"), read("treeshap_summary.csv")
    if runs is None:
        _log("No results to report yet.")
        return
    stats = [detector_comparison(runs, ["roc_auc", "run_instance_jaccard", "faithfulness_gap"]),
             noise_effect(runs, ["roc_auc", "run_instance_jaccard", "noise_in_topk_rate", "faithfulness_gap"])]
    pd.concat(stats, ignore_index=True).to_csv(os.path.join(tables, "statistical_tests.csv"), index=False)
    accuracy_vs_explanation(groups).to_csv(os.path.join(tables, "accuracy_vs_explanation.csv"), index=False)
    if budget is not None:
        instability_sources(groups, budget, cfg["explain"]["shap_nsamples"]).to_csv(
            os.path.join(tables, "instability_sources.csv"), index=False)
    if tree_runs is not None:
        treeshap_vs_kernelshap(tree_runs, runs).to_csv(
            os.path.join(tables, "treeshap_vs_kernelshap_tests.csv"), index=False)
    if drift is not None and not drift.empty:
        (drift.drop(columns=["dataset", "seed"]).groupby(["detector", "month"]).agg(["mean", "std"])
         .round(4).to_csv(os.path.join(tables, "drift_summary.csv")))
    make_all(groups, runs, agree, drift, budget, os.path.join(out, "figures"), tree_groups)
    _log(f"Tables in {tables}")
    _log(f"Figures in {os.path.join(out, 'figures')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(HERE, "config.yaml"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--data-dir", help="folder with the downloaded files (overrides config.yaml)")
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--skip-drift", action="store_true")
    ap.add_argument("--skip-budget", action="store_true")
    ap.add_argument("--skip-treeshap", action="store_true")
    ap.add_argument("--only-treeshap", action="store_true",
                    help="run just the TreeSHAP check (needs the main run's cache), then rebuild the report")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config, args.quick)
    if args.data_dir:
        cfg["data_dir"] = os.path.abspath(args.data_dir)
    if not os.path.isdir(cfg["data_dir"]):
        sys.exit(f"Data folder not found: {cfg['data_dir']}\n"
                 "Put the downloaded files in data/ or pass --data-dir \"path/to/folder\".")
    if args.datasets:
        cfg["datasets"] = args.datasets
    tables = os.path.join(cfg["results_dir"], "tables")
    os.makedirs(tables, exist_ok=True)

    if args.only_treeshap and not args.report_only:
        t0 = time.time()
        tr, tg = [], []
        for ds in cfg["datasets"]:
            _log(f"Loading {ds} from {cfg['data_dir']}")
            raw = load_raw(ds, cfg["data_dir"], cfg["split"]["cic_read_fraction"], cfg["split"]["seed"])
            r, g = run_treeshap(cfg, ds, raw)
            tr += r
            tg += g
            pd.DataFrame(tr).to_csv(os.path.join(tables, "treeshap_runs.csv"), index=False)
            pd.DataFrame(tg).to_csv(os.path.join(tables, "treeshap_summary.csv"), index=False)
            del raw
        _log(f"TreeSHAP check finished in {(time.time() - t0) / 60:.1f} min")
        report(cfg)
        return

    if not args.report_only:
        t0 = time.time()
        all_runs, all_groups, all_agree, all_budget, drift_rows = [], [], [], [], []
        tree_runs, tree_groups = [], []
        need_drift = not args.skip_drift and cfg["experiments"]["drift"]["dataset"] in cfg["datasets"]
        for ds in cfg["datasets"]:
            _log(f"Loading {ds} from {cfg['data_dir']}")
            raw = load_raw(ds, cfg["data_dir"], cfg["split"]["cic_read_fraction"], cfg["split"]["seed"])
            r, g, a = run_stability(cfg, ds, raw)
            all_runs += r
            all_groups += g
            all_agree += a
            # Save after each dataset so partial results are usable.
            pd.DataFrame(all_runs).to_csv(os.path.join(tables, "runs.csv"), index=False)
            pd.DataFrame(all_groups).to_csv(os.path.join(tables, "stability_summary.csv"), index=False)
            pd.DataFrame(all_agree).to_csv(os.path.join(tables, "shap_lime_agreement.csv"), index=False)
            if not args.skip_budget:
                all_budget += run_budget(cfg, ds, raw)
                pd.DataFrame(all_budget).to_csv(os.path.join(tables, "sampling_budget.csv"), index=False)
            if not args.skip_treeshap and "iforest" in cfg["detectors"]:
                r, g = run_treeshap(cfg, ds, raw)
                tree_runs += r
                tree_groups += g
                pd.DataFrame(tree_runs).to_csv(os.path.join(tables, "treeshap_runs.csv"), index=False)
                pd.DataFrame(tree_groups).to_csv(os.path.join(tables, "treeshap_summary.csv"), index=False)
            if need_drift and ds == cfg["experiments"]["drift"]["dataset"]:
                drift_rows = run_drift(cfg, raw)
                pd.DataFrame(drift_rows).to_csv(os.path.join(tables, "drift.csv"), index=False)
            del raw
        _log(f"All experiments finished in {(time.time() - t0) / 60:.1f} min")

    report(cfg)


if __name__ == "__main__":
    sys.exit(main())
