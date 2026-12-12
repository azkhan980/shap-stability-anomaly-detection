# Are SHAP Explanations Trustworthy for Anomaly Detectors?

Code for an empirical study of explanation stability under noise and drift in fraud and intrusion detection.

Anomaly detectors in banking and security are often paired with SHAP so that analysts can see why a record was flagged. This project tests whether those explanations hold up. It looks at five questions:

1. **Seed stability.** If the same detector is retrained with a different random seed, does SHAP still name the same features?
2. **Noise.** When irrelevant features are added, does SHAP start pointing at them, and does that happen before detection accuracy drops?
3. **Faithfulness.** If the features SHAP calls most important are removed, does the anomaly score really fall more than when random features are removed?
4. **SHAP vs LIME.** Do two popular explainers agree on the same record?
5. **Drift.** As the data changes month by month, do explanations shift away from the training-period baseline, and how does that compare with the change in accuracy?

A TreeSHAP check re-explains the Isolation Forest models with exact TreeSHAP, which has no sampling noise, to confirm whether its instability comes from the model or from the KernelSHAP estimator.

A sixth experiment separates two sources of instability: noise in KernelSHAP's own sampling (model and background fixed, only the explainer seed changes) and rerunning the whole pipeline with a new seed (new model, new background sample, new coalitions). ECOD is deterministic, so for ECOD the gap between the two shows the effect of the background sample alone.

## Datasets

All four are public benchmarks. Download them from the original sources and put the files in `data/`. Zipped files work as they are; there is no need to extract them.

| Dataset | Domain | File(s) | Source |
|---|---|---|---|
| Credit Card Fraud (ULB/Worldline) | Finance | `archive.zip` or `creditcard.csv` | https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud |
| Bank Account Fraud, base variant (NeurIPS 2022) | Finance | `Base.csv.zip` or `Base.csv` | https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022 |
| UNSW-NB15 | Network security | `UNSW_NB15_training-set.csv`, `UNSW_NB15_testing-set.csv` | https://research.unsw.edu.au/projects/unsw-nb15-dataset |
| CIC-IDS2017 | Network security | `MachineLearningCSV.zip` (8 CSV files) | https://www.unb.ca/cic/datasets/ids-2017.html |

```
data/
├── archive.zip
├── Base.csv.zip
├── MachineLearningCSV.zip
├── UNSW_NB15_training-set.csv
└── UNSW_NB15_testing-set.csv
```

## Setup

Python 3.10 or newer.

```bash
git clone https://github.com/azkhan980/shap-stability-anomaly-detection.git
cd shap-stability-anomaly-detection
pip install -r requirements.txt
```

## Running

```bash
python run_all.py --quick      # smoke test, about 2 minutes
python run_all.py              # full study
```

If the files are in a different folder, point to it instead of moving them:

```bash
python run_all.py --data-dir "C:/path/to/folder"
```

Other options:

```bash
python run_all.py --datasets unsw creditcard   # only some datasets
python run_all.py --skip-drift --skip-budget   # leave out experiments
python run_all.py --only-treeshap              # add the TreeSHAP check to a finished run
python run_all.py --report-only                # rebuild tables and figures from finished runs
```

Set `n_jobs` in `config.yaml` to the number of CPU cores you can spare. The full run took about 6 hours on an 8-core PC (7 parallel workers); expect it to take longer on fewer cores. Every finished run is saved under `results/cache/`, so if the job stops, run the same command again and it carries on from where it was. Quick-mode output goes to `results_quick/` and never mixes with the full results.

When running a subset with `--datasets`, the tables are rewritten for that subset only. Run the full command afterwards; cached runs load in seconds, so this costs almost nothing.

## Method

**Data.** Detectors are trained on normal records only (one-class setup). Test sets hold 10,000 records with 5% anomalies (all 492 frauds for Credit Card Fraud). Text columns are frequency-encoded, constant columns are dropped, and every feature is mapped to a standard normal scale with a quantile transform fitted on the training data. CIC-IDS2017 rows with infinite values are removed, and a stratified 15% of the 2.8 million rows is read to keep memory use reasonable. The train/test split is fixed (seed 0), so differences between runs come from the detector and explainer, not from different data.

**Detectors.** Isolation Forest, Local Outlier Factor, One-Class SVM, an autoencoder (scikit-learn MLP, reconstruction error), and ECOD. ECOD's empirical distribution functions are fitted on the training data so that a record's score does not depend on the other records it is scored with; KernelSHAP and LIME both require this. LOF and One-Class SVM are trained on random subsets (5,000 and 3,000 records) chosen with the run seed.

**Explanations.** KernelSHAP explains the raw anomaly score of 100 fixed true anomalies per run, with 30 background records and 500 coalitions per record (raised automatically to at least 2d + 10 for d features). LIME runs in regression mode on the same score with 1,000 perturbations.

**Metrics.**
- Stability: Kendall's tau between global importance rankings, and top-5 Jaccard overlap per record, averaged over all pairs of runs. Each run also gets its mean overlap with every other run, which is what the paired tests use.
- Noise: share of attribution mass on injected noise features, and share of records whose top-5 contains a noise feature. Noise features are N(0, 1) columns added at 25%, 50% and 100% of the real feature count, generated once per level so every run sees the same noise.
- Faithfulness: each record's top-5 positive features are replaced with values from the background records, the score drop is averaged across background rows, and the same is done for 5 random features. The gap between the two drops is divided by the standard deviation of test scores.
- SHAP vs LIME: Spearman correlation of absolute attributions, top-5 Jaccard, and sign agreement on SHAP's top-5.
- TreeSHAP check: the same Isolation Forest models (same seeds and noise levels) explained with exact TreeSHAP. TreeSHAP explains the forest's mean path length rather than the score, so its values are negated and only rankings and signs are compared with KernelSHAP; the comparison uses paired Wilcoxon tests with Holm correction.
- Drift (BAF): train on months 0 to 2, test on months 3 to 7 separately. Explanations of each month's anomalies are compared with explanations of held-out anomalies from the training months.

**Statistics.** Friedman tests across detectors (blocks = seeds) with Holm-corrected pairwise Wilcoxon tests, and Wilcoxon tests of each noise level against no noise on matching seeds, with Holm correction within each family.

## Results

The full run (30 seeds per detector at no added noise, 10 seeds at each noise level, 10 seeds for drift) is included in `results/`. Headline findings:

**Accuracy can hide unreliable explanations.** With as many pure-noise features added as there are real ones, ROC-AUC fell by less than 0.05 in 18 of the 20 dataset and detector combinations. Over the same change, the share of explanations with a noise feature in their top 5 rose to as much as 98% (ECOD on BAF), 93% (ECOD on UNSW-NB15) and 73% (Isolation Forest on CIC-IDS2017). The exceptions were Isolation Forest and the autoencoder on CIC-IDS2017, where ROC-AUC dropped by 0.08 and 0.12.

![Share of explanations with a noise feature in the top 5](results/figures/fig_noise_in_topk.png)

**Equal accuracy does not mean equal stability.** On Credit Card Fraud every detector reaches ROC-AUC 0.94 to 0.95, yet when Isolation Forest is retrained with a new seed only 31% of each record's top-5 features stay the same, against 81% for ECOD. One-Class SVM was the most robust explainer overall: at 100% added noise, only 5% (CIC-IDS2017) and 14% (UNSW-NB15) of its explanations picked up a noise feature.

**The source of instability depends on dimensionality.** With the model fixed, KernelSHAP alone reproduces 77 to 98% of the top-5 features on the two fraud datasets, so most of the instability there comes from retraining. On CIC-IDS2017 (67 features), KernelSHAP's own sampling already gives only 13 to 21% overlap for LOF and the autoencoder at 500 coalitions per record.

**Explanations drift before accuracy does.** On BAF, mean ROC-AUC stays between 0.59 and 0.61 across test months 3 to 7, while agreement with the training-period explanations falls from 0.75 to 0.58 (Kendall's tau) and top-5 overlap from 63% to 40%.

![Explanation agreement with the training period, by month](results/figures/fig_drift_explanation.png)

**The instability is in the model, not the estimator.** Re-explaining the same Isolation Forest models with exact TreeSHAP, which has no sampling noise, barely changes the picture. Top-5 overlap across seeds rises only from 0.31 to 0.32 (Credit Card Fraud), 0.41 to 0.49 (BAF), 0.36 to 0.43 (UNSW-NB15) and 0.26 to 0.28 (CIC-IDS2017), and exact TreeSHAP puts noise features in the top 5 just as often (92% on BAF at 100% added noise, the same as KernelSHAP). KernelSHAP's rankings agree closely with the exact values (mean Spearman 0.71 to 0.95), so for Isolation Forest the problem is retraining, not the explainer.

![TreeSHAP vs KernelSHAP for Isolation Forest](results/figures/fig_treeshap_vs_kernelshap.png)

**SHAP and LIME often disagree.** Mean rank agreement between the two ranges from -0.16 to 0.74 across datasets and detectors, and SHAP explanations were more faithful than LIME's in the deletion test in every case.

**Limitations.** All unsupervised detectors are weak on BAF (ROC-AUC 0.50 to 0.58), which is typical for this dataset. For the autoencoder on UNSW-NB15 and CIC-IDS2017, removing SHAP's top features beat removing random ones in only about half of the records, so those explanations are close to uninformative.

## Output

```
results/
├── tables/
│   ├── runs.csv                     one row per run
│   ├── stability_summary.csv        per dataset, detector and noise level
│   ├── accuracy_vs_explanation.csv  change in ROC-AUC vs change in explanation overlap
│   ├── shap_lime_agreement.csv
│   ├── sampling_budget.csv          stability with the model fixed, per KernelSHAP budget
│   ├── instability_sources.csv      sampling-only vs full-rerun overlap
│   ├── treeshap_summary.csv, treeshap_runs.csv, treeshap_vs_kernelshap_tests.csv
│   ├── drift.csv, drift_summary.csv
│   └── statistical_tests.csv
├── figures/                         PNG (300 dpi) and PDF
└── cache/                           raw attributions per run (.npz, not in the repository)
```

## Project layout

```
run_all.py          entry point
config.yaml         every setting in one place
src/data.py         loading (zip or folder), preprocessing, splits, noise injection
src/detectors.py    the five detectors
src/explain.py      KernelSHAP and LIME wrappers
src/metrics.py      detection, stability, noise, faithfulness, agreement, drift metrics
src/experiments.py  experiment loops with caching
src/stats.py        statistical tests
src/plots.py        figures
```

## Licence

MIT. See `LICENSE`. The datasets keep their own licences; cite their original papers when using them.

## Author

Azeem Ahmed Khan, School of Architecture, Computing and Engineering, University of East London.
