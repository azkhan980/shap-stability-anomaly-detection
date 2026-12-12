"""Loading, cleaning and splitting the four benchmark datasets.

Files can sit in the data folder either extracted or still inside the zips
they were downloaded in. Every split is built from normal records for training
and a mix of normal and anomalous records for testing, which is the usual
one-class anomaly detection setup.
"""
from __future__ import annotations

import io
import os
import zipfile
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer

# What each dataset looks like on disk.
DATASETS = {
    "creditcard": {"files": ["creditcard.csv"], "label": "Class"},
    "baf": {"files": ["Base.csv"], "label": "fraud_bool"},
    "unsw": {"files": ["UNSW_NB15_training-set.csv", "UNSW_NB15_testing-set.csv"], "label": "label"},
    "cicids2017": {"suffix": ".pcap_ISCX.csv", "label": "Label"},
}

# Columns that are identifiers, alternative labels or time stamps, not features.
DROP_COLUMNS = {
    "creditcard": ["Time"],
    "baf": ["month"],                # kept aside for the drift experiment
    "unsw": ["id", "attack_cat"],
    "cicids2017": ["Fwd Header Length.1"],  # exact duplicate of "Fwd Header Length"
}


# --------------------------------------------------------------------------
# Finding files (extracted or inside zips)
# --------------------------------------------------------------------------
def _walk(data_dir):
    for root, _, files in os.walk(data_dir):
        for f in files:
            yield os.path.join(root, f)


def _zip_members(data_dir):
    """Yield (zip_path, member_name) for every file inside every zip in data_dir."""
    for path in _walk(data_dir):
        if path.lower().endswith(".zip"):
            try:
                with zipfile.ZipFile(path) as zf:
                    for name in zf.namelist():
                        if not name.endswith("/"):
                            yield path, name
            except zipfile.BadZipFile:
                raise RuntimeError(f"{path} is not a valid zip. Download it again.")


def _locate(data_dir, basename=None, suffix=None):
    """Return a list of sources matching a file name or suffix.

    A source is ("file", path) or ("zip", zip_path, member). Extracted files win
    over zipped copies so nothing is read twice.
    """
    def match(name):
        b = os.path.basename(name)
        return b == basename if basename else b.endswith(suffix)

    found = [("file", p) for p in _walk(data_dir) if match(p)]
    if found:
        return sorted(found)
    return sorted(("zip", z, m) for z, m in _zip_members(data_dir) if match(m))


def _read(source, **kw):
    if source[0] == "file":
        return pd.read_csv(source[1], **kw)
    with zipfile.ZipFile(source[1]) as zf, zf.open(source[2]) as fh:
        return pd.read_csv(io.BytesIO(fh.read()), **kw)


# --------------------------------------------------------------------------
# Raw loaders
# --------------------------------------------------------------------------
def load_raw(name: str, data_dir: str, cic_read_fraction: float = 0.15, seed: int = 0):
    """Return (dataframe, binary label array) with label 1 = anomaly."""
    spec = DATASETS[name]
    if name == "cicids2017":
        sources = _locate(data_dir, suffix=spec["suffix"])
        if len(sources) != 8:
            raise FileNotFoundError(
                f"Expected 8 CIC-IDS2017 CSV files in {data_dir} (or MachineLearningCSV.zip), found {len(sources)}.")
        rng = np.random.default_rng(seed)
        parts = []
        for src in sources:
            df = _read(src, low_memory=False)
            df.columns = df.columns.str.strip()
            # Stratified thinning: keep the same share of benign and attack rows per file.
            keep = np.zeros(len(df), dtype=bool)
            for _, idx in df.groupby(df["Label"] != "BENIGN").indices.items():
                n = max(1, int(round(len(idx) * cic_read_fraction)))
                keep[rng.choice(idx, size=min(n, len(idx)), replace=False)] = True
            parts.append(df.loc[keep])
        df = pd.concat(parts, ignore_index=True)
        y = (df["Label"].astype(str).str.strip() != "BENIGN").astype(int).to_numpy()
        df = df.drop(columns=["Label"])
    else:
        frames = []
        for fname in spec["files"]:
            sources = _locate(data_dir, basename=fname)
            if not sources:
                raise FileNotFoundError(f"Could not find {fname} (or a zip holding it) in {data_dir}.")
            frames.append(_read(sources[0], low_memory=False))
        df = pd.concat(frames, ignore_index=True)
        y = df[spec["label"]].astype(int).to_numpy()
        df = df.drop(columns=[spec["label"]])

    month = df["month"].to_numpy() if name == "baf" else None
    df = df.drop(columns=[c for c in DROP_COLUMNS[name] if c in df.columns])

    # Infinite values appear in CIC flow-rate columns; rows with them are dropped (standard practice).
    num = df.select_dtypes(include=[np.number])
    bad = ~np.isfinite(num.to_numpy(dtype=float)).all(axis=1)
    if bad.any():
        df, y = df.loc[~bad].reset_index(drop=True), y[~bad]
        month = month[~bad] if month is not None else None
    return df, y, month


# --------------------------------------------------------------------------
# Preprocessing (fit on training normals only)
# --------------------------------------------------------------------------
@dataclass
class Preprocessor:
    """Frequency-encodes text columns, drops constant columns and maps every
    feature to a standard normal scale with a quantile transform."""
    seed: int = 0
    cat_maps: dict = field(default_factory=dict)
    keep: list = field(default_factory=list)
    medians: pd.Series | None = None
    qt: QuantileTransformer | None = None

    def _encode(self, df):
        df = df.copy()
        for c, m in self.cat_maps.items():
            df[c] = df[c].astype(str).map(m).fillna(0.0)
        return df.apply(pd.to_numeric, errors="coerce")

    def fit(self, df_train):
        self.cat_maps = {
            c: df_train[c].astype(str).value_counts(normalize=True).to_dict()
            for c in df_train.columns if not pd.api.types.is_numeric_dtype(df_train[c])
        }
        enc = self._encode(df_train)
        self.keep = [c for c in enc.columns if enc[c].nunique(dropna=True) > 1]
        enc = enc[self.keep]
        self.medians = enc.median()
        self.qt = QuantileTransformer(n_quantiles=min(1000, len(enc)), output_distribution="normal",
                                      subsample=100_000, random_state=self.seed)
        self.qt.fit(enc.fillna(self.medians).to_numpy(dtype=float))
        return self

    def transform(self, df):
        enc = self._encode(df)[self.keep].fillna(self.medians)
        return self.qt.transform(enc.to_numpy(dtype=float)).astype(np.float64)


# --------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------
@dataclass
class Split:
    name: str
    X_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: list
    explain_idx: np.ndarray   # rows of X_test that get explained (true anomalies)


def _test_sample(rng, normal_idx, anom_idx, n_test, contamination):
    n_anom = min(len(anom_idx), int(round(n_test * contamination)))
    n_norm = min(len(normal_idx), n_test - n_anom)
    return np.concatenate([rng.choice(normal_idx, n_norm, replace=False),
                           rng.choice(anom_idx, n_anom, replace=False)])


def make_split(name, df, y, n_train, n_test, contamination, n_explain, seed=0) -> Split:
    rng = np.random.default_rng(seed)
    normal = np.flatnonzero(y == 0)
    anom = np.flatnonzero(y == 1)
    rng.shuffle(normal)
    train_idx = normal[:min(n_train, len(normal) // 2)]
    test_idx = _test_sample(rng, normal[len(train_idx):], anom, n_test, contamination)

    pre = Preprocessor(seed=seed).fit(df.iloc[train_idx])
    X_train = pre.transform(df.iloc[train_idx])
    X_test = pre.transform(df.iloc[test_idx])
    y_test = y[test_idx]

    pos = np.flatnonzero(y_test == 1)
    explain_idx = np.sort(rng.choice(pos, size=min(n_explain, len(pos)), replace=False))
    return Split(name, X_train, X_test, y_test, list(pre.keep), explain_idx)


def make_drift_splits(df, y, month, train_months, test_months, n_train, n_test, contamination,
                      n_explain, seed=0):
    """Train on early months; build one test set per later month.

    Returns (X_train, feature_names, reference, per_month) where reference holds
    held-out anomalies from the training months (the explanation baseline) and
    per_month maps month -> (X_test, y_test, explain_idx).
    """
    rng = np.random.default_rng(seed)
    in_train = np.isin(month, train_months)
    normal_tr = np.flatnonzero(in_train & (y == 0))
    rng.shuffle(normal_tr)
    train_idx = normal_tr[:n_train]
    pre = Preprocessor(seed=seed).fit(df.iloc[train_idx])
    X_train = pre.transform(df.iloc[train_idx])

    anom_tr = np.flatnonzero(in_train & (y == 1))
    ref_idx = rng.choice(anom_tr, size=min(n_explain, len(anom_tr)), replace=False)
    X_ref = pre.transform(df.iloc[ref_idx])

    per_month = {}
    for m in test_months:
        idx_m = np.flatnonzero(month == m)
        t = _test_sample(rng, idx_m[y[idx_m] == 0], idx_m[y[idx_m] == 1], n_test, contamination)
        X_t, y_t = pre.transform(df.iloc[t]), y[t]
        pos = np.flatnonzero(y_t == 1)
        e = np.sort(rng.choice(pos, size=min(n_explain, len(pos)), replace=False))
        per_month[m] = (X_t, y_t, e)
    return X_train, list(pre.keep), X_ref, per_month


def add_noise_features(X_train, X_test, level, feature_names, seed=12345):
    """Append round(level * d) pure-noise columns drawn from N(0, 1).

    The noise is part of the data, so it is generated once per level with a
    fixed seed and is identical across every run at that level.
    """
    d = X_train.shape[1]
    k = int(round(level * d))
    if k == 0:
        return X_train, X_test, list(feature_names), np.array([], dtype=int)
    rng = np.random.default_rng(seed + k)
    Xtr = np.hstack([X_train, rng.standard_normal((len(X_train), k))])
    Xte = np.hstack([X_test, rng.standard_normal((len(X_test), k))])
    names = list(feature_names) + [f"noise_{i}" for i in range(k)]
    return Xtr, Xte, names, np.arange(d, d + k)
