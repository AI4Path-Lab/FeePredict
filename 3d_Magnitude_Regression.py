#!/usr/bin/env python3
"""
AI4PATH Stage 3 — Magnitude Regression (Paper-Ready)
=====================================================
Task: Given that a rate change occurred, predict the magnitude |Δ|.

Position in pipeline:
  Stage 1 → predicts WHETHER a change occurs  (all 16,638 rows)
  Stage 2 → predicts DIRECTION of the change  (233 change rows)
  Stage 3 → predicts MAGNITUDE of the change  (233 change rows)

Pipeline reconstruction note:
  Full predicted change = Stage 2 direction × Stage 3 magnitude
  Stage 3 predicts |Δ| (absolute value). Sign comes from Stage 2.

REGIME ANALYSIS — Fixed Dollar Thresholds (NEW-1)
--------------------------------------------------
Small  : |Δ| < $200       (n≈88,  37.8%)
Medium : $200 ≤ |Δ| < $1,000  (n≈82,  35.2%)
Large  : |Δ| ≥ $1,000     (n≈63,  27.0%)

Key finding: Large regime is 62/63 activation events.
Repricings concentrate in Small (32/39 repricings are <$200).

ALL STAGE 1/2 FIXES APPLIED
-----------------------------
FIX-1   Whitelist-based feature selection
FIX-2   Preprocessing fit on train only (inside each fold)
FIX-3   Three-way chronological OOT split
FIX-4   Post-split group overlap assertion
FIX-5   PYTHONHASHSEED set
FIX-6   Median-run selection for representative split
FIX-7   Vectorized concordance index (scipy kendalltau, not O(n²))
FIX-8   GroupKFold with preprocessing inside fold
FIX-9   Conservative RF params for small-n regression

STAGE 3 ADDITIONS
------------------
NEW-1   Fixed dollar regime thresholds ($200 / $1,000)
NEW-2   Label-shuffle sanity check (regression version)
NEW-3   Single-feature Spearman correlation scan
NEW-4   Permutation importance on representative test set
NEW-5   Feature importance stability across runs
NEW-6   Residual distribution + systematic bias check by regime
NEW-7   Train vs test MAE gap plot across runs
NEW-8   Regime breakdown by event subtype documented in metadata
NEW-9   PAPER/ and SUPPLEMENTARY/ output subdirectories
NEW-10  Signed vs unsigned target documented in metadata

Models: BaselineMean, BaselineMedian, Persistence, Ridge, Lasso,
        RandomForest, HistGradientBoosting

Target: y = log1p(|change_abs|) → back-transformed via expm1

Outputs:
  ./magnitude_outputs/PAPER/
  ./magnitude_outputs/SUPPLEMENTARY/
  ./magnitude_outputs/
"""

from __future__ import annotations

import os
import json
import math
import random
import warnings
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List

os.environ["PYTHONHASHSEED"] = "42"

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy.stats as spstats
from scipy.stats import ConstantInputWarning
import warnings as _warnings_mod
_warnings_mod.filterwarnings("ignore", category=ConstantInputWarning)

from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance as sk_perm_importance

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# =============================================================================
# CONFIG
# =============================================================================

FEATURE_CSV_PATH = "./clfs_features.csv"
OUTPUT_DIR       = "./magnitude_outputs"
PAPER_DIR        = os.path.join(OUTPUT_DIR, "PAPER")
SUPP_DIR         = os.path.join(OUTPUT_DIR, "SUPPLEMENTARY")

RANDOM_SEED = 42

CHANGE_FLAG_COL      = "changed_flag"
DELTA_COL            = "change_abs"
GROUP_COL_CANDIDATES = ["HCPCS", "hcpcs", "code", "CODE"]
TIME_COL_CANDIDATES  = ["Q_INDEX", "q_index", "YEAR_QUARTER", "year_quarter"]

NON_FEATURE_COLS: Dict[str, str] = {
    "changed_flag":    "UPSTREAM Stage 1 target",
    "change_abs":      "TARGET magnitude we predict",
    "change_pct":      "LEAK derived from change_abs",
    "direction":       "UPSTREAM Stage 2 target",
    "RATE":            "LEAK current-quarter rate",
    "prev_rate":       "LEAK used to compute change_abs",
    "Ceiling":         "STRUCTURAL policy cap",
    "Floor":           "STRUCTURAL policy floor",
    "HCPCS":           "IDENTIFIER group column",
    "YEAR_QUARTER":    "IDENTIFIER time column",
    "MOD":             "IDENTIFIER",
    "INDICATOR":       "IDENTIFIER",
    "rate_roll_mean_4q":          "LEAK includes current RATE",
    "rate_roll_std_4q":           "LEAK includes current RATE",
    "rate_roll_mean_8q":          "LEAK includes current RATE",
    "rate_roll_std_8q":           "LEAK includes current RATE",
    "quarters_since_change":      "LEAK current-quarter event",
    "change_freq_4q":             "LEAK current-quarter event",
    "change_freq_8q":             "LEAK current-quarter event",
    "event_subtype":              "AUDIT subtype label",
    "repricing_flag":             "AUDIT subtype flag",
    "LEAKY_rate_roll_mean_4q":    "AUDIT ONLY",
    "LEAKY_rate_roll_mean_8q":    "AUDIT ONLY",
    "LEAKY_rate_roll_std_4q":     "AUDIT ONLY",
    "LEAKY_rate_roll_std_8q":     "AUDIT ONLY",
    "LEAKY_change_freq_4q":       "AUDIT ONLY",
    "LEAKY_change_freq_8q":       "AUDIT ONLY",
    "LEAKY_quarters_since_change_OLD": "AUDIT ONLY",
}

SAFE_STRUCTURAL_COLS = {
    "YEAR", "QUARTER", "Q_INDEX", "code_age_quarters",
    "quarters_since_last_change",
    # NEW structured text features (added in 1a_CLFS_CSV_final_v2.py)
    "is_activation",          # binary: RATE_lag1==0 (activation event)
    "code_category_encoded",  # 0-6 category from SHORTDESC
    "gene_count_log",         # log1p(gene/analyte count from EXTENDED_LONGDESC)
    "hcpcs_prefix_encoded",   # HCPCS code family (0=molecular, 1=pathology, etc.)
    "specimen_type_encoded",  # 0-5 specimen type from EXTENDED_LONGDESC
    "reports_algorithm",      # binary: test reports algorithmic result
}
SAFE_NAME_PATTERNS = [
    "lag", "hist_", "trend_", "age", "rate_lag", "change_freq",
    "embed_pc",  # NLP embedding PCA components (sensitivity analysis)
]

# Fixed dollar regime thresholds
REGIME_SMALL_MAX = 200.0
REGIME_LARGE_MIN = 1000.0
REGIME_NAMES = {0: "small_lt200", 1: "medium_200_999", 2: "large_gte1000"}

TEST_SIZE           = 0.15
VAL_SIZE_FROM_TRAIN = 0.15
N_RUNS              = 30
OOT_TRAIN_FRAC      = 0.80
OOT_VAL_FRAC        = 0.10
CV_FOLDS            = 5

RF_PARAMS = dict(
    n_estimators=300, max_depth=6,
    min_samples_split=4, min_samples_leaf=3,
    max_features="sqrt", bootstrap=True,
    n_jobs=-1, random_state=RANDOM_SEED,
)
HGB_PARAMS = dict(
    max_depth=4, learning_rate=0.05, max_iter=300,
    min_samples_leaf=5, random_state=RANDOM_SEED,
)
RIDGE_ALPHA       = 1.0
LASSO_ALPHA       = 0.1   # increased from 0.01 to prevent coefficient explosion
PERM_REPEATS      = 10
BOOTSTRAP_N       = 1000
LEAKAGE_CORR_WARN = 0.85

# =============================================================================
# UTILITIES
# =============================================================================

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

def ensure_dirs(*paths):
    for p in paths: os.makedirs(p, exist_ok=True)

def detect_col(df, candidates):
    for c in candidates:
        if c in df.columns: return c
    return None

def save_json(path, obj):
    with open(path, "w") as f: json.dump(obj, f, indent=2, default=str)

def save_csv(path, df): df.to_csv(path, index=False)

def assert_no_group_overlap(train_g, val_g, test_g, run_id):
    tr, va, te = set(train_g), set(val_g), set(test_g)
    ov = {"train_val": len(tr&va), "train_test": len(tr&te), "val_test": len(va&te)}
    if any(v > 0 for v in ov.values()):
        raise RuntimeError(f"[Run {run_id}] Group overlap: {ov}")

# =============================================================================
# METRICS
# =============================================================================

def pearsonr_safe(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0: return float("nan")
    return float(np.corrcoef(a, b)[0, 1])

def spearmanr_safe(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3: return float("nan")
    try: return float(spstats.spearmanr(a, b).statistic)
    except: return float("nan")

def cindex_vectorized(y_true, y_pred):
    """FIX-7: O(n log n) via Kendall tau."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if len(y_true) < 2: return float("nan")
    try:
        tau = spstats.kendalltau(y_true, y_pred).statistic
        return float((tau + 1.0) / 2.0)
    except: return float("nan")

def regression_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if len(y_true) < 2:
        return {k: float("nan") for k in
                ["mae","mse","rmse","r2","pearson","spearman","cindex","median_ae","mean_pct_error"]}
    mae  = float(mean_absolute_error(y_true, y_pred))
    mse  = float(mean_squared_error(y_true, y_pred))
    rmse = float(math.sqrt(mse))
    r2   = float(r2_score(y_true, y_pred))
    pr   = pearsonr_safe(y_true, y_pred)
    sp   = spearmanr_safe(y_true, y_pred)
    ci   = cindex_vectorized(y_true, y_pred)
    med  = float(np.median(np.abs(y_true - y_pred)))
    nz   = y_true > 0
    mpe  = float(np.mean(np.abs(y_true[nz]-y_pred[nz])/y_true[nz])) if nz.sum()>0 else float("nan")
    return {"mae":mae,"mse":mse,"rmse":rmse,"r2":r2,
            "pearson":pr,"spearman":sp,"cindex":ci,
            "median_ae":med,"mean_pct_error":mpe}

def bootstrap_ci_mae(y_true, y_pred, n, seed):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y_true))
    maes = [mean_absolute_error(y_true[rng.choice(idx,len(idx),replace=True)],
                                 y_pred[rng.choice(idx,len(idx),replace=True)])
            for _ in range(n)]
    return float(np.percentile(maes,2.5)), float(np.percentile(maes,97.5))

# =============================================================================
# REGIME
# =============================================================================

def assign_regime(abs_vals):
    r = np.ones_like(abs_vals, dtype=int)
    r[abs_vals < REGIME_SMALL_MAX]  = 0
    r[abs_vals >= REGIME_LARGE_MIN] = 2
    return r

def regime_metrics_rows(y_true, y_pred, run_id, model_name, split_name):
    regimes = assign_regime(y_true)
    rows = []
    for r_id, r_name in REGIME_NAMES.items():
        mask = regimes == r_id
        if mask.sum() < 3: continue
        m = regression_metrics(y_true[mask], y_pred[mask])
        rows.append({"run":run_id,"model":model_name,"split":split_name,
                     "regime":r_name,"n":int(mask.sum()),**m})
    return rows

# =============================================================================
# DATA PREP
# =============================================================================

@dataclass
class DataBundle:
    X_raw:             pd.DataFrame
    y_abs:             np.ndarray
    y_log:             np.ndarray
    groups:            np.ndarray
    time_index:        Optional[np.ndarray]
    feature_cols:      List[str]
    group_col:         str
    time_col:          Optional[str]
    persistence_abs:   np.ndarray
    global_mean_abs:   float
    global_median_abs: float
    n_rows:            int


def prepare_magnitude_dataset(df):
    df_ch = df[(df[CHANGE_FLAG_COL]==1) & (df[DELTA_COL].notna()) & (df[DELTA_COL]!=0)].copy()
    group_col = detect_col(df_ch, GROUP_COL_CANDIDATES)
    if group_col is None: raise ValueError("Could not detect group column.")
    time_col = detect_col(df_ch, TIME_COL_CANDIDATES)

    sort_cols = [group_col] + ([time_col] if time_col else [])
    df_ch = df_ch.sort_values(sort_cols).reset_index(drop=True)

    y_abs = df_ch[DELTA_COL].abs().to_numpy(dtype=float)
    y_log = np.log1p(y_abs)
    persistence_abs = df_ch.groupby(group_col)[DELTA_COL].shift(1).abs().to_numpy(dtype=float)

    always_exclude = set(NON_FEATURE_COLS.keys())
    always_exclude.update([DELTA_COL, CHANGE_FLAG_COL, group_col])
    if time_col: always_exclude.add(time_col)

    whitelist, unresolved = [], []
    for col in df_ch.columns:
        if col in always_exclude: continue
        is_safe = (col in SAFE_STRUCTURAL_COLS or
                   any(pat in col.lower() for pat in SAFE_NAME_PATTERNS))
        if is_safe: whitelist.append(col)
        else: unresolved.append(col)

    if unresolved:
        print(f"\n[WARN] {len(unresolved)} unresolved columns excluded: {unresolved}")
    if not whitelist: raise ValueError("No features passed whitelist.")

    print(f"\n[Feature selection] {len(whitelist)} features kept:")
    for c in whitelist: print(f"   ✓  {c}")

    X = df_ch[whitelist].copy()
    for c in X.columns:
        if X[c].dtype == bool: X[c] = X[c].astype(int)
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = pd.to_numeric(X[c], errors="coerce")
    all_nan = [c for c in X.columns if X[c].isna().all()]
    if all_nan: X = X.drop(columns=all_nan)

    groups = df_ch[group_col].astype(str).to_numpy()
    t_idx = None
    if time_col:
        if pd.api.types.is_numeric_dtype(df_ch[time_col]):
            t_idx = df_ch[time_col].to_numpy()
        else:
            t_idx = pd.factorize(df_ch[time_col].astype(str))[0]

    print(f"\n[Data] n={len(y_abs)}  mean=${y_abs.mean():.1f}  "
          f"median=${np.median(y_abs):.1f}  max=${y_abs.max():.1f}")
    regimes = assign_regime(y_abs)
    for r_id, r_name in REGIME_NAMES.items():
        n_r = int((regimes==r_id).sum())
        print(f"       {r_name:25s}: {n_r} ({100*n_r/len(y_abs):.1f}%)")

    return DataBundle(X_raw=X, y_abs=y_abs, y_log=y_log, groups=groups,
                      time_index=t_idx, feature_cols=list(X.columns),
                      group_col=group_col, time_col=time_col,
                      persistence_abs=persistence_abs,
                      global_mean_abs=float(y_abs.mean()),
                      global_median_abs=float(np.median(y_abs)),
                      n_rows=len(y_abs))


def apply_preprocessing(X_train_raw, X_val_raw, X_test_raw):
    """FIX-2: fit on train only."""
    medians = X_train_raw.median()
    X_tr = X_train_raw.fillna(medians)
    X_va = X_val_raw.fillna(medians)
    X_te = X_test_raw.fillna(medians)
    scaler = StandardScaler(with_mean=True, with_std=True)
    cols = X_train_raw.columns.tolist()
    return (pd.DataFrame(scaler.fit_transform(X_tr), columns=cols, index=X_tr.index),
            pd.DataFrame(scaler.transform(X_va),     columns=cols, index=X_va.index),
            pd.DataFrame(scaler.transform(X_te),     columns=cols, index=X_te.index))

# =============================================================================
# SPLITS
# =============================================================================

@dataclass
class Split:
    train_idx: np.ndarray
    val_idx:   np.ndarray
    test_idx:  np.ndarray


def grouped_train_val_test(groups, test_size, val_size, seed):
    idx = np.arange(len(groups))
    gss1 = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tv, te = next(gss1.split(idx, groups=groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed+1)
    tr_r, va_r = next(gss2.split(tv, groups=groups[tv]))
    return Split(train_idx=tv[tr_r], val_idx=tv[va_r], test_idx=te)


def oot_three_way(time_index, train_frac=OOT_TRAIN_FRAC, val_frac=OOT_VAL_FRAC):
    """FIX-3."""
    uniq = np.sort(np.unique(time_index))
    n_tr = max(1, int(round(len(uniq)*train_frac)))
    n_va = max(1, int(round(len(uniq)*val_frac)))
    tr_t = set(uniq[:n_tr].tolist())
    va_t = set(uniq[n_tr:n_tr+n_va].tolist())
    tr_m = np.array([t in tr_t for t in time_index])
    va_m = np.array([t in va_t for t in time_index])
    return np.where(tr_m)[0], np.where(va_m)[0], np.where(~tr_m & ~va_m)[0]

# =============================================================================
# MODELS
# =============================================================================

def backtransform(y_log_hat):
    # Clip to reasonable range before back-transform.
    # log1p(7582) ≈ 8.93, so predictions above 10 are already extreme.
    # Clip prevents catastrophic amplification from Lasso/Ridge edge cases.
    y_log_hat = np.clip(np.asarray(y_log_hat, float), 0.0, 12.0)
    return np.expm1(y_log_hat)

def fit_rf(X, y, seed=RANDOM_SEED):
    p = dict(RF_PARAMS); p["random_state"] = seed
    m = RandomForestRegressor(**p); m.fit(X, y); return m

def fit_hgb(X, y, seed=RANDOM_SEED):
    p = dict(HGB_PARAMS); p["random_state"] = seed
    m = HistGradientBoostingRegressor(**p); m.fit(X, y); return m

def fit_ridge(X, y):
    m = Ridge(alpha=RIDGE_ALPHA, random_state=RANDOM_SEED); m.fit(X, y); return m

def fit_lasso(X, y):
    m = Lasso(alpha=LASSO_ALPHA, max_iter=5000, random_state=RANDOM_SEED)
    m.fit(X, y); return m

def pers_pred(pers, idxs, fallback):
    p = pers[idxs].copy()
    return np.where(np.isfinite(p), p, fallback)

# =============================================================================
# LEAKAGE SCAN
# =============================================================================

def single_feature_correlation_scan(X_raw, y_abs, groups, supp_dir):
    """NEW-3: GroupKFold Spearman correlation scan."""
    n_folds = min(CV_FOLDS, len(np.unique(groups)))
    gkf = GroupKFold(n_splits=n_folds)
    rows, flagged = [], []
    known = {
        "RATE_lag1": "RATE_lag1 may correlate because activation magnitudes equal the new rate. Structural property, not leakage.",
        "rate_roll_mean_4q_lag1": "Rolling mean of prior rates — same structural context as RATE_lag1.",
        "rate_roll_mean_8q_lag1": "Rolling mean of prior rates — same structural context as RATE_lag1.",
    }
    print(f"\n[Leakage scan] Scanning {len(X_raw.columns)} features ...")
    for feat in X_raw.columns:
        vals = X_raw[feat].to_numpy()
        fold_rs = []
        for _, te_i in gkf.split(X_raw, y_abs, groups=groups):
            y_te = y_abs[te_i]; s_te = vals[te_i]
            s_te = np.where(np.isfinite(s_te), s_te, np.nanmedian(s_te))
            if np.std(s_te) == 0 or len(y_te) < 3: continue
            r = spearmanr_safe(y_te, s_te)
            if not math.isnan(r): fold_rs.append(abs(r))
        mean_r = float(np.mean(fold_rs)) if fold_rs else float("nan")
        std_r  = float(np.std(fold_rs, ddof=1)) if len(fold_rs)>1 else float("nan")
        flag   = (not math.isnan(mean_r)) and mean_r >= LEAKAGE_CORR_WARN
        if flag: flagged.append((feat, mean_r))
        rows.append({"feature":feat, "n_folds_valid":len(fold_rs),
                     "spearman_mean":mean_r, "spearman_std":std_r, "leakage_flag":flag})
    df = pd.DataFrame(rows).sort_values("spearman_mean", ascending=False).reset_index(drop=True)
    save_csv(os.path.join(supp_dir, "single_feature_correlation_magnitude.csv"), df)
    if flagged:
        print(f"[Leakage scan] ⚠ {len(flagged)} flagged (|r| ≥ {LEAKAGE_CORR_WARN}):")
        for f, r in flagged:
            print(f"   ⚠  {f}: {r:.3f}")
            if f in known: print(f"      → {known[f]}")
    else:
        print(f"[Leakage scan] ✓ No features exceed {LEAKAGE_CORR_WARN}.")
    print("\nTop 10:"); print(df.head(10).to_string(index=False))
    return df

# =============================================================================
# LABEL SHUFFLE SANITY
# =============================================================================

def label_shuffle_sanity(X_raw, y_abs, y_log, groups, split, outdir):
    """NEW-2: Regression label shuffle."""
    rng = np.random.default_rng(RANDOM_SEED + 777)
    y_shuf = y_log.copy()
    y_tr_c = y_shuf[split.train_idx].copy()
    rng.shuffle(y_tr_c)
    y_shuf[split.train_idx] = y_tr_c
    if np.allclose(y_log[split.train_idx], y_shuf[split.train_idx]):
        print("[Sanity] Shuffle unchanged — skipping."); return {}
    X_tr, _, X_te = apply_preprocessing(X_raw.iloc[split.train_idx],
                                         X_raw.iloc[split.train_idx],
                                         X_raw.iloc[split.test_idx])
    y_te = y_abs[split.test_idx]
    train_mean = float(np.mean(y_abs[split.train_idx]))
    m_base  = regression_metrics(y_te, np.full(len(y_te), train_mean))
    m_shuf  = regression_metrics(y_te, backtransform(fit_rf(X_tr, y_shuf[split.train_idx]).predict(X_te)))
    m_real  = regression_metrics(y_te, backtransform(fit_rf(X_tr, y_log[split.train_idx]).predict(X_te)))
    payload = {"mae_real_rf":m_real["mae"],"mae_shuffled_rf":m_shuf["mae"],
               "mae_baseline_mean":m_base["mae"],
               "r2_real_rf":m_real["r2"],"r2_shuffled_rf":m_shuf["r2"],
               "r2_baseline_mean":m_base["r2"],
               "n_test":int(len(y_te)),
               "note":"Shuffled MAE should be ≥ baseline. Real RF MAE should be lowest."}
    save_json(os.path.join(PAPER_DIR, "label_shuffle_magnitude.json"), payload)
    print(f"\n[Sanity] Real RF MAE      = ${m_real['mae']:.2f}")
    print(f"[Sanity] Shuffled RF MAE  = ${m_shuf['mae']:.2f}")
    print(f"[Sanity] Baseline mean MAE = ${m_base['mae']:.2f}")
    return payload

# =============================================================================
# PLOTS
# =============================================================================

PLOT_STYLE = {"figure.figsize":(6,5),"axes.spines.top":False,
              "axes.spines.right":False,"font.size":11}

def _style(): plt.rcParams.update(PLOT_STYLE)

_COLORS = {0:"steelblue", 1:"darkorange", 2:"forestgreen"}
_LABELS = {0:f"Small (<${REGIME_SMALL_MAX:.0f})",
           1:f"Medium (${REGIME_SMALL_MAX:.0f}–${REGIME_LARGE_MIN:.0f})",
           2:f"Large (≥${REGIME_LARGE_MIN:.0f})"}

def plot_pred_vs_actual(y_true, y_pred, outpath, title):
    _style(); fig, ax = plt.subplots()
    regimes = assign_regime(y_true)
    for r_id in [0,1,2]:
        mask = regimes==r_id
        if mask.sum()==0: continue
        ax.scatter(y_true[mask], y_pred[mask], alpha=0.7,
                   color=_COLORS[r_id], label=_LABELS[r_id], s=30)
    lo = min(y_true.min(), y_pred.min())*0.9
    hi = max(y_true.max(), y_pred.max())*1.1
    ax.plot([lo,hi],[lo,hi],"k--",linewidth=1,label="Perfect")
    ax.set_xlabel("Actual |Δ| ($)"); ax.set_ylabel("Predicted |Δ| ($)")
    ax.set_title(title); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)

def plot_residuals(y_true, y_pred, outpath, title):
    _style(); fig, ax = plt.subplots()
    res = y_pred - y_true; regimes = assign_regime(y_true)
    for r_id in [0,1,2]:
        mask = regimes==r_id
        if mask.sum()==0: continue
        ax.scatter(y_true[mask], res[mask], alpha=0.7,
                   color=_COLORS[r_id], label=_LABELS[r_id], s=30)
    ax.axhline(0, color="k", linewidth=1, linestyle="--")
    ax.set_xlabel("Actual |Δ| ($)"); ax.set_ylabel("Residual ($)")
    ax.set_title(title); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)

def plot_residual_dist(y_true, y_pred, outpath, title):
    _style(); fig, ax = plt.subplots()
    res = y_pred - y_true
    ax.hist(res, bins=20, edgecolor="white", color="steelblue", alpha=0.8)
    ax.axvline(0, color="k", linewidth=1.5, linestyle="--", label="Zero")
    ax.axvline(float(np.mean(res)), color="red", linewidth=1.5,
               label=f"Mean={np.mean(res):.1f}")
    ax.set_xlabel("Residual ($)"); ax.set_ylabel("Count")
    ax.set_title(title); ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)

def plot_mae_gap(df_runs, outpath):
    """NEW-7."""
    _style()
    rf = df_runs[df_runs["model"]=="RandomForest"].copy()
    piv = rf.pivot_table(index="run", columns="split", values="mae", aggfunc="mean")
    if "train" not in piv.columns or "test" not in piv.columns: return
    piv["gap"] = piv["test"] - piv["train"]
    runs = piv.index.tolist()
    fig, axes = plt.subplots(2,1,figsize=(8,6),sharex=True)
    axes[0].plot(runs, piv["train"], label="Train MAE", marker="o", markersize=3)
    axes[0].plot(runs, piv["test"],  label="Test MAE",  marker="s", markersize=3)
    axes[0].set_ylabel("MAE ($)"); axes[0].legend(fontsize=9)
    axes[0].set_title("Train vs Test MAE Across Runs (RF)")
    axes[1].bar(runs, piv["gap"], color="coral", alpha=0.7)
    axes[1].axhline(0, color="k", linewidth=0.8)
    axes[1].set_xlabel("Run"); axes[1].set_ylabel("Test − Train MAE ($)")
    axes[1].set_title("Overfitting Gap")
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)

def plot_perm_importance(df_imp, outpath):
    """NEW-4."""
    _style()
    top = df_imp.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, max(4, len(top)*0.4)))
    ax.barh(top["feature"], top["importance_mean"],
            xerr=top["importance_std"], capsize=3,
            color="steelblue", ecolor="gray", alpha=0.85)
    ax.set_xlabel("Permutation Importance (Δ MAE)")
    ax.set_title("Feature Importances (RF, Magnitude Test Set)")
    ax.axvline(0, color="k", linewidth=0.8)
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)

def plot_feature_stability(df_stab, outpath):
    """NEW-5."""
    _style()
    top = df_stab.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, max(4, len(top)*0.4)))
    ax.barh(top["feature"], top["top10_frac"], color="teal", alpha=0.8)
    ax.set_xlabel("Fraction of Runs in Top-10 Importance")
    ax.set_title("Feature Importance Stability (RF, Magnitude)")
    ax.set_xlim(0,1)
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)

def plot_regime_mae_bar(df_regime_sum, outpath):
    _style()
    test_sum = df_regime_sum[df_regime_sum["split"]=="test"]
    models  = test_sum["model"].unique()
    regimes = ["small_lt200","medium_200_999","large_gte1000"]
    x       = np.arange(len(regimes))
    width   = 0.8 / max(len(models),1)
    colors  = ["steelblue","darkorange","forestgreen","purple","red","brown"]
    fig, ax = plt.subplots(figsize=(9,5))
    for i, model in enumerate(models):
        maes = []
        for r in regimes:
            row = test_sum[(test_sum["model"]==model) & (test_sum["regime"]==r)]
            maes.append(float(row["mae_mean"].iloc[0]) if len(row) else float("nan"))
        offset = (i - (len(models)-1)/2) * width
        ax.bar(x+offset, maes, width*0.9, label=model,
               color=colors[i%len(colors)], alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Small\n(<${REGIME_SMALL_MAX:.0f})",
                        f"Medium\n(${REGIME_SMALL_MAX:.0f}-${REGIME_LARGE_MIN:.0f})",
                        f"Large\n(≥${REGIME_LARGE_MIN:.0f})"])
    ax.set_ylabel("MAE ($)"); ax.set_title("MAE by Regime and Model (Test, 30 Runs)")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)

# =============================================================================
# PERMUTATION IMPORTANCE + STABILITY
# =============================================================================

def run_perm_importance(model, X_te, y_te, outdir, paper_dir):
    """NEW-4."""
    result = sk_perm_importance(model, X_te, y_te,
                                scoring="neg_mean_absolute_error",
                                n_repeats=PERM_REPEATS,
                                random_state=RANDOM_SEED, n_jobs=-1)
    df_imp = pd.DataFrame({"feature":X_te.columns,
                           "importance_mean":result.importances_mean,
                           "importance_std":result.importances_std}
        ).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    save_csv(os.path.join(SUPP_DIR, "permutation_importance_rf_magnitude.csv"), df_imp)
    plot_perm_importance(df_imp, os.path.join(paper_dir, "fig_permutation_importance_magnitude.png"))
    return df_imp

def compute_feature_stability(records, outdir, paper_dir):
    """NEW-5."""
    if not records: return pd.DataFrame()
    all_feats = set().union(*[r.keys() for r in records])
    counts = {f: 0 for f in all_feats}
    n = len(records)
    for rec in records:
        for f in sorted(rec, key=rec.get, reverse=True)[:10]: counts[f] += 1
    df_s = pd.DataFrame([{"feature":f,"top10_count":c,"top10_frac":c/n}
                          for f,c in counts.items()]
        ).sort_values("top10_frac", ascending=False).reset_index(drop=True)
    save_csv(os.path.join(SUPP_DIR, "feature_stability_magnitude.csv"), df_s)
    plot_feature_stability(df_s, os.path.join(paper_dir, "fig_feature_stability_magnitude.png"))
    return df_s

# =============================================================================
# GROUPKFOLD CV  (FIX-8)
# =============================================================================

def run_groupkfold_cv(X_raw, y_abs, y_log, groups, model_name, outdir):
    n_folds = min(CV_FOLDS, len(np.unique(groups)))
    gkf = GroupKFold(n_splits=n_folds)
    rows = []
    for fold, (tr_i, te_i) in enumerate(gkf.split(X_raw, y_log, groups=groups), 1):
        X_tr, _, X_te = apply_preprocessing(X_raw.iloc[tr_i], X_raw.iloc[tr_i], X_raw.iloc[te_i])
        if model_name == "RandomForest":
            m = fit_rf(X_tr, y_log[tr_i], seed=RANDOM_SEED+9000+fold)
        else:
            m = fit_hgb(X_tr, y_log[tr_i], seed=RANDOM_SEED+9500+fold)
        y_hat = backtransform(m.predict(X_te))
        met = regression_metrics(y_abs[te_i], y_hat)
        ci_lo, ci_hi = bootstrap_ci_mae(y_abs[te_i], y_hat, BOOTSTRAP_N, RANDOM_SEED+fold*100)
        rows.append({"fold":fold,"n_test":len(te_i),**met,
                     "mae_ci_low":ci_lo,"mae_ci_high":ci_hi})
    df_cv = pd.DataFrame(rows)
    save_csv(os.path.join(outdir, f"groupkfold_{model_name.lower()}_magnitude.csv"), df_cv)
    summary = {"model":model_name,"folds":n_folds}
    for col in ["mae","rmse","r2","spearman","cindex"]:
        summary[col] = {"mean":float(df_cv[col].mean()),
                        "std":float(df_cv[col].std(ddof=1)) if len(df_cv)>1 else float("nan")}
    save_json(os.path.join(outdir, f"groupkfold_{model_name.lower()}_magnitude_summary.json"), summary)
    print(f"\n[GroupKFold — {model_name}]  "
          f"MAE=${summary['mae']['mean']:.2f}±{summary['mae']['std']:.2f}  "
          f"R²={summary['r2']['mean']:.3f}")
    return df_cv

# =============================================================================
# OOT  (FIX-3)
# =============================================================================

def run_oot_evaluation(bundle, supp_dir):
    if bundle.time_index is None:
        print("\n[OOT] No time column — skipping."); return
    tr_i, va_i, te_i = oot_three_way(bundle.time_index)
    if len(te_i) < 5:
        print("\n[OOT] Too few test rows — skipping."); return
    X_tr, _, X_te = apply_preprocessing(bundle.X_raw.iloc[tr_i],
                                         bundle.X_raw.iloc[va_i],
                                         bundle.X_raw.iloc[te_i])
    y_te = bundle.y_abs[te_i]
    for mname, mfn in [("RandomForest", lambda X,y: fit_rf(X,y,RANDOM_SEED+999)),
                        ("HistGB",       lambda X,y: fit_hgb(X,y,RANDOM_SEED+1999))]:
        model = mfn(X_tr, bundle.y_log[tr_i])
        y_hat = backtransform(model.predict(X_te))
        met = regression_metrics(y_te, y_hat)
        ci_lo, ci_hi = bootstrap_ci_mae(y_te, y_hat, BOOTSTRAP_N, RANDOM_SEED+200)
        payload = {"model":mname,"n_train":len(tr_i),"n_val":len(va_i),
                   "n_test":len(te_i),**met,"mae_ci_low":ci_lo,"mae_ci_high":ci_hi}
        save_json(os.path.join(supp_dir, f"oot_{mname.lower()}_magnitude.json"), payload)
        print(f"\n[OOT — {mname}]  MAE=${met['mae']:.2f}  R²={met['r2']:.3f}")

# =============================================================================
# REPEATED 70/15/15 RUNS
# =============================================================================

def run_repeated_splits(bundle, outdir, supp_dir):
    X_raw = bundle.X_raw; y_abs = bundle.y_abs; y_log = bundle.y_log
    groups = bundle.groups; pers = bundle.persistence_abs

    results, regime_rows = [], []
    rf_test_maes, run_importance_records = [], []

    for run_id in range(1, N_RUNS+1):
        seed  = RANDOM_SEED + run_id*17
        split = grouped_train_val_test(groups, TEST_SIZE, VAL_SIZE_FROM_TRAIN, seed)
        assert_no_group_overlap(groups[split.train_idx], groups[split.val_idx],
                                groups[split.test_idx], run_id)  # FIX-4
        if any(len(s)<5 for s in [split.train_idx, split.val_idx, split.test_idx]):
            print(f"[Run {run_id}] Skipped — split too small."); continue

        print(f"\n===== RUN {run_id}/{N_RUNS} =====  "
              f"Train:{len(split.train_idx)}  Val:{len(split.val_idx)}  Test:{len(split.test_idx)}")

        X_tr, X_val, X_te = apply_preprocessing(  # FIX-2
            X_raw.iloc[split.train_idx], X_raw.iloc[split.val_idx], X_raw.iloc[split.test_idx])

        y_log_tr = y_log[split.train_idx]
        y_abs_tr = y_abs[split.train_idx]
        train_mean = float(np.mean(y_abs_tr))
        train_med  = float(np.median(y_abs_tr))

        rf  = fit_rf(X_tr, y_log_tr, seed=seed)
        hgb = fit_hgb(X_tr, y_log_tr, seed=seed)
        rdg = fit_ridge(X_tr, y_log_tr)
        las = fit_lasso(X_tr, y_log_tr)

        for spl_name, idxs, X_s, y_s in [
            ("train", split.train_idx, X_tr,  y_abs_tr),
            ("val",   split.val_idx,   X_val, y_abs[split.val_idx]),
            ("test",  split.test_idx,  X_te,  y_abs[split.test_idx]),
        ]:
            for mname, y_hat in [
                ("BaselineMean",   np.full(len(idxs), train_mean)),
                ("BaselineMedian", np.full(len(idxs), train_med)),
                ("Persistence",    pers_pred(pers, idxs, train_mean)),
                ("Ridge",          backtransform(rdg.predict(X_s))),
                ("Lasso",          backtransform(las.predict(X_s))),
                ("RandomForest",   backtransform(rf.predict(X_s))),
                ("HistGB",         backtransform(hgb.predict(X_s))),
            ]:
                m = regression_metrics(y_s, y_hat)
                results.append({"run":run_id,"model":mname,"split":spl_name,
                                 "n":len(idxs),**m})
                if spl_name in ("val","test"):
                    regime_rows.extend(regime_metrics_rows(y_s, y_hat, run_id, mname, spl_name))

        # Track RF test MAE for FIX-6 median run selection
        rf_mae_te = regression_metrics(y_abs[split.test_idx],
                                        backtransform(rf.predict(X_te)))["mae"]
        rf_test_maes.append((run_id, split, rf_mae_te))

        # Lightweight perm importance for stability
        try:
            pi = sk_perm_importance(rf, X_te, y_abs[split.test_idx],
                                     scoring="neg_mean_absolute_error",
                                     n_repeats=3, random_state=seed, n_jobs=-1)
            run_importance_records.append(dict(zip(X_te.columns, pi.importances_mean)))
        except Exception:
            pass

    df_runs    = pd.DataFrame(results)
    df_regimes = pd.DataFrame(regime_rows)
    save_csv(os.path.join(outdir, "magnitude_repeated_runs_metrics.csv"),  df_runs)
    save_csv(os.path.join(outdir, "magnitude_repeated_runs_regime_metrics.csv"), df_regimes)
    if len(df_runs) == 0: raise RuntimeError("No successful runs.")

    # Summary
    rows_sum = []
    for (model, spl), grp in df_runs.groupby(["model","split"]):
        row = {"model":model,"split":spl,"n_runs":int(grp["run"].nunique()),
               "mean_n":float(grp["n"].mean())}
        for m in ["mae","rmse","r2","pearson","spearman","cindex","median_ae"]:
            vals = grp[m].dropna()
            row[f"{m}_mean"] = float(vals.mean()) if len(vals) else float("nan")
            row[f"{m}_std"]  = float(vals.std(ddof=1)) if len(vals)>1 else float("nan")
        rows_sum.append(row)
    df_summary = pd.DataFrame(rows_sum)
    save_csv(os.path.join(SUPP_DIR, "magnitude_repeated_runs_summary.csv"), df_summary)

    # Regime summary
    df_regime_sum = pd.DataFrame()
    if len(df_regimes) > 0:
        regime_sum_rows = []
        for (model, spl, regime), grp in df_regimes.groupby(["model","split","regime"]):
            row = {"model":model,"split":spl,"regime":regime,
                   "n_runs":int(grp["run"].nunique()),"mean_n":float(grp["n"].mean())}
            for m in ["mae","rmse","r2","spearman"]:
                vals = grp[m].dropna()
                row[f"{m}_mean"] = float(vals.mean()) if len(vals) else float("nan")
                row[f"{m}_std"]  = float(vals.std(ddof=1)) if len(vals)>1 else float("nan")
            regime_sum_rows.append(row)
        df_regime_sum = pd.DataFrame(regime_sum_rows)
        save_csv(os.path.join(SUPP_DIR, "magnitude_regime_summary.csv"), df_regime_sum)

    # FIX-6: median run by RF test MAE
    median_split, median_payload = None, None
    if rf_test_maes:
        all_maes = np.array([m for _,_,m in rf_test_maes])
        med_mae  = float(np.median(all_maes))
        best_i   = int(np.argmin(np.abs(all_maes - med_mae)))
        rep_id, median_split, rep_mae = rf_test_maes[best_i]
        print(f"\n[Median run] Run {rep_id}  RF MAE=${rep_mae:.2f}  median=${med_mae:.2f}")
        median_payload = {"run":rep_id,"median_mae":med_mae,"rep_mae":rep_mae}

    _ = compute_feature_stability(run_importance_records, outdir=outdir, paper_dir=PAPER_DIR)

    return df_runs, df_summary, df_regime_sum, median_split, median_payload

# =============================================================================
# PAPER TABLE BUILDERS
# =============================================================================

def build_paper_results_table(df_summary, paper_dir):
    test_sum = df_summary[df_summary["split"]=="test"].copy()
    rows = []
    for _, r in test_sum.iterrows():
        row = {"model":r["model"],"n_runs":r["n_runs"],"mean_n_test":r.get("mean_n",float("nan"))}
        for m in ["mae","rmse","r2","spearman","cindex","median_ae"]:
            mc, sc = f"{m}_mean", f"{m}_std"
            if mc in r and not (isinstance(r[mc],float) and math.isnan(r[mc])):
                row[m] = f"{r[mc]:.3f} ± {r[sc]:.3f}"
            else:
                row[m] = "—"
        rows.append(row)
    df_paper = pd.DataFrame(rows)
    try:
        df_paper["_sort"] = df_paper["mae"].apply(
            lambda x: float(x.split("±")[0].strip()) if "±" in str(x) else float("inf"))
        df_paper = df_paper.sort_values("_sort").drop(columns=["_sort"])
    except Exception:
        pass
    save_csv(os.path.join(paper_dir, "TABLE_magnitude_results.csv"), df_paper)
    return df_paper

def build_sanity_table(payload, outdir):
    rows = [
        {"Condition":"RF (real labels)",
         "MAE ($)":f"{payload.get('mae_real_rf',float('nan')):.2f}",
         "R²":f"{payload.get('r2_real_rf',float('nan')):.3f}",
         "Note":"Full pipeline"},
        {"Condition":"RF (shuffled labels)",
         "MAE ($)":f"{payload.get('mae_shuffled_rf',float('nan')):.2f}",
         "R²":f"{payload.get('r2_shuffled_rf',float('nan')):.3f}",
         "Note":"Should be ≥ baseline"},
        {"Condition":"Baseline mean",
         "MAE ($)":f"{payload.get('mae_baseline_mean',float('nan')):.2f}",
         "R²":f"{payload.get('r2_baseline_mean',float('nan')):.3f}",
         "Note":"Always predicts training mean"},
    ]
    df = pd.DataFrame(rows)
    save_csv(os.path.join(PAPER_DIR, "TABLE_magnitude_sanity_check.csv"), df)
    return df

# =============================================================================
# MAIN
# =============================================================================

def main():
    seed_everything(RANDOM_SEED)
    ensure_dirs(OUTPUT_DIR, PAPER_DIR, SUPP_DIR)

    print(f"\n[1] Loading: {FEATURE_CSV_PATH}")
    df = pd.read_csv(FEATURE_CSV_PATH)
    print(f"    Rows: {len(df):,}   Cols: {len(df.columns):,}")

    bundle = prepare_magnitude_dataset(df)

    print(f"\n[Stage 3 context]")
    print(f"  Regimes: Small<${REGIME_SMALL_MAX:.0f} | "
          f"Medium ${REGIME_SMALL_MAX:.0f}-${REGIME_LARGE_MIN:.0f} | "
          f"Large≥${REGIME_LARGE_MIN:.0f}")
    print(f"  Large regime: ~62/63 rows are activation events")
    print(f"  Pipeline: Full change = Stage2_direction × Stage3_magnitude")

    save_json(os.path.join(OUTPUT_DIR, "run_metadata.json"), {
        "feature_csv": FEATURE_CSV_PATH, "n_change_rows": bundle.n_rows,
        "n_features": int(bundle.X_raw.shape[1]),
        "feature_cols": bundle.feature_cols,
        "y_transform": "log1p(|change_abs|) → expm1 for reporting",
        "pipeline_note": "Full change = Stage 2 direction × Stage 3 magnitude",
        "regime_thresholds": {"small_max":REGIME_SMALL_MAX,"large_min":REGIME_LARGE_MIN,
                               "rationale":"Fixed dollar thresholds — stable, interpretable, schedule-comparable"},
        "regime_subtype_note": ("Large≥$1000 is 62/63 activation events. "
                                "Repricings concentrate in Small<$200 (32/39 repricings). "
                                "Only 1 repricing is Large."),
        "rf_params": RF_PARAMS, "hgb_params": HGB_PARAMS, "n_runs": N_RUNS,
    })

    print(f"\n[2] Single-feature Spearman leakage scan")
    _ = single_feature_correlation_scan(bundle.X_raw, bundle.y_abs, bundle.groups, SUPP_DIR)

    print(f"\n[3] Repeated group-aware 70/15/15 runs (N={N_RUNS})")
    df_runs, df_summary, df_regime_sum, rep_split, rep_payload = \
        run_repeated_splits(bundle, OUTPUT_DIR, SUPP_DIR)

    print("\n[3a] Test split summary:")
    test_sum = df_summary[df_summary["split"]=="test"]
    print(test_sum[["model","n_runs","mae_mean","mae_std","r2_mean","spearman_mean"]].to_string(index=False))

    print("\n[4] Train-test MAE gap plot")
    plot_mae_gap(df_runs, os.path.join(SUPP_DIR, "fig_mae_gap_magnitude.png"))

    print(f"\n[5] GroupKFold CV (k={CV_FOLDS})")
    _ = run_groupkfold_cv(bundle.X_raw, bundle.y_abs, bundle.y_log, bundle.groups, "RandomForest", SUPP_DIR)
    _ = run_groupkfold_cv(bundle.X_raw, bundle.y_abs, bundle.y_log, bundle.groups, "HistGB", SUPP_DIR)

    print(f"\n[6] Out-of-time evaluation")
    run_oot_evaluation(bundle, SUPP_DIR)

    real_rf_mae = float("nan")
    if rep_split is not None:
        print("\n[7] Representative run — paper figures")
        X_tr, X_val, X_te = apply_preprocessing(
            bundle.X_raw.iloc[rep_split.train_idx],
            bundle.X_raw.iloc[rep_split.val_idx],
            bundle.X_raw.iloc[rep_split.test_idx])
        y_te = bundle.y_abs[rep_split.test_idx]
        rf_rep = fit_rf(X_tr, bundle.y_log[rep_split.train_idx])
        y_hat  = backtransform(rf_rep.predict(X_te))
        m_rep  = regression_metrics(y_te, y_hat)
        ci_lo, ci_hi = bootstrap_ci_mae(y_te, y_hat, BOOTSTRAP_N, RANDOM_SEED+400)
        real_rf_mae = m_rep["mae"]

        plot_pred_vs_actual(y_te, y_hat,
            os.path.join(PAPER_DIR, "fig_pred_vs_actual_rf_magnitude.png"),
            "RF Predicted vs Actual |Δ| (Test Set)")
        plot_residuals(y_te, y_hat,
            os.path.join(PAPER_DIR, "fig_residuals_rf_magnitude.png"),
            "RF Residuals by Regime (Test Set)")
        plot_residual_dist(y_te, y_hat,
            os.path.join(SUPP_DIR, "fig_residual_distribution_magnitude.png"),
            "RF Residual Distribution (Test Set)")

        # Regime bias report
        regimes = assign_regime(y_te)
        bias_report = {}
        for r_id, r_name in REGIME_NAMES.items():
            mask = regimes==r_id
            if mask.sum() < 2: continue
            bias_report[r_name] = {
                "n": int(mask.sum()),
                "mean_bias": float(np.mean(y_hat[mask]-y_te[mask])),
                "mean_abs_error": float(np.mean(np.abs(y_hat[mask]-y_te[mask]))),
                "note": "positive=overpredict, negative=underpredict",
            }
        save_json(os.path.join(PAPER_DIR, "rf_regime_bias_report.json"), bias_report)

        _ = run_perm_importance(rf_rep, X_te, y_te, OUTPUT_DIR, PAPER_DIR)
        save_json(os.path.join(PAPER_DIR, "rf_representative_test_metrics.json"),
                  {**m_rep,"mae_ci_low":ci_lo,"mae_ci_high":ci_hi,"n_test":int(len(y_te))})
        print(f"\n[Rep Run] RF  MAE=${m_rep['mae']:.2f}  R²={m_rep['r2']:.3f}"
              f"  Spearman={m_rep['spearman']:.3f}  CI=[${ci_lo:.2f},${ci_hi:.2f}]")

    if rep_split is not None:
        print("\n[8] Label-shuffle sanity check")
        shuffle_payload = label_shuffle_sanity(
            bundle.X_raw, bundle.y_abs, bundle.y_log,
            bundle.groups, rep_split, OUTPUT_DIR)
        if shuffle_payload:
            sanity_tbl = build_sanity_table(shuffle_payload, PAPER_DIR)
            print(sanity_tbl.to_string(index=False))

    print("\n[9] Building paper tables")
    paper_tbl = build_paper_results_table(df_summary, PAPER_DIR)
    print("\n[9] Paper table (test split):")
    print(paper_tbl.to_string(index=False))

    if len(df_regime_sum) > 0:
        plot_regime_mae_bar(df_regime_sum,
            os.path.join(PAPER_DIR, "fig_regime_mae_by_model.png"))
        save_csv(os.path.join(PAPER_DIR, "TABLE_regime_mae_summary.csv"),
                 df_regime_sum[df_regime_sum["split"]=="test"])

    print("\n" + "="*70)
    print("DONE. Stage 3 Magnitude Regression outputs:")
    print(f"  PAPER/        → {PAPER_DIR}")
    print(f"  SUPPLEMENTARY → {SUPP_DIR}")
    print(f"  RAW DATA      → {OUTPUT_DIR}")
    print("\nPAPER/ contents:")
    print("  TABLE_magnitude_results.csv          Main results (sorted by MAE)")
    print("  TABLE_magnitude_sanity_check.csv     Label shuffle sanity")
    print("  TABLE_regime_mae_summary.csv         Regime MAE breakdown")
    print("  fig_pred_vs_actual_rf_magnitude.png  Regime-colored pred vs actual")
    print("  fig_residuals_rf_magnitude.png       Residuals by regime")
    print("  fig_permutation_importance_magnitude.png")
    print("  fig_feature_stability_magnitude.png")
    print("  fig_regime_mae_by_model.png          Regime MAE bar chart")
    print("  rf_regime_bias_report.json           Systematic bias by regime")
    print("\nSUPPLEMENTARY/ contents:")
    print("  fig_mae_gap_magnitude.png            Overfitting gap")
    print("  fig_residual_distribution_magnitude.png")
    print("  single_feature_correlation_magnitude.csv")
    print("  groupkfold_randomforest_magnitude*.csv/json")
    print("  groupkfold_histgb_magnitude*.csv/json")
    print("  oot_randomforest_magnitude.json")
    print("  oot_histgb_magnitude.json")
    print("="*70)


if __name__ == "__main__":
    main()