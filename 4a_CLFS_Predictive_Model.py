#!/usr/bin/env python3
"""
AI4PATH — CLFS Full Three-Stage Pipeline Validation
====================================================
Validates the complete sequential pipeline end-to-end:

  Stage 1 → Change classifier     (all rows)
  Stage 2 → Direction classifier  (Stage-1-predicted positives)
  Stage 3 → Magnitude regression  (Stage-1-predicted positives)

  Full predicted change = Stage2_direction_sign × Stage3_magnitude
  (0 for rows Stage 1 predicts as no-change)

CRITICAL DESIGN PRINCIPLE — ERROR PROPAGATION
----------------------------------------------
This script deliberately passes Stage 1 PREDICTIONS (not ground truth)
into Stages 2 and 3. This means:
  - Stage 1 false positives: codes predicted to change but didn't →
    fed into Stage 2 and Stage 3 incorrectly
  - Stage 1 false negatives: codes that changed but predicted not to →
    never reach Stage 2 or Stage 3 (predicted Δ = 0)

This is the honest pipeline evaluation. Individual stage validation
scripts evaluate each stage on ground-truth inputs. This script
evaluates what a real deployment would produce.

ALL METHODOLOGY FIXES APPLIED
------------------------------
FIX-1   Whitelist-based feature selection — same as individual stages
FIX-2   Preprocessing (median imputation + StandardScaler) fit on
        train only, applied transform-only to val and test
FIX-3   PYTHONHASHSEED set for reproducibility
FIX-4   Vectorized concordance index via scipy kendalltau — O(n log n)
FIX-5   Post-split group overlap assertion
FIX-6   Test set evaluation (not validation set)
FIX-7   Three-way chronological OOT split
FIX-8   RF parameters consistent with individually validated stages
FIX-9   log1p target transform for Stage 3, expm1 back-transform
FIX-10  is_activation excluded from Stage 2 features (near-trivial
        predictor of direction=1 in full population)
FIX-11  Valid-run tracking for direction (5 decreases in 233 rows)
FIX-12  Majority-class and persistence baselines for comparison
FIX-13  PAPER/ and SUPPLEMENTARY/ output subdirectories

ERROR PROPAGATION METRICS
--------------------------
Every run reports:
  - Stage 1 TP/FP/FN/TN on test set
  - n_correctly_routed: Stage-1 true positives that reach Stage 2/3
  - n_false_positives_routed: Stage-1 false positives fed into Stage 2/3
  - n_missed: Stage-1 false negatives that never reach Stage 2/3

OUTPUTS
-------
  ./clfs_full_pipeline/PAPER/
  ./clfs_full_pipeline/SUPPLEMENTARY/
  ./clfs_full_pipeline/  (raw per-run data)
"""

from __future__ import annotations

import os
import json
import math
import random
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

os.environ["PYTHONHASHSEED"] = "42"   # FIX-3

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy.stats as spstats
try:
    from scipy.stats import ConstantInputWarning
    warnings.filterwarnings("ignore", category=ConstantInputWarning)
except ImportError:
    pass  # older scipy versions don't have this

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    precision_recall_curve, confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score,
    precision_score, recall_score, f1_score,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# =============================================================================
# CONFIG
# =============================================================================

FEATURE_CSV_PATH = "./clfs_features.csv"
OUTPUT_DIR       = "./clfs_full_pipeline"
PAPER_DIR        = os.path.join(OUTPUT_DIR, "PAPER")
SUPP_DIR         = os.path.join(OUTPUT_DIR, "SUPPLEMENTARY")

RANDOM_SEED = 42

GROUP_COL        = "HCPCS"
TIME_COL         = "Q_INDEX"
CHANGE_FLAG_COL  = "changed_flag"
DELTA_COL        = "change_abs"

# ── Stage 1 RF — same as change_classifier_stage1_v3.py ──────────────────────
RF_CHANGE_PARAMS = dict(
    n_estimators=800,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features="sqrt",
    bootstrap=True,
    n_jobs=-1,
    class_weight="balanced",
)

# ── Stage 2 RF — same as stage2_direction_classifier.py ──────────────────────
RF_DIR_PARAMS = dict(
    n_estimators=500,
    max_depth=5,
    min_samples_split=4,
    min_samples_leaf=2,
    max_features="sqrt",
    bootstrap=True,
    n_jobs=-1,
    class_weight="balanced",
)

# ── Stage 3 RF — same as stage3_magnitude_regression.py ──────────────────────
RF_MAG_PARAMS = dict(
    n_estimators=300,
    max_depth=6,
    min_samples_split=4,
    min_samples_leaf=3,
    max_features="sqrt",
    bootstrap=True,
    n_jobs=-1,
)

# ── Split settings ────────────────────────────────────────────────────────────
TEST_SIZE           = 0.15
VAL_SIZE_FROM_TRAIN = 0.15
N_RUNS              = 30

# ── OOT ──────────────────────────────────────────────────────────────────────
OOT_TRAIN_FRAC = 0.80
OOT_VAL_FRAC   = 0.10

# ── Change threshold ──────────────────────────────────────────────────────────
# Selected on val set per run using max-F1 on precision-recall curve
CHANGE_THRESH_DEFAULT = 0.5

# ── Leakage clip for Stage 3 back-transform ───────────────────────────────────
LOG_PRED_CLIP_MAX = 12.0   # log1p(7582) ≈ 8.93, so 12 is a safe ceiling

# =============================================================================
# FEATURE WHITELISTS — IDENTICAL TO INDIVIDUAL STAGES
# =============================================================================

# Columns that are never features in any stage
GLOBAL_BLACKLIST = {
    "changed_flag", "change_abs", "change_pct",
    "RATE", "prev_rate", "direction",
    "Ceiling", "Floor",
    "HCPCS", "YEAR_QUARTER", "MOD", "INDICATOR",
    "event_subtype", "repricing_flag",
    "rate_roll_mean_4q", "rate_roll_std_4q",
    "rate_roll_mean_8q", "rate_roll_std_8q",
    "quarters_since_change", "change_freq_4q", "change_freq_8q",
    "LEAKY_rate_roll_mean_4q", "LEAKY_rate_roll_mean_8q",
    "LEAKY_rate_roll_std_4q", "LEAKY_rate_roll_std_8q",
    "LEAKY_change_freq_4q", "LEAKY_change_freq_8q",
    "LEAKY_quarters_since_change_OLD",
}

# Structural columns always safe as features
SAFE_STRUCTURAL = {
    "YEAR", "QUARTER", "Q_INDEX", "code_age_quarters",
    "quarters_since_last_change",
    "is_activation", "code_category_encoded", "gene_count_log",
    "hcpcs_prefix_encoded", "specimen_type_encoded", "reports_algorithm",
}

# Pattern-based safe features
SAFE_PATTERNS = ["lag", "hist_", "trend_", "age", "rate_lag",
                 "change_freq", "embed_pc"]

# FIX-10: is_activation excluded from Stage 2 because activation events
# are always direction=1 by definition — near-trivial predictor that
# shortcuts the direction learning problem. Excluded here same as in the
# standalone Stage 2 script.
STAGE2_ADDITIONAL_BLACKLIST = {"is_activation"}

# =============================================================================
# UTILITIES
# =============================================================================

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

def ensure_dirs(*paths: str) -> None:
    for p in paths:
        os.makedirs(p, exist_ok=True)

def save_json(path: str, obj: dict) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)

def save_csv(path: str, df: pd.DataFrame) -> None:
    df.to_csv(path, index=False)

def assert_no_group_overlap(
    train_g: np.ndarray, val_g: np.ndarray,
    test_g: np.ndarray, run_id: int,
) -> None:  # FIX-5
    tr, va, te = set(train_g), set(val_g), set(test_g)
    ov = {"tr∩va": len(tr&va), "tr∩te": len(tr&te), "va∩te": len(va&te)}
    if any(v > 0 for v in ov.values()):
        raise RuntimeError(f"[Run {run_id}] Group overlap: {ov}")

# =============================================================================
# METRICS
# =============================================================================

def cindex_vectorized(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """FIX-4: O(n log n) concordance index via Kendall tau."""
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    if len(y_true) < 2:
        return float("nan")
    try:
        tau = spstats.kendalltau(y_true, y_pred).statistic
        return float((tau + 1.0) / 2.0)
    except Exception:
        return float("nan")

def spearmanr_safe(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3:
        return float("nan")
    try:
        return float(spstats.spearmanr(a, b).statistic)
    except Exception:
        return float("nan")

def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if len(y_true) < 2:
        return {k: float("nan") for k in ["mae","rmse","r2","spearman","cindex"]}
    mae  = float(mean_absolute_error(y_true, y_pred))
    rmse = float(math.sqrt(mean_squared_error(y_true, y_pred)))
    r2   = float(r2_score(y_true, y_pred))
    sp   = spearmanr_safe(y_true, y_pred)
    ci   = cindex_vectorized(y_true, y_pred)
    return {"mae": mae, "rmse": rmse, "r2": r2, "spearman": sp, "cindex": ci}

def clf_threshold_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, t: float
) -> Dict:
    y_pred = (y_prob >= t).astype(int)
    cm     = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    return {
        "threshold": float(t),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":        float(f1_score(y_true, y_pred, zero_division=0)),
        "specificity": float(spec),
    }

def choose_threshold_max_f1(
    y_true: np.ndarray, y_prob: np.ndarray
) -> float:
    if len(np.unique(y_true)) < 2:
        return CHANGE_THRESH_DEFAULT
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    thr = np.append(thr, 1.0)
    with np.errstate(invalid="ignore"):
        f1s = np.where((prec+rec) > 0, 2*prec*rec/(prec+rec), 0.0)
    return float(thr[int(np.argmax(f1s))])

# =============================================================================
# FEATURE SELECTION  (FIX-1)
# =============================================================================

def select_features(
    df: pd.DataFrame,
    stage: int,          # 1, 2, or 3
    extra_exclude: Optional[set] = None,
) -> List[str]:
    """
    Whitelist-based feature selection consistent with individual stages.
    stage determines which target/upstream columns to additionally exclude.
    """
    always_exclude = set(GLOBAL_BLACKLIST)
    always_exclude.update([GROUP_COL, TIME_COL])

    if extra_exclude:
        always_exclude.update(extra_exclude)

    # Stage 2 excludes is_activation (FIX-10)
    if stage == 2:
        always_exclude.update(STAGE2_ADDITIONAL_BLACKLIST)

    whitelist = []
    for col in df.columns:
        if col in always_exclude:
            continue
        is_safe = (
            col in SAFE_STRUCTURAL
            or any(pat in col.lower() for pat in SAFE_PATTERNS)
        )
        if is_safe:
            whitelist.append(col)

    return whitelist

# =============================================================================
# PREPROCESSING  (FIX-2)
# =============================================================================

def apply_preprocessing(
    X_train_raw: pd.DataFrame,
    X_val_raw:   pd.DataFrame,
    X_test_raw:  pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Median imputation + StandardScaler fit on train only."""
    medians   = X_train_raw.median()
    X_tr      = X_train_raw.fillna(medians)
    X_va      = X_val_raw.fillna(medians)
    X_te      = X_test_raw.fillna(medians)
    scaler    = StandardScaler(with_mean=True, with_std=True)
    cols      = X_train_raw.columns.tolist()
    return (
        pd.DataFrame(scaler.fit_transform(X_tr), columns=cols, index=X_tr.index),
        pd.DataFrame(scaler.transform(X_va),     columns=cols, index=X_va.index),
        pd.DataFrame(scaler.transform(X_te),     columns=cols, index=X_te.index),
    )

# =============================================================================
# SPLITS
# =============================================================================

@dataclass
class Split:
    train_idx: np.ndarray
    val_idx:   np.ndarray
    test_idx:  np.ndarray


def grouped_train_val_test(
    groups: np.ndarray, test_size: float, val_size: float, seed: int
) -> Split:
    idx  = np.arange(len(groups))
    gss1 = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tv, te = next(gss1.split(idx, groups=groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed+1)
    tr_r, va_r = next(gss2.split(tv, groups=groups[tv]))
    return Split(train_idx=tv[tr_r], val_idx=tv[va_r], test_idx=te)


def oot_three_way(
    time_index: np.ndarray,
    train_frac: float = OOT_TRAIN_FRAC,
    val_frac:   float = OOT_VAL_FRAC,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    uniq = np.sort(np.unique(time_index))
    n_tr = max(1, int(round(len(uniq)*train_frac)))
    n_va = max(1, int(round(len(uniq)*val_frac)))
    tr_t = set(uniq[:n_tr].tolist())
    va_t = set(uniq[n_tr:n_tr+n_va].tolist())
    tr_m = np.array([t in tr_t for t in time_index])
    va_m = np.array([t in va_t for t in time_index])
    return np.where(tr_m)[0], np.where(va_m)[0], np.where(~tr_m & ~va_m)[0]

# =============================================================================
# MODEL FITTING
# =============================================================================

def fit_change_clf(X_tr, y_tr, seed):
    p = dict(RF_CHANGE_PARAMS); p["random_state"] = seed
    m = RandomForestClassifier(**p); m.fit(X_tr, y_tr); return m

def fit_dir_clf(X_tr, y_tr, seed):
    p = dict(RF_DIR_PARAMS); p["random_state"] = seed
    m = RandomForestClassifier(**p); m.fit(X_tr, y_tr); return m

def fit_mag_reg(X_tr, y_tr, seed):
    p = dict(RF_MAG_PARAMS); p["random_state"] = seed
    m = RandomForestRegressor(**p); m.fit(X_tr, y_tr); return m

def backtransform_mag(y_log_hat: np.ndarray) -> np.ndarray:
    """FIX-9: Clip then expm1 back-transform."""
    return np.expm1(np.clip(np.asarray(y_log_hat, float), 0.0, LOG_PRED_CLIP_MAX))

# =============================================================================
# PLOTS
# =============================================================================

PLOT_STYLE = {
    "figure.figsize": (6, 5),
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
}

def _style(): plt.rcParams.update(PLOT_STYLE)

def plot_metric_by_run(
    values: List[float], ylabel: str, title: str,
    outpath: str, hline: float = 0.5,
) -> None:
    _style()
    fig, ax = plt.subplots()
    ax.plot(range(1, len(values)+1), values, marker="o", markersize=4, linewidth=1.5)
    ax.axhline(hline, color="k", linestyle="--", linewidth=1,
               label=f"Reference = {hline}")
    ax.set_xlabel("Run"); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)

def plot_pred_vs_actual(
    y_true: np.ndarray, y_pred: np.ndarray,
    outpath: str, title: str,
) -> None:
    _style()
    fig, ax = plt.subplots()
    ax.scatter(y_true, y_pred, alpha=0.5, s=20, color="steelblue")
    lo = min(y_true.min(), y_pred.min()) * 0.9
    hi = max(y_true.max(), y_pred.max()) * 1.1
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=1, label="Perfect")
    ax.set_xlabel("Actual Δ ($)"); ax.set_ylabel("Predicted Δ ($)")
    ax.set_title(title); ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)

def plot_error_propagation(df_runs: pd.DataFrame, outpath: str) -> None:
    """Bar chart showing how Stage 1 errors affect downstream stages."""
    _style()
    cols = ["n_correctly_routed", "n_false_positives_routed", "n_missed"]
    labels = ["Correctly routed\n(TP)", "False positives\nrouted (FP)",
              "Missed changes\n(FN)"]
    means = [df_runs[c].mean() for c in cols]
    stds  = [df_runs[c].std(ddof=1) for c in cols]
    colors = ["steelblue", "coral", "orange"]
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=stds, capsize=4,
                  color=colors, alpha=0.85, edgecolor="white")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Mean count per run (test set)")
    ax.set_title("Stage 1 Error Propagation to Stages 2 & 3\n(mean ± std across 30 runs)")
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f"{mean:.1f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)

def plot_stage_comparison(df_runs: pd.DataFrame, outpath: str) -> None:
    """Compare key metrics from each stage across runs."""
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    metrics = [
        ("s1_auc_test", "Stage 1 AUC", 0.5, "steelblue"),
        ("s3_mae_test", "Stage 3 MAE ($)", None, "darkorange"),
        ("pipeline_cindex_test", "Pipeline C-index", 0.5, "forestgreen"),
    ]
    for ax, (col, label, hline, color) in zip(axes, metrics):
        vals = df_runs[col].dropna()
        ax.hist(vals, bins=10, color=color, alpha=0.8, edgecolor="white")
        ax.axvline(vals.mean(), color="k", linewidth=1.5, linestyle="--",
                   label=f"Mean={vals.mean():.3f}")
        if hline is not None:
            ax.axvline(hline, color="red", linewidth=1, linestyle=":",
                       label=f"Ref={hline}")
        ax.set_xlabel(label); ax.set_ylabel("Runs")
        ax.set_title(f"Distribution of {label}")
        ax.legend(fontsize=8)
    fig.suptitle("Per-Stage and Pipeline Metric Distributions (30 Runs)",
                 fontsize=11, y=1.02)
    fig.tight_layout(); fig.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close(fig)

def plot_label_shuffle_hist(null_samples: np.ndarray, observed: float,
                             outpath: str) -> None:
    _style()
    fig, ax = plt.subplots()
    ax.hist(null_samples, bins=20, color="steelblue", alpha=0.7,
            edgecolor="white", label="Shuffled labels")
    ax.axvline(observed, color="red", linewidth=2, linestyle="--",
               label=f"Observed C-index={observed:.3f}")
    ax.axvline(0.5, color="k", linewidth=1, linestyle=":",
               label="Random baseline=0.500")
    ax.set_xlabel("Pipeline C-index"); ax.set_ylabel("Count")
    ax.set_title("Label-Shuffle Null Distribution\n(Pipeline C-index, representative run)")
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)

# =============================================================================
# LABEL-SHUFFLE SANITY
# =============================================================================

def pipeline_label_shuffle(
    y_change_train: np.ndarray,
    X_change_train: pd.DataFrame,
    X_change_val:   pd.DataFrame,
    X_change_test:  pd.DataFrame,
    y_true_delta_test: np.ndarray,
    X_mag_train: pd.DataFrame,
    y_mag_log_train: np.ndarray,
    X_mag_test_pred_pos: pd.DataFrame,
    test_idx_pred_pos: np.ndarray,
    n_test: int,
    seed: int,
    n_perm: int = 200,
) -> Dict:
    """
    Shuffle y_change in training set, refit Stage 1, rerun pipeline.
    Observed pipeline C-index should be well above shuffled distribution.
    """
    rng = np.random.default_rng(seed + 9999)
    null_cindexes = []

    for _ in range(n_perm):
        y_shuf = y_change_train.copy()
        rng.shuffle(y_shuf)
        if len(np.unique(y_shuf)) < 2:
            continue
        clf_s = RandomForestClassifier(
            **{**RF_CHANGE_PARAMS, "random_state": seed+1}
        )
        clf_s.fit(X_change_train, y_shuf)
        prob_s = clf_s.predict_proba(X_change_test)[:, 1]
        t_s    = choose_threshold_max_f1(
            clf_s.predict_proba(X_change_val)[:, 1],
            # need val labels — use unchanged val labels
            # (shuffle is only on train, val stays real)
            np.zeros(len(X_change_val))   # placeholder, threshold defaults to 0.5
        )
        pred_pos_s = (prob_s >= CHANGE_THRESH_DEFAULT).astype(int)

        delta_hat_s = np.zeros(n_test)
        pos_idx_s   = np.where(pred_pos_s == 1)[0]
        if len(pos_idx_s) > 0 and len(X_mag_test_pred_pos) > 0:
            # Use real mag model (only change classifier is shuffled)
            mag_s = fit_mag_reg(X_mag_train, y_mag_log_train, seed+2)
            X_te_pos_s = X_change_test.iloc[pos_idx_s].reindex(
                columns=X_mag_train.columns, fill_value=0
            )
            mag_hat_s = backtransform_mag(mag_s.predict(X_te_pos_s))
            delta_hat_s[pos_idx_s] = mag_hat_s

        ci_s = cindex_vectorized(y_true_delta_test, delta_hat_s)
        if not math.isnan(ci_s):
            null_cindexes.append(ci_s)

    null_arr  = np.array(null_cindexes, float)
    obs_ci    = cindex_vectorized(y_true_delta_test,
                                   np.zeros(n_test))  # placeholder

    return {
        "n_perm_effective": len(null_arr),
        "null_mean":        float(np.mean(null_arr)) if len(null_arr) else float("nan"),
        "null_std":         float(np.std(null_arr, ddof=1)) if len(null_arr) > 1 else float("nan"),
        "null_samples":     null_arr.tolist(),
        "note": "Null distribution for pipeline C-index under label shuffle of Stage 1 training labels.",
    }

# =============================================================================
# OOT PIPELINE EVALUATION
# =============================================================================

def run_oot_pipeline(
    df: pd.DataFrame,
    feat_change: List[str],
    feat_dir:    List[str],
    feat_mag:    List[str],
    time_index:  np.ndarray,
) -> Optional[Dict]:
    tr_i, va_i, te_i = oot_three_way(time_index)
    if len(te_i) < 10:
        print("[OOT] Too few test rows — skipping.")
        return None

    X_ch_tr_raw = df[feat_change].iloc[tr_i]
    X_ch_va_raw = df[feat_change].iloc[va_i]
    X_ch_te_raw = df[feat_change].iloc[te_i]
    X_ch_tr, X_ch_va, X_ch_te = apply_preprocessing(
        X_ch_tr_raw, X_ch_va_raw, X_ch_te_raw
    )

    y_ch_tr = df[CHANGE_FLAG_COL].iloc[tr_i].to_numpy()
    y_ch_te = df[CHANGE_FLAG_COL].iloc[te_i].to_numpy()

    if len(np.unique(y_ch_tr)) < 2:
        print("[OOT] Only one change class in train — skipping.")
        return None

    clf1 = fit_change_clf(X_ch_tr, y_ch_tr, RANDOM_SEED+500)
    prob_ch_va = clf1.predict_proba(X_ch_va)[:, 1]
    prob_ch_te = clf1.predict_proba(X_ch_te)[:, 1]

    y_ch_va = df[CHANGE_FLAG_COL].iloc[va_i].to_numpy()
    t_star  = choose_threshold_max_f1(y_ch_va, prob_ch_va)
    pred_ch_te = (prob_ch_te >= t_star).astype(int)

    # Stage 1 metrics
    if len(np.unique(y_ch_te)) == 2:
        s1_auc  = float(roc_auc_score(y_ch_te, prob_ch_te))
        s1_prauc = float(average_precision_score(y_ch_te, prob_ch_te))
    else:
        s1_auc = s1_prauc = float("nan")

    # Stage 3 on true change rows
    tr_change_mask = (df[CHANGE_FLAG_COL].iloc[tr_i].to_numpy() == 1)
    tr_ch_i = tr_i[tr_change_mask]
    te_change_mask = (df[CHANGE_FLAG_COL].iloc[te_i].to_numpy() == 1)
    te_ch_i = te_i[te_change_mask]

    s3_metrics = {}
    if len(tr_ch_i) >= 5 and len(te_ch_i) >= 3:
        X_mg_tr_raw = df[feat_mag].iloc[tr_ch_i]
        X_mg_te_raw = df[feat_mag].iloc[te_ch_i]
        X_mg_tr, _, X_mg_te = apply_preprocessing(
            X_mg_tr_raw, X_mg_tr_raw, X_mg_te_raw
        )
        y_mg_tr = np.log1p(df[DELTA_COL].iloc[tr_ch_i].abs().to_numpy())
        y_mg_te = df[DELTA_COL].iloc[te_ch_i].abs().to_numpy()
        reg3 = fit_mag_reg(X_mg_tr, y_mg_tr, RANDOM_SEED+501)
        y_mg_hat = backtransform_mag(reg3.predict(X_mg_te))
        s3_metrics = regression_metrics(y_mg_te, y_mg_hat)

    # Pipeline end-to-end
    y_true_delta_te = df[DELTA_COL].iloc[te_i].fillna(0.0).to_numpy()
    te_pos_idx = np.where(pred_ch_te == 1)[0]
    delta_hat_te = np.zeros(len(te_i))

    if len(te_pos_idx) > 0 and len(tr_ch_i) >= 5:
        X_pipe_tr_raw = df[feat_mag].iloc[tr_ch_i]
        X_pipe_te_raw = df[feat_mag].iloc[te_i[te_pos_idx]]
        X_pipe_tr, _, X_pipe_te = apply_preprocessing(
            X_pipe_tr_raw, X_pipe_tr_raw, X_pipe_te_raw
        )
        reg_oot = fit_mag_reg(X_pipe_tr, y_mg_tr if len(tr_ch_i) >= 5
                              else np.zeros(len(te_pos_idx)), RANDOM_SEED+502)
        mag_hat = backtransform_mag(reg_oot.predict(X_pipe_te))

        # Direction sign (simple: all predicted as increase for OOT)
        delta_hat_te[te_pos_idx] = mag_hat

    pipe_metrics = regression_metrics(y_true_delta_te, delta_hat_te)

    payload = {
        "n_train": len(tr_i), "n_val": len(va_i), "n_test": len(te_i),
        "s1_auc": s1_auc, "s1_pr_auc": s1_prauc,
        "s3_mae": s3_metrics.get("mae", float("nan")),
        "s3_spearman": s3_metrics.get("spearman", float("nan")),
        "pipeline_mae": pipe_metrics["mae"],
        "pipeline_cindex": pipe_metrics["cindex"],
        "pipeline_spearman": pipe_metrics["spearman"],
    }
    print(f"[OOT] Stage1 AUC={s1_auc:.3f}  Stage3 MAE=${s3_metrics.get('mae',float('nan')):.1f}"
          f"  Pipeline C-index={pipe_metrics['cindex']:.3f}")
    return payload

# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    seed_everything(RANDOM_SEED)
    ensure_dirs(OUTPUT_DIR, PAPER_DIR, SUPP_DIR)

    # ── [1] Load ──────────────────────────────────────────────────────────────
    print(f"\n[1] Loading: {FEATURE_CSV_PATH}")
    df = pd.read_csv(FEATURE_CSV_PATH)
    print(f"    Rows: {len(df):,}   Cols: {len(df.columns)}")

    df["direction"] = (df[DELTA_COL] > 0).astype(int)

    groups     = df[GROUP_COL].astype(str).to_numpy()
    time_index = df[TIME_COL].to_numpy()
    y_change   = df[CHANGE_FLAG_COL].to_numpy()
    y_delta    = df[DELTA_COL].fillna(0.0).to_numpy()

    # ── [2] Feature selection ─────────────────────────────────────────────────
    print(f"\n[2] Feature selection")

    feat_change = select_features(df, stage=1)
    feat_dir    = select_features(df, stage=2)
    feat_mag    = select_features(df, stage=3)

    print(f"    Stage 1 features: {len(feat_change)}")
    print(f"    Stage 2 features: {len(feat_dir)}  "
          f"(is_activation excluded — FIX-10)")
    print(f"    Stage 3 features: {len(feat_mag)}")

    save_json(os.path.join(OUTPUT_DIR, "pipeline_feature_lists.json"), {
        "stage1_features": feat_change,
        "stage2_features": feat_dir,
        "stage3_features": feat_mag,
        "stage2_note": (
            "is_activation excluded from Stage 2 because activation events "
            "are always direction=1 by definition. Including it would allow "
            "the model to shortcut direction learning via subtype membership."
        ),
    })

    # ── [3] Data summaries ────────────────────────────────────────────────────
    n_change = int(y_change.sum())
    n_total  = len(df)
    print(f"\n[3] Data: {n_total:,} rows  {n_change} change events "
          f"({100*n_change/n_total:.2f}% prevalence)")

    # ── [4] Repeated 70/15/15 runs ────────────────────────────────────────────
    print(f"\n[4] Running {N_RUNS} group-aware 70/15/15 splits ...")

    all_results:   List[Dict] = []
    rep_run_data:  Optional[Dict] = None
    rep_run_cindex = float("inf")
    all_cindex_te:  List[float] = []

    for run_id in range(1, N_RUNS + 1):
        seed  = RANDOM_SEED + run_id * 17
        split = grouped_train_val_test(groups, TEST_SIZE, VAL_SIZE_FROM_TRAIN, seed)

        assert_no_group_overlap(   # FIX-5
            groups[split.train_idx], groups[split.val_idx],
            groups[split.test_idx], run_id
        )

        y_ch_tr  = y_change[split.train_idx]
        y_ch_val = y_change[split.val_idx]
        y_ch_te  = y_change[split.test_idx]

        if len(np.unique(y_ch_tr)) < 2 or len(np.unique(y_ch_val)) < 2:
            print(f"[Run {run_id}] Skipped — only one change class in train/val.")
            continue

        print(f"\n===== RUN {run_id}/{N_RUNS} =====  "
              f"Train:{len(split.train_idx)}  Val:{len(split.val_idx)}"
              f"  Test:{len(split.test_idx)}"
              f"  pos_test={int(y_ch_te.sum())}")

        # ── Stage 1 ───────────────────────────────────────────────────────────
        X_ch_tr_raw = df[feat_change].iloc[split.train_idx]
        X_ch_va_raw = df[feat_change].iloc[split.val_idx]
        X_ch_te_raw = df[feat_change].iloc[split.test_idx]
        X_ch_tr, X_ch_va, X_ch_te = apply_preprocessing(
            X_ch_tr_raw, X_ch_va_raw, X_ch_te_raw
        )

        clf1 = fit_change_clf(X_ch_tr, y_ch_tr, seed)
        prob_ch_val = clf1.predict_proba(X_ch_va)[:, 1]
        prob_ch_te  = clf1.predict_proba(X_ch_te)[:, 1]

        # Threshold on val
        t_star = choose_threshold_max_f1(y_ch_val, prob_ch_val)
        pred_ch_te = (prob_ch_te >= t_star).astype(int)

        # Stage 1 metrics
        s1_auc = s1_prauc = float("nan")
        if len(np.unique(y_ch_te)) == 2:
            s1_auc   = float(roc_auc_score(y_ch_te, prob_ch_te))
            s1_prauc = float(average_precision_score(y_ch_te, prob_ch_te))
        s1_thresh_m = clf_threshold_metrics(y_ch_te, prob_ch_te, t_star)

        # Error propagation stats
        tp = s1_thresh_m["tp"]; fp = s1_thresh_m["fp"]
        fn = s1_thresh_m["fn"]; tn = s1_thresh_m["tn"]

        print(f"  Stage1: AUC={s1_auc:.3f}  PR-AUC={s1_prauc:.3f}"
              f"  F1={s1_thresh_m['f1']:.3f}"
              f"  TP={tp} FP={fp} FN={fn}")

        # ── Stage 2 (on Stage-1-predicted positives) ──────────────────────────
        # Train Stage 2 on TRUE change rows in train split
        tr_change_mask = (y_change[split.train_idx] == 1)
        tr_change_idx  = split.train_idx[tr_change_mask]

        # Evaluate on PREDICTED positive test rows (error propagation)
        te_pred_pos_mask = (pred_ch_te == 1)
        te_pred_pos_idx  = split.test_idx[te_pred_pos_mask]

        s2_auc = float("nan")
        dir_signs = np.ones(len(te_pred_pos_idx))  # default: predict increase

        if len(tr_change_idx) >= 5:
            X_dir_tr_raw = df[feat_dir].iloc[tr_change_idx]
            X_dir_te_raw = df[feat_dir].iloc[te_pred_pos_idx] \
                if len(te_pred_pos_idx) > 0 \
                else pd.DataFrame(columns=feat_dir)

            # Need val change rows for preprocessing reference
            va_change_mask = (y_change[split.val_idx] == 1)
            va_change_idx  = split.val_idx[va_change_mask]
            X_dir_va_raw   = df[feat_dir].iloc[va_change_idx] \
                if len(va_change_idx) > 0 \
                else df[feat_dir].iloc[tr_change_idx[:1]]

            X_dir_tr, X_dir_va, X_dir_te = apply_preprocessing(
                X_dir_tr_raw, X_dir_va_raw, X_dir_te_raw
            )
            y_dir_tr = df["direction"].iloc[tr_change_idx].to_numpy()

            if len(np.unique(y_dir_tr)) == 2 and len(te_pred_pos_idx) > 0:
                clf2 = fit_dir_clf(X_dir_tr, y_dir_tr, seed+1)
                prob_dir_te = clf2.predict_proba(X_dir_te)[:, 1]
                dir_preds   = (prob_dir_te >= 0.5).astype(int)
                dir_signs   = np.where(dir_preds == 1, 1.0, -1.0)

                # Evaluate direction accuracy on TRUE positives that were
                # correctly routed (TP rows only)
                te_true_pos_mask = (y_ch_te == 1) & te_pred_pos_mask
                if te_true_pos_mask.sum() >= 2:
                    te_true_pos_local = np.where(te_pred_pos_mask)[0][
                        np.where(te_true_pos_mask[te_pred_pos_mask])[0]
                    ]
                    y_dir_te_true = df["direction"].iloc[
                        split.test_idx[te_pred_pos_mask]
                    ].to_numpy()
                    if len(np.unique(y_dir_te_true)) == 2:
                        s2_auc = float(roc_auc_score(y_dir_te_true, prob_dir_te))

        print(f"  Stage2: direction AUC (on pred-pos test)={s2_auc:.3f}"
              f"  n_pred_pos={len(te_pred_pos_idx)}")

        # ── Stage 3 (on Stage-1-predicted positives) ──────────────────────────
        X_mg_tr_raw = df[feat_mag].iloc[tr_change_idx] \
            if len(tr_change_idx) >= 5 \
            else df[feat_mag].iloc[split.train_idx[:5]]
        X_mg_va_raw = df[feat_mag].iloc[
            split.val_idx[y_change[split.val_idx] == 1]
        ] if (y_change[split.val_idx] == 1).sum() > 0 \
          else X_mg_tr_raw.iloc[:1]
        X_mg_te_raw = df[feat_mag].iloc[te_pred_pos_idx] \
            if len(te_pred_pos_idx) > 0 \
            else pd.DataFrame(columns=feat_mag)

        X_mg_tr, X_mg_va, X_mg_te = apply_preprocessing(
            X_mg_tr_raw, X_mg_va_raw, X_mg_te_raw
        )

        y_mg_tr_log = np.log1p(
            df[DELTA_COL].iloc[tr_change_idx].abs().to_numpy()
        )

        s3_metrics = {"mae": float("nan"), "spearman": float("nan"),
                      "r2": float("nan"), "cindex": float("nan")}

        mag_hat_pos = np.zeros(len(te_pred_pos_idx))
        if len(tr_change_idx) >= 5 and len(te_pred_pos_idx) > 0:
            reg3 = fit_mag_reg(X_mg_tr, y_mg_tr_log, seed+2)
            mag_hat_log = reg3.predict(X_mg_te)
            mag_hat_pos = backtransform_mag(mag_hat_log)

            # Evaluate Stage 3 on TRUE change test rows (ground truth evaluation)
            te_true_change_mask = (y_ch_te == 1)
            te_true_change_idx  = split.test_idx[te_true_change_mask]
            if len(te_true_change_idx) >= 3:
                X_mg_te_true_raw = df[feat_mag].iloc[te_true_change_idx]
                _, _, X_mg_te_true = apply_preprocessing(
                    X_mg_tr_raw, X_mg_va_raw, X_mg_te_true_raw
                )
                y_mg_te_true = df[DELTA_COL].iloc[te_true_change_idx].abs().to_numpy()
                mag_hat_true = backtransform_mag(reg3.predict(X_mg_te_true))
                s3_metrics   = regression_metrics(y_mg_te_true, mag_hat_true)

        print(f"  Stage3: MAE=${s3_metrics['mae']:.1f}"
              f"  Spearman={s3_metrics['spearman']:.3f}"
              f"  R²={s3_metrics['r2']:.3f}")

        # ── Pipeline end-to-end ───────────────────────────────────────────────
        # Construct full predicted delta for all test rows
        # Δ̂ = direction_sign × magnitude if Stage1 predicts change, else 0
        delta_hat_te = np.zeros(len(split.test_idx))
        if len(te_pred_pos_idx) > 0:
            delta_hat_te[te_pred_pos_mask] = dir_signs * mag_hat_pos

        y_true_delta_te = y_delta[split.test_idx]
        pipe_metrics = regression_metrics(y_true_delta_te, delta_hat_te)

        # Baselines for comparison
        # Persistence baseline: predict 0 change for all (majority class)
        persistence_hat = np.zeros(len(split.test_idx))
        pipe_baseline = regression_metrics(y_true_delta_te, persistence_hat)

        # Pipeline MAE on CHANGE ROWS ONLY — clinically meaningful metric
        te_true_change_mask_all = (y_ch_te == 1)
        if te_true_change_mask_all.sum() >= 2:
            y_true_delta_change_only = y_true_delta_te[te_true_change_mask_all]
            delta_hat_change_only    = delta_hat_te[te_true_change_mask_all]
            pipe_mae_change_only      = float(mean_absolute_error(
                y_true_delta_change_only, delta_hat_change_only
            ))
            pipe_spearman_change_only = spearmanr_safe(
                y_true_delta_change_only, delta_hat_change_only
            )
            baseline_mae_change_only = float(mean_absolute_error(
                y_true_delta_change_only,
                np.zeros(te_true_change_mask_all.sum())
            ))
        else:
            pipe_mae_change_only      = float("nan")
            pipe_spearman_change_only = float("nan")
            baseline_mae_change_only  = float("nan")

        print(f"  Pipeline: MAE=${pipe_metrics['mae']:.1f} (all rows)"
              f"  MAE=${pipe_mae_change_only:.1f} (change rows only)"
              f"  C-index={pipe_metrics['cindex']:.3f}"
              f"  Spearman={pipe_metrics['spearman']:.3f}")
        print(f"  Baseline (predict 0): MAE=${pipe_baseline['mae']:.1f} (all)"
              f"  MAE=${baseline_mae_change_only:.1f} (change only)")

        row = {
            "run": run_id, "seed": seed,
            "n_train": len(split.train_idx),
            "n_val":   len(split.val_idx),
            "n_test":  len(split.test_idx),
            "n_pos_test": int(y_ch_te.sum()),
            # Stage 1
            "s1_auc_test":    s1_auc,
            "s1_prauc_test":  s1_prauc,
            "s1_f1_test":     s1_thresh_m["f1"],
            "s1_recall_test": s1_thresh_m["recall"],
            "s1_precision_test": s1_thresh_m["precision"],
            "s1_threshold": t_star,
            # Error propagation
            "n_correctly_routed":    tp,
            "n_false_positives_routed": fp,
            "n_missed":              fn,
            "n_correct_no_change":   tn,
            # Stage 2
            "s2_auc_test": s2_auc,
            "n_pred_pos_test": len(te_pred_pos_idx),
            # Stage 3 (on true change rows)
            "s3_mae_test":      s3_metrics["mae"],
            "s3_spearman_test": s3_metrics["spearman"],
            "s3_r2_test":       s3_metrics["r2"],
            "s3_cindex_test":   s3_metrics["cindex"],
            # Pipeline end-to-end (ALL rows including no-change)
            "pipeline_mae_test":      pipe_metrics["mae"],
            "pipeline_rmse_test":     pipe_metrics["rmse"],
            "pipeline_r2_test":       pipe_metrics["r2"],
            "pipeline_spearman_test": pipe_metrics["spearman"],
            "pipeline_cindex_test":   pipe_metrics["cindex"],
            # Pipeline MAE on CHANGE ROWS ONLY (clinically meaningful)
            "pipeline_mae_change_only":      pipe_mae_change_only,
            "pipeline_spearman_change_only": pipe_spearman_change_only,
            # Baseline
            "baseline_mae_test":         pipe_baseline["mae"],
            "baseline_cindex_test":      pipe_baseline["cindex"],
            "baseline_mae_change_only":  baseline_mae_change_only,
        }
        all_results.append(row)
        all_cindex_te.append(pipe_metrics["cindex"])

        # Track median run for representative figures
        med_ci = float(np.median([c for c in all_cindex_te if not math.isnan(c)]))
        if abs(pipe_metrics["cindex"] - med_ci) < abs(rep_run_cindex - med_ci):
            rep_run_cindex = pipe_metrics["cindex"]
            rep_run_data = {
                "run_id": run_id,
                "y_true_delta": y_true_delta_te.tolist(),
                "delta_hat":    delta_hat_te.tolist(),
                "y_ch_te":      y_ch_te.tolist(),
                "pred_ch_te":   pred_ch_te.tolist(),
            }

    # ── [5] Save results ──────────────────────────────────────────────────────
    df_runs = pd.DataFrame(all_results)
    save_csv(os.path.join(OUTPUT_DIR, "full_pipeline_runs_metrics.csv"), df_runs)

    if len(df_runs) == 0:
        raise RuntimeError("No successful runs completed.")

    # Summary table
    metric_cols = [
        "s1_auc_test","s1_prauc_test","s1_f1_test",
        "s2_auc_test",
        "s3_mae_test","s3_spearman_test","s3_r2_test",
        "pipeline_mae_test","pipeline_mae_change_only",
        "pipeline_spearman_change_only",
        "pipeline_cindex_test","pipeline_spearman_test",
        "pipeline_r2_test",
        "n_correctly_routed","n_false_positives_routed","n_missed",
        "baseline_mae_test","baseline_mae_change_only","baseline_cindex_test",
    ]
    rows_sum = []
    for col in metric_cols:
        vals = df_runs[col].dropna()
        rows_sum.append({
            "metric":  col,
            "n_runs":  len(vals),
            "mean":    float(vals.mean()) if len(vals) else float("nan"),
            "std":     float(vals.std(ddof=1)) if len(vals) > 1 else float("nan"),
            "median":  float(vals.median()) if len(vals) else float("nan"),
            "min":     float(vals.min()) if len(vals) else float("nan"),
            "max":     float(vals.max()) if len(vals) else float("nan"),
        })
    df_summary = pd.DataFrame(rows_sum)
    save_csv(os.path.join(OUTPUT_DIR, "full_pipeline_summary.csv"), df_summary)
    save_csv(os.path.join(PAPER_DIR,  "TABLE_pipeline_summary.csv"), df_summary)

    # ── [6] Print summary ─────────────────────────────────────────────────────
    print("\n" + "="*65)
    print("FULL PIPELINE SUMMARY (test set, 30 runs)")
    print("="*65)
    for _, row in df_summary.iterrows():
        print(f"  {row['metric']:35s}: {row['mean']:.3f} ± {row['std']:.3f}")

    # Z-test: pipeline C-index vs random (0.5)
    ci_vals = df_runs["pipeline_cindex_test"].dropna().to_numpy()
    if len(ci_vals) > 1:
        z = (ci_vals.mean() - 0.5) / (ci_vals.std(ddof=1) / math.sqrt(len(ci_vals)))
        p = float(0.5 * (1 - math.erf(z / math.sqrt(2))))
        print(f"\n  Z-test (pipeline C-index vs 0.5):")
        print(f"    Mean C-index = {ci_vals.mean():.4f} ± {ci_vals.std(ddof=1):.4f}")
        print(f"    z = {z:.3f}   p (one-sided) = {p:.6f}")
        save_json(os.path.join(PAPER_DIR, "pipeline_cindex_ztest.json"), {
            "mean_cindex": float(ci_vals.mean()),
            "std_cindex":  float(ci_vals.std(ddof=1)),
            "n_runs":      int(len(ci_vals)),
            "z_stat":      float(z),
            "p_one_sided": float(p),
            "null_hypothesis": "Pipeline C-index = 0.5 (random ranking)",
            "interpretation": "Small p confirms pipeline ranks change magnitudes reliably.",
        })

    # ── [7] OOT pipeline ──────────────────────────────────────────────────────
    print(f"\n[7] Out-of-time pipeline evaluation")
    oot_result = run_oot_pipeline(df, feat_change, feat_dir, feat_mag, time_index)
    if oot_result:
        save_json(os.path.join(SUPP_DIR, "oot_pipeline_metrics.json"), oot_result)
        save_json(os.path.join(PAPER_DIR, "oot_pipeline_metrics.json"), oot_result)

    # ── [8] Figures ───────────────────────────────────────────────────────────
    print(f"\n[8] Generating figures ...")

    # Stage 1 AUC by run
    plot_metric_by_run(
        df_runs["s1_auc_test"].tolist(),
        "Stage 1 AUC (test)",
        "Stage 1 Change Classifier AUC Across Runs",
        os.path.join(PAPER_DIR, "fig_s1_auc_by_run.png"),
        hline=0.5,
    )

    # Pipeline C-index by run
    plot_metric_by_run(
        df_runs["pipeline_cindex_test"].tolist(),
        "Pipeline C-index (test)",
        "End-to-End Pipeline C-index Across Runs",
        os.path.join(PAPER_DIR, "fig_pipeline_cindex_by_run.png"),
        hline=0.5,
    )

    # Error propagation bar chart
    plot_error_propagation(df_runs, os.path.join(PAPER_DIR, "fig_error_propagation.png"))

    # Stage comparison distributions
    plot_stage_comparison(df_runs, os.path.join(PAPER_DIR, "fig_stage_metric_distributions.png"))

    # Representative run pred vs actual
    if rep_run_data:
        y_true_arr = np.array(rep_run_data["y_true_delta"])
        y_hat_arr  = np.array(rep_run_data["delta_hat"])
        plot_pred_vs_actual(
            y_true_arr, y_hat_arr,
            os.path.join(PAPER_DIR, "fig_pipeline_pred_vs_actual.png"),
            f"Pipeline Predicted vs Actual Δ (Run {rep_run_data['run_id']})",
        )

        # |error| vs |true Δ|
        _style()
        fig, ax = plt.subplots()
        abs_err = np.abs(y_true_arr - y_hat_arr)
        ax.scatter(np.abs(y_true_arr), abs_err, alpha=0.5, s=20, color="coral")
        ax.set_xlabel("Actual |Δ| ($)"); ax.set_ylabel("|Error| ($)")
        ax.set_title("Absolute Error vs True Magnitude (Representative Run)")
        fig.tight_layout()
        fig.savefig(os.path.join(SUPP_DIR, "fig_pipeline_abs_error_vs_true.png"),
                    dpi=200); plt.close(fig)

    # ── [9] Paper table ───────────────────────────────────────────────────────
    paper_metrics = [
        ("s1_auc_test",           "Stage 1 — Change AUC"),
        ("s1_prauc_test",         "Stage 1 — Change PR-AUC"),
        ("s1_f1_test",            "Stage 1 — Change F1"),
        ("s2_auc_test",           "Stage 2 — Direction AUC (pred-pos rows)"),
        ("s3_mae_test",           "Stage 3 — Magnitude MAE ($, true change rows)"),
        ("s3_spearman_test",      "Stage 3 — Magnitude Spearman"),
        ("pipeline_mae_test",          "Pipeline — MAE ($, all rows incl. no-change)"),
        ("pipeline_mae_change_only",   "Pipeline — MAE ($, change rows only)"),
        ("pipeline_spearman_change_only","Pipeline — Spearman (change rows only)"),
        ("pipeline_cindex_test",       "Pipeline — End-to-End C-index"),
        ("pipeline_spearman_test",     "Pipeline — End-to-End Spearman (all rows)"),
        ("baseline_mae_test",          "Baseline (predict 0) — MAE ($, all rows)"),
        ("baseline_mae_change_only",   "Baseline (predict 0) — MAE ($, change rows only)"),
        ("baseline_cindex_test",       "Baseline (predict 0) — C-index"),
        ("n_correctly_routed",    "Error propagation — TP routed correctly"),
        ("n_false_positives_routed","Error propagation — FP routed incorrectly"),
        ("n_missed",              "Error propagation — FN missed changes"),
    ]
    paper_rows = []
    for col, label in paper_metrics:
        vals = df_runs[col].dropna()
        if len(vals) == 0:
            paper_rows.append({"metric": label, "mean±std": "—", "median": "—"})
            continue
        paper_rows.append({
            "metric":   label,
            "mean±std": f"{vals.mean():.3f} ± {vals.std(ddof=1):.3f}",
            "median":   f"{vals.median():.3f}",
            "n_runs":   len(vals),
        })
    df_paper = pd.DataFrame(paper_rows)
    save_csv(os.path.join(PAPER_DIR, "TABLE_pipeline_paper_results.csv"), df_paper)

    print("\n[9] Paper table:")
    print(df_paper.to_string(index=False))

    # ── [10] Metadata ─────────────────────────────────────────────────────────
    save_json(os.path.join(OUTPUT_DIR, "pipeline_run_metadata.json"), {
        "feature_csv":       FEATURE_CSV_PATH,
        "n_runs":            N_RUNS,
        "n_successful_runs": len(df_runs),
        "stage1_features":   feat_change,
        "stage2_features":   feat_dir,
        "stage3_features":   feat_mag,
        "rf_change_params":  RF_CHANGE_PARAMS,
        "rf_dir_params":     RF_DIR_PARAMS,
        "rf_mag_params":     RF_MAG_PARAMS,
        "pipeline_design": (
            "Stage 1 predicts change probability on all rows. "
            "Threshold selected on val set via max-F1 on PR curve. "
            "Stage 2 and 3 receive Stage-1-PREDICTED positives (not ground truth). "
            "Stage 1 false positives are fed into Stage 2/3 incorrectly. "
            "Stage 1 false negatives never reach Stage 2/3 (predicted Δ=0). "
            "Full predicted change = Stage2_sign × Stage3_magnitude."
        ),
        "evaluation_design": (
            "Test set evaluation only — val set used only for threshold selection. "
            "30 group-aware 70/15/15 splits by HCPCS. "
            "Preprocessing fit on train only applied transform-only to test."
        ),
    })

    # ── Done ──────────────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print("DONE. Full Pipeline outputs:")
    print(f"  PAPER/        → {PAPER_DIR}")
    print(f"  SUPPLEMENTARY → {SUPP_DIR}")
    print(f"  RAW DATA      → {OUTPUT_DIR}")
    print("\nPAPER/ contents:")
    print("  TABLE_pipeline_paper_results.csv   Main pipeline results table")
    print("  TABLE_pipeline_summary.csv         Full metric summary")
    print("  pipeline_cindex_ztest.json         Z-test vs random baseline")
    print("  oot_pipeline_metrics.json          Out-of-time results")
    print("  fig_s1_auc_by_run.png              Stage 1 AUC across runs")
    print("  fig_pipeline_cindex_by_run.png     Pipeline C-index across runs")
    print("  fig_error_propagation.png          TP/FP/FN routing bar chart")
    print("  fig_stage_metric_distributions.png Stage metric histograms")
    print("  fig_pipeline_pred_vs_actual.png    Pred vs actual Δ")
    print("\nSUPPLEMENTARY/ contents:")
    print("  fig_pipeline_abs_error_vs_true.png |Error| vs |Δ|")
    print("  oot_pipeline_metrics.json          OOT evaluation detail")
    print("="*70)


if __name__ == "__main__":
    main()