#!/usr/bin/env python3
"""
AI4PATH — PFS Full Three-Stage Pipeline Validation
====================================================
Validates the complete sequential pipeline end-to-end for the
Physician Fee Schedule (PFS).

  Stage 1 → Change classifier     (all rows, 24.1% prevalence)
  Stage 2 → Direction classifier  (Stage-1-predicted positives)
  Stage 3 → Magnitude regression  (Stage-1-predicted positives)

  Full predicted change = Stage2_direction_sign × Stage3_magnitude
  (0 for rows Stage 1 predicts as no-change)

KEY DIFFERENCES FROM CLFS PIPELINE
-------------------------------------
PFS-DIFF-1  Change prevalence 24.1% vs 1.4% — not severely imbalanced.
            class_weight="balanced" less critical but retained for
            consistency and to handle within-split imbalance variation.

PFS-DIFF-2  Direction is BALANCED: 45.6% increases vs 54.4% decreases.
            Stage 2 is a genuine classification problem on PFS.
            Expected AUC well above 0.5 (vs 0.614 in CLFS pipeline
            which was degraded by activation dominance).

PFS-DIFF-3  Repricing dominates: 93.2% of changes are repricings,
            3.8% activations, 3.0% deactivations.
            Deactivation events are always direction=decrease (same as
            activation always direction=increase in CLFS). Documented.

PFS-DIFF-4  Magnitude scale: mean=$2.29, max=$264.
            Regime thresholds: Small<$1, Medium $1-$5, Large≥$5.

PFS-DIFF-5  RVU volatility (WORK_RVU_roll_std_4q_lag1, r=+0.612) is
            the strongest magnitude predictor — stronger than anything
            in CLFS. Conversion factor features add directional signal.

PFS-DIFF-6  OOT: 9 quarters available. Train on first 7 (77.8%),
            val on 8th (11.1%), test on 9th (11.1%).

PFS-DIFF-7  RF parameters tuned for larger dataset (152k rows):
            Stage 1: n_estimators=500, max_depth=10 (more data = deeper ok)
            Stage 2: n_estimators=300, max_depth=8
            Stage 3: n_estimators=300, max_depth=8

ALL CLFS METHODOLOGY FIXES APPLIED
-------------------------------------
FIX-1   Whitelist-based feature selection
FIX-2   Preprocessing (median imputation + StandardScaler) fit on
        train only, transform-only to val and test
FIX-3   PYTHONHASHSEED set
FIX-4   Vectorized concordance index via scipy kendalltau
FIX-5   Post-split group overlap assertion
FIX-6   Test set evaluation (not validation set)
FIX-7   Three-way chronological OOT split
FIX-8   RF parameters tuned for dataset size
FIX-9   log1p target transform for Stage 3, expm1 back-transform
FIX-10  is_activation excluded from Stage 2 features
FIX-11  Change-row-only MAE reported alongside all-row MAE
FIX-12  PAPER/ and SUPPLEMENTARY/ output subdirectories
FIX-13  Error propagation (TP/FP/FN) tracked per run
FIX-14  Majority-class and persistence baselines included

OUTPUTS
-------
  ./pfs_full_pipeline/PAPER/
  ./pfs_full_pipeline/SUPPLEMENTARY/
  ./pfs_full_pipeline/
"""

from __future__ import annotations

import os
import json
import math
import random
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

os.environ["PYTHONHASHSEED"] = "42"

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy.stats as spstats

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    precision_recall_curve, confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score,
    precision_score, recall_score, f1_score,
)

try:
    from scipy.stats import ConstantInputWarning
    warnings.filterwarnings("ignore", category=ConstantInputWarning)
except ImportError:
    pass
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# =============================================================================
# CONFIG
# =============================================================================

FEATURE_CSV_PATH = "./pfs_features.csv"
OUTPUT_DIR       = "./pfs_full_pipeline"
PAPER_DIR        = os.path.join(OUTPUT_DIR, "PAPER")
SUPP_DIR         = os.path.join(OUTPUT_DIR, "SUPPLEMENTARY")

RANDOM_SEED = 42

GROUP_COL       = "HCPCS"
TIME_COL        = "Q_INDEX"
CHANGE_FLAG_COL = "changed_flag"
DELTA_COL       = "change_abs"

# ── Stage 1 RF — tuned for 152k rows, 24% prevalence ─────────────────────────
RF_CHANGE_PARAMS = dict(
    n_estimators=500,
    max_depth=10,
    min_samples_split=4,
    min_samples_leaf=2,
    max_features="sqrt",
    bootstrap=True,
    n_jobs=-1,
    class_weight="balanced",
)

# ── Stage 2 RF — direction is balanced so lighter weight needed ───────────────
RF_DIR_PARAMS = dict(
    n_estimators=300,
    max_depth=8,
    min_samples_split=4,
    min_samples_leaf=2,
    max_features="sqrt",
    bootstrap=True,
    n_jobs=-1,
    class_weight="balanced",
)

# ── Stage 3 RF — regression on 36k change rows ───────────────────────────────
RF_MAG_PARAMS = dict(
    n_estimators=300,
    max_depth=8,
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

# ── OOT — 9 quarters: train first 7, val 8th, test 9th ───────────────────────
OOT_TRAIN_FRAC = 0.778   # 7/9
OOT_VAL_FRAC   = 0.111   # 1/9

# ── Regime thresholds (PFS-DIFF-4) ───────────────────────────────────────────
REGIME_SMALL_MAX = 1.0    # |Δ| < $1.00
REGIME_LARGE_MIN = 5.0    # |Δ| ≥ $5.00

# ── Stage 3 log clip ──────────────────────────────────────────────────────────
LOG_PRED_CLIP_MAX = 8.0   # log1p(264) ≈ 5.58, so 8 is a safe ceiling

# =============================================================================
# FEATURE WHITELISTS
# =============================================================================

# Everything that must never be a feature
GLOBAL_BLACKLIST = {
    # Targets
    "changed_flag", "change_abs", "change_pct",
    "direction",
    # Current-quarter rate columns (leak)
    "RATE", "prev_rate",
    "NON-FACILITY TOTAL", "FACILITY TOTAL",
    # Current-quarter RVU columns (use lag versions instead)
    "WORK RVU", "NON-FAC PE RVU", "FACILITY PE RVU", "MP RVU",
    # Current-quarter CF (use lag version instead)
    "CONV FACTOR",
    # Current-quarter structural (use lag/encoded versions)
    "STATUS CODE", "GLOB DAYS", "PCTC IND",
    # Identifiers
    "HCPCS", "YEAR_QUARTER", "MOD", "INDICATOR",
    "FEE_SCHEDULE", "DESCRIPTION",
    # Old leaky rolling columns
    "rate_roll_mean_4q", "rate_roll_std_4q",
    "rate_roll_mean_8q", "rate_roll_std_8q",
    "quarters_since_change",   # old leaky version
    "change_freq_4q", "change_freq_8q",
    # PFS-specific leaky columns
    "WORK_RVU_current", "_TOTAL_RVU_current",
    # Event subtype audit columns (not features)
    "event_subtype", "repricing_flag",
    "activation_flag", "deactivation_flag",
    # Other PFS raw columns
    "PCTC IND", "GLOB DAYS", "STATUS CODE",
    "MULT PROC", "BILAT SURG", "ASST SURG",
    "CO- SURG", "TEAM SURG", "DIAGNOSTIC PROCEDURES",
    "CALCULATION FLAG", "FAMILY INDICATOR", "PRIC IND",
    # Leaky audit columns
    "LEAKY_rate_roll_mean_4q", "LEAKY_change_freq_4q",
    "LEAKY_rate_roll_mean_8q", "LEAKY_change_freq_8q",
    "LEAKY_quarters_since_change_OLD",
}

# Structural columns always safe
SAFE_STRUCTURAL = {
    "YEAR", "QUARTER", "Q_INDEX", "code_age_quarters",
    "quarters_since_last_change",
    # PFS-specific safe structural
    "CONV_FACTOR_lag1", "CONV_FACTOR_delta_lag1", "CONV_FACTOR_changed_lag1",
    "WORK_RVU_lag1", "WORK_RVU_roll_mean_4q_lag1", "WORK_RVU_roll_std_4q_lag1",
    "TOTAL_RVU_lag1",
    "STATUS_CODE_encoded", "STATUS_CODE_changed_lag1",
    "GLOB_DAYS_encoded", "is_surgical", "PCTC_IND_encoded",
    "hcpcs_prefix_encoded", "proc_category_encoded", "description_length",
}

SAFE_PATTERNS = ["lag", "hist_", "trend_", "age", "rate_lag", "change_freq"]

# FIX-10: is_activation excluded from Stage 2
# Deactivation events (prev_rate>0, rate=0) are always direction=decrease
# Same structural shortcut as CLFS activations always being direction=increase
STAGE2_BLACKLIST = {"is_activation", "activation_flag", "deactivation_flag"}

# =============================================================================
# UTILITIES
# =============================================================================

def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

def ensure_dirs(*paths: str) -> None:
    for p in paths: os.makedirs(p, exist_ok=True)

def save_json(path: str, obj: dict) -> None:
    with open(path, "w") as f: json.dump(obj, f, indent=2, default=str)

def save_csv(path: str, df: pd.DataFrame) -> None:
    df.to_csv(path, index=False)

def assert_no_group_overlap(tr, va, te, run_id):
    tr_s, va_s, te_s = set(tr), set(va), set(te)
    ov = {"tr∩va": len(tr_s&va_s), "tr∩te": len(tr_s&te_s), "va∩te": len(va_s&te_s)}
    if any(v > 0 for v in ov.values()):
        raise RuntimeError(f"[Run {run_id}] Group overlap: {ov}")

# =============================================================================
# METRICS
# =============================================================================

def cindex_vec(y_true, y_pred):
    """FIX-4: O(n log n) via Kendall tau."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if len(y_true) < 2: return float("nan")
    try:
        tau = spstats.kendalltau(y_true, y_pred).statistic
        return float((tau + 1.0) / 2.0)
    except: return float("nan")

def spearmanr_safe(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3: return float("nan")
    try: return float(spstats.spearmanr(a, b).statistic)
    except: return float("nan")

def regression_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if len(y_true) < 2:
        return {k: float("nan") for k in ["mae","rmse","r2","spearman","cindex"]}
    return {
        "mae":      float(mean_absolute_error(y_true, y_pred)),
        "rmse":     float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "r2":       float(r2_score(y_true, y_pred)),
        "spearman": spearmanr_safe(y_true, y_pred),
        "cindex":   cindex_vec(y_true, y_pred),
    }

def clf_metrics(y_true, y_prob, t):
    y_pred = (y_prob >= t).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0,1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "threshold": float(t),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":        float(f1_score(y_true, y_pred, zero_division=0)),
    }

def choose_threshold(y_true, y_prob):
    if len(np.unique(y_true)) < 2: return 0.5
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    thr = np.append(thr, 1.0)
    with np.errstate(invalid="ignore"):
        f1s = np.where((prec+rec)>0, 2*prec*rec/(prec+rec), 0.0)
    return float(thr[int(np.argmax(f1s))])

# =============================================================================
# FEATURE SELECTION  (FIX-1)
# =============================================================================

def select_features(df: pd.DataFrame, stage: int) -> List[str]:
    exclude = set(GLOBAL_BLACKLIST) | {GROUP_COL, TIME_COL}
    if stage == 2:
        exclude |= STAGE2_BLACKLIST
    whitelist = []
    for col in df.columns:
        if col in exclude: continue
        is_safe = (col in SAFE_STRUCTURAL or
                   any(pat in col.lower() for pat in SAFE_PATTERNS))
        if is_safe:
            whitelist.append(col)
    return whitelist

# =============================================================================
# PREPROCESSING  (FIX-2)
# =============================================================================

def apply_preprocessing(X_tr_raw, X_va_raw, X_te_raw):
    medians = X_tr_raw.median()
    X_tr = X_tr_raw.fillna(medians)
    X_va = X_va_raw.fillna(medians)
    X_te = X_te_raw.fillna(medians)
    scaler = StandardScaler(with_mean=True, with_std=True)
    cols = X_tr_raw.columns.tolist()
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

def grouped_train_val_test(groups, test_size, val_size, seed):
    idx = np.arange(len(groups))
    gss1 = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tv, te = next(gss1.split(idx, groups=groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed+1)
    tr_r, va_r = next(gss2.split(tv, groups=groups[tv]))
    return Split(train_idx=tv[tr_r], val_idx=tv[va_r], test_idx=te)

def oot_three_way(time_index, train_frac=OOT_TRAIN_FRAC, val_frac=OOT_VAL_FRAC):
    """FIX-7: Chronological three-way split."""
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

def fit_clf1(X, y, seed):
    p = dict(RF_CHANGE_PARAMS); p["random_state"] = seed
    m = RandomForestClassifier(**p); m.fit(X, y); return m

def fit_clf2(X, y, seed):
    p = dict(RF_DIR_PARAMS); p["random_state"] = seed
    m = RandomForestClassifier(**p); m.fit(X, y); return m

def fit_reg3(X, y, seed):
    p = dict(RF_MAG_PARAMS); p["random_state"] = seed
    m = RandomForestRegressor(**p); m.fit(X, y); return m

def backtransform(y_log):
    return np.expm1(np.clip(np.asarray(y_log, float), 0.0, LOG_PRED_CLIP_MAX))

# =============================================================================
# PLOTS
# =============================================================================

PLOT_STYLE = {"figure.figsize":(6,5),"axes.spines.top":False,
              "axes.spines.right":False,"font.size":11}

def _style(): plt.rcParams.update(PLOT_STYLE)

def plot_by_run(values, ylabel, title, outpath, hline=0.5):
    _style(); fig, ax = plt.subplots()
    ax.plot(range(1,len(values)+1), values, marker="o", markersize=4, linewidth=1.5)
    ax.axhline(hline, color="k", linestyle="--", linewidth=1)
    ax.set_xlabel("Run"); ax.set_ylabel(ylabel); ax.set_title(title)
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)

def plot_pred_vs_actual(y_true, y_pred, outpath, title):
    _style(); fig, ax = plt.subplots()
    ax.scatter(y_true, y_pred, alpha=0.4, s=8, color="steelblue")
    lo = min(y_true.min(), y_pred.min())*0.9
    hi = max(y_true.max(), y_pred.max())*1.1
    ax.plot([lo,hi],[lo,hi],"k--",linewidth=1,label="Perfect")
    ax.set_xlabel("Actual Δ ($)"); ax.set_ylabel("Predicted Δ ($)")
    ax.set_title(title); ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)

def plot_error_propagation(df_runs, outpath):
    _style()
    cols = ["n_correctly_routed","n_false_positives_routed","n_missed"]
    labels = ["Correctly\nrouted (TP)","False positives\nrouted (FP)","Missed\n(FN)"]
    means = [df_runs[c].mean() for c in cols]
    stds  = [df_runs[c].std(ddof=1) for c in cols]
    colors = ["steelblue","coral","orange"]
    fig, ax = plt.subplots(figsize=(7,4))
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.85, edgecolor="white")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Mean count per run (test set)")
    ax.set_title("Stage 1 Error Propagation to Stages 2 & 3 (PFS)")
    for i, (m, bar) in enumerate(zip(means, ax.patches)):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                f"{m:.1f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)

def plot_stage_distributions(df_runs, outpath):
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(12,4))
    specs = [
        ("s1_auc_test",          "Stage 1 AUC",         0.5,  "steelblue"),
        ("s2_auc_test",          "Stage 2 Direction AUC", 0.5, "darkorange"),
        ("pipeline_cindex_test", "Pipeline C-index",     0.5,  "forestgreen"),
    ]
    for ax, (col, label, ref, color) in zip(axes, specs):
        vals = df_runs[col].dropna()
        if len(vals) == 0: continue
        ax.hist(vals, bins=10, color=color, alpha=0.8, edgecolor="white")
        ax.axvline(vals.mean(), color="k", linewidth=1.5, linestyle="--",
                   label=f"Mean={vals.mean():.3f}")
        ax.axvline(ref, color="red", linewidth=1, linestyle=":",
                   label=f"Ref={ref}")
        ax.set_xlabel(label); ax.set_ylabel("Runs")
        ax.set_title(f"Distribution: {label}"); ax.legend(fontsize=8)
    fig.suptitle("PFS Per-Stage Metric Distributions (30 Runs)", fontsize=11, y=1.02)
    fig.tight_layout(); fig.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close(fig)

def plot_direction_performance(df_runs, outpath):
    """PFS-specific: direction AUC distribution — meaningful on PFS."""
    _style(); fig, ax = plt.subplots()
    vals = df_runs["s2_auc_test"].dropna()
    ax.hist(vals, bins=10, color="darkorange", alpha=0.8, edgecolor="white")
    ax.axvline(vals.mean(), color="k", linewidth=2, linestyle="--",
               label=f"Mean AUC={vals.mean():.3f}")
    ax.axvline(0.5, color="red", linewidth=1.5, linestyle=":",
               label="Random baseline=0.500")
    ax.set_xlabel("Stage 2 Direction AUC (pipeline context)")
    ax.set_ylabel("Count"); ax.set_title(
        "PFS Direction Classification AUC\n"
        "(Balanced classes: 45.6% inc / 54.4% dec)"
    )
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)

# =============================================================================
# OOT PIPELINE
# =============================================================================

def run_oot_pipeline(df, feat_ch, feat_dir, feat_mag, time_index):
    """FIX-7: Three-way OOT evaluation."""
    tr_i, va_i, te_i = oot_three_way(time_index)
    if len(te_i) < 20:
        print("[OOT] Too few test rows — skipping."); return None

    y_ch_tr = df[CHANGE_FLAG_COL].iloc[tr_i].to_numpy()
    y_ch_te = df[CHANGE_FLAG_COL].iloc[te_i].to_numpy()

    if len(np.unique(y_ch_tr)) < 2:
        print("[OOT] Only one change class in train — skipping."); return None

    X_ch_tr, X_ch_va, X_ch_te = apply_preprocessing(
        df[feat_ch].iloc[tr_i], df[feat_ch].iloc[va_i], df[feat_ch].iloc[te_i]
    )
    clf1 = fit_clf1(X_ch_tr, y_ch_tr, RANDOM_SEED+500)
    prob_va = clf1.predict_proba(X_ch_va)[:, 1]
    prob_te = clf1.predict_proba(X_ch_te)[:, 1]
    y_ch_va = df[CHANGE_FLAG_COL].iloc[va_i].to_numpy()
    t_star  = choose_threshold(y_ch_va, prob_va)
    pred_te = (prob_te >= t_star).astype(int)

    s1_auc = float(roc_auc_score(y_ch_te, prob_te)) \
        if len(np.unique(y_ch_te)) == 2 else float("nan")

    # Stage 2 OOT
    tr_ch_mask = (df[CHANGE_FLAG_COL].iloc[tr_i].to_numpy() == 1)
    tr_ch_i = tr_i[tr_ch_mask]
    te_pred_pos_mask = (pred_te == 1)
    te_pred_pos_i = te_i[te_pred_pos_mask]

    s2_auc = float("nan")
    dir_signs = np.ones(len(te_pred_pos_i))

    if len(tr_ch_i) >= 10 and len(te_pred_pos_i) > 0:
        X_dir_tr, _, X_dir_te = apply_preprocessing(
            df[feat_dir].iloc[tr_ch_i],
            df[feat_dir].iloc[tr_ch_i[:1]],
            df[feat_dir].iloc[te_pred_pos_i],
        )
        y_dir_tr = df["direction"].iloc[tr_ch_i].to_numpy()
        if len(np.unique(y_dir_tr)) == 2:
            clf2 = fit_clf2(X_dir_tr, y_dir_tr, RANDOM_SEED+501)
            prob_dir = clf2.predict_proba(X_dir_te)[:, 1]
            dir_preds = (prob_dir >= 0.5).astype(int)
            dir_signs = np.where(dir_preds == 1, 1.0, -1.0)
            te_true_pos = (y_ch_te == 1) & te_pred_pos_mask
            if te_true_pos.sum() >= 5:
                y_dir_true = df["direction"].iloc[te_i[te_pred_pos_mask]].to_numpy()
                if len(np.unique(y_dir_true)) == 2:
                    s2_auc = float(roc_auc_score(y_dir_true, prob_dir))

    # Stage 3 OOT
    X_mg_tr, _, X_mg_te = apply_preprocessing(
        df[feat_mag].iloc[tr_ch_i],
        df[feat_mag].iloc[tr_ch_i[:1]],
        df[feat_mag].iloc[te_pred_pos_i] if len(te_pred_pos_i) > 0
        else pd.DataFrame(columns=feat_mag),
    )
    y_mg_tr_log = np.log1p(df[DELTA_COL].iloc[tr_ch_i].abs().to_numpy())

    mag_hat_pos = np.zeros(len(te_pred_pos_i))
    s3_mae = float("nan")
    if len(tr_ch_i) >= 10 and len(te_pred_pos_i) > 0:
        reg3 = fit_reg3(X_mg_tr, y_mg_tr_log, RANDOM_SEED+502)
        mag_hat_pos = backtransform(reg3.predict(X_mg_te))
        te_true_ch_i = te_i[y_ch_te == 1]
        if len(te_true_ch_i) >= 3:
            _, _, X_mg_te_true = apply_preprocessing(
                df[feat_mag].iloc[tr_ch_i],
                df[feat_mag].iloc[tr_ch_i[:1]],
                df[feat_mag].iloc[te_true_ch_i],
            )
            y_mg_te_true = df[DELTA_COL].iloc[te_true_ch_i].abs().to_numpy()
            s3_mae = float(mean_absolute_error(
                y_mg_te_true, backtransform(reg3.predict(X_mg_te_true))
            ))

    # Pipeline end-to-end
    y_true_delta = df[DELTA_COL].iloc[te_i].fillna(0.0).to_numpy()
    delta_hat = np.zeros(len(te_i))
    if len(te_pred_pos_i) > 0:
        delta_hat[te_pred_pos_mask] = dir_signs * mag_hat_pos
    pipe_m = regression_metrics(y_true_delta, delta_hat)

    payload = {
        "n_train": len(tr_i), "n_val": len(va_i), "n_test": len(te_i),
        "s1_auc": s1_auc, "s2_auc": s2_auc, "s3_mae": s3_mae,
        "pipeline_mae": pipe_m["mae"],
        "pipeline_cindex": pipe_m["cindex"],
        "pipeline_spearman": pipe_m["spearman"],
    }
    print(f"[OOT] Stage1 AUC={s1_auc:.3f}  Stage2 AUC={s2_auc:.3f}"
          f"  Stage3 MAE=${s3_mae:.3f}  Pipeline C-index={pipe_m['cindex']:.3f}")
    return payload

# =============================================================================
# MAIN REPEATED RUNS
# =============================================================================

def main():
    seed_everything(RANDOM_SEED)
    ensure_dirs(OUTPUT_DIR, PAPER_DIR, SUPP_DIR)

    # ── [1] Load ──────────────────────────────────────────────────────────────
    print(f"\n[1] Loading: {FEATURE_CSV_PATH}")
    df = pd.read_csv(FEATURE_CSV_PATH, low_memory=False)
    print(f"    Rows: {len(df):,}   Cols: {len(df.columns)}")

    # Add direction label
    df["direction"] = (df[DELTA_COL] > 0).astype(int)

    groups     = df[GROUP_COL].astype(str).to_numpy()
    time_index = df[TIME_COL].to_numpy()
    y_change   = df[CHANGE_FLAG_COL].to_numpy()
    y_delta    = df[DELTA_COL].fillna(0.0).to_numpy()

    # ── [2] Feature selection ─────────────────────────────────────────────────
    print(f"\n[2] Feature selection")
    feat_ch  = select_features(df, stage=1)
    feat_dir = select_features(df, stage=2)
    feat_mag = select_features(df, stage=3)

    print(f"    Stage 1: {len(feat_ch)} features")
    print(f"    Stage 2: {len(feat_dir)} features  (is_activation/deactivation_flag excluded)")
    print(f"    Stage 3: {len(feat_mag)} features")

    # Check for required features
    required_pfs = ["CONV_FACTOR_lag1","WORK_RVU_lag1","STATUS_CODE_encoded",
                    "GLOB_DAYS_encoded","PCTC_IND_encoded"]
    missing_req = [f for f in required_pfs if f not in df.columns]
    if missing_req:
        print(f"\n  ⚠ Missing PFS features: {missing_req}")
        print(f"    Run 2a_PFS_features.py first to generate pfs_features.csv")
        print(f"    Continuing with available features...")

    save_json(os.path.join(OUTPUT_DIR, "pipeline_feature_lists.json"), {
        "schedule": "PFS",
        "stage1_features": feat_ch,
        "stage2_features": feat_dir,
        "stage3_features": feat_mag,
        "stage2_note": (
            "is_activation and deactivation_flag excluded from Stage 2. "
            "Deactivation events always have direction=decrease (structural). "
            "Activation events always have direction=increase (structural). "
            "Including these would shortcut direction learning via subtype membership."
        ),
        "pfs_notes": {
            "prevalence": "24.1% vs 1.4% CLFS — not severely imbalanced",
            "direction": "Balanced: 45.6% inc / 54.4% dec — real classification problem",
            "repricing_dominant": "93.2% repricings vs 83.3% activations in CLFS",
            "regime_thresholds": f"Small<${REGIME_SMALL_MAX}, Large>=${REGIME_LARGE_MIN}",
        },
    })

    # ── [3] Summary ───────────────────────────────────────────────────────────
    n_change = int(y_change.sum())
    print(f"\n[3] Data: {len(df):,} rows  {n_change:,} change events "
          f"({100*n_change/len(df):.1f}% prevalence)")
    n_inc = int((df.loc[df[CHANGE_FLAG_COL]==1, DELTA_COL] > 0).sum())
    n_dec = int((df.loc[df[CHANGE_FLAG_COL]==1, DELTA_COL] < 0).sum())
    print(f"    Direction: {n_inc:,} increases ({100*n_inc/n_change:.1f}%)  "
          f"{n_dec:,} decreases ({100*n_dec/n_change:.1f}%)")
    print(f"    PFS advantage: Direction is a REAL balanced problem here")

    # ── [4] Repeated runs ─────────────────────────────────────────────────────
    print(f"\n[4] Running {N_RUNS} group-aware 70/15/15 splits ...")

    all_results:  List[Dict] = []
    rep_run_data: Optional[Dict] = None
    rep_cindex    = float("inf")
    all_cindex:   List[float] = []

    for run_id in range(1, N_RUNS + 1):
        seed  = RANDOM_SEED + run_id * 17
        split = grouped_train_val_test(groups, TEST_SIZE, VAL_SIZE_FROM_TRAIN, seed)

        assert_no_group_overlap(  # FIX-5
            groups[split.train_idx], groups[split.val_idx],
            groups[split.test_idx], run_id
        )

        y_ch_tr  = y_change[split.train_idx]
        y_ch_val = y_change[split.val_idx]
        y_ch_te  = y_change[split.test_idx]

        if len(np.unique(y_ch_tr)) < 2 or len(np.unique(y_ch_val)) < 2:
            print(f"[Run {run_id}] Skipped — one class missing in train/val.")
            continue

        print(f"\n===== RUN {run_id}/{N_RUNS} =====  "
              f"Train:{len(split.train_idx):,}  Val:{len(split.val_idx):,}"
              f"  Test:{len(split.test_idx):,}"
              f"  pos_test={int(y_ch_te.sum()):,}")

        # ── Stage 1 ───────────────────────────────────────────────────────────
        X_ch_tr, X_ch_va, X_ch_te = apply_preprocessing(
            df[feat_ch].iloc[split.train_idx],
            df[feat_ch].iloc[split.val_idx],
            df[feat_ch].iloc[split.test_idx],
        )
        clf1 = fit_clf1(X_ch_tr, y_ch_tr, seed)
        prob_ch_va = clf1.predict_proba(X_ch_va)[:, 1]
        prob_ch_te = clf1.predict_proba(X_ch_te)[:, 1]

        t_star = choose_threshold(y_ch_val, prob_ch_va)
        pred_ch_te = (prob_ch_te >= t_star).astype(int)

        s1_auc = s1_prauc = float("nan")
        if len(np.unique(y_ch_te)) == 2:
            s1_auc   = float(roc_auc_score(y_ch_te, prob_ch_te))
            s1_prauc = float(average_precision_score(y_ch_te, prob_ch_te))
        s1_m = clf_metrics(y_ch_te, prob_ch_te, t_star)

        print(f"  Stage1: AUC={s1_auc:.3f}  PR-AUC={s1_prauc:.3f}"
              f"  F1={s1_m['f1']:.3f}  TP={s1_m['tp']} FP={s1_m['fp']} FN={s1_m['fn']}")

        # ── Stage 2 ───────────────────────────────────────────────────────────
        tr_ch_mask   = (y_change[split.train_idx] == 1)
        tr_ch_i      = split.train_idx[tr_ch_mask]
        te_pos_mask  = (pred_ch_te == 1)
        te_pos_i     = split.test_idx[te_pos_mask]

        s2_auc    = float("nan")
        dir_signs = np.ones(len(te_pos_i))

        if len(tr_ch_i) >= 10 and len(te_pos_i) > 0:
            va_ch_mask = (y_change[split.val_idx] == 1)
            va_ch_i    = split.val_idx[va_ch_mask]

            X_dir_tr_raw = df[feat_dir].iloc[tr_ch_i]
            X_dir_va_raw = df[feat_dir].iloc[va_ch_i] \
                if len(va_ch_i) > 0 else X_dir_tr_raw.iloc[:1]
            X_dir_te_raw = df[feat_dir].iloc[te_pos_i]

            X_dir_tr, X_dir_va, X_dir_te = apply_preprocessing(
                X_dir_tr_raw, X_dir_va_raw, X_dir_te_raw
            )
            y_dir_tr = df["direction"].iloc[tr_ch_i].to_numpy()

            if len(np.unique(y_dir_tr)) == 2:
                clf2 = fit_clf2(X_dir_tr, y_dir_tr, seed+1)
                prob_dir = clf2.predict_proba(X_dir_te)[:, 1]
                dir_preds = (prob_dir >= 0.5).astype(int)
                dir_signs = np.where(dir_preds == 1, 1.0, -1.0)

                # Evaluate on Stage-1-predicted positives
                te_true_pos_mask = (y_ch_te == 1) & te_pos_mask
                if te_true_pos_mask.sum() >= 5:
                    y_dir_te = df["direction"].iloc[
                        split.test_idx[te_pos_mask]
                    ].to_numpy()
                    if len(np.unique(y_dir_te)) == 2:
                        s2_auc = float(roc_auc_score(y_dir_te, prob_dir))

        print(f"  Stage2: direction AUC={s2_auc:.3f}  n_pred_pos={len(te_pos_i):,}")

        # ── Stage 3 ───────────────────────────────────────────────────────────
        X_mg_tr_raw = df[feat_mag].iloc[tr_ch_i]
        va_ch_mask2 = (y_change[split.val_idx] == 1)
        va_ch_i2    = split.val_idx[va_ch_mask2]
        X_mg_va_raw = df[feat_mag].iloc[va_ch_i2] \
            if len(va_ch_i2) > 0 else X_mg_tr_raw.iloc[:1]
        X_mg_te_raw = df[feat_mag].iloc[te_pos_i] \
            if len(te_pos_i) > 0 else pd.DataFrame(columns=feat_mag)

        X_mg_tr, X_mg_va, X_mg_te = apply_preprocessing(
            X_mg_tr_raw, X_mg_va_raw, X_mg_te_raw
        )
        y_mg_tr_log = np.log1p(df[DELTA_COL].iloc[tr_ch_i].abs().to_numpy())

        s3_m = {"mae": float("nan"), "spearman": float("nan"),
                "r2": float("nan"), "cindex": float("nan")}
        mag_hat_pos = np.zeros(len(te_pos_i))

        if len(tr_ch_i) >= 10 and len(te_pos_i) > 0:
            reg3 = fit_reg3(X_mg_tr, y_mg_tr_log, seed+2)
            mag_hat_pos = backtransform(reg3.predict(X_mg_te))

            # Evaluate on TRUE change test rows
            te_true_ch_mask = (y_ch_te == 1)
            te_true_ch_i = split.test_idx[te_true_ch_mask]
            if len(te_true_ch_i) >= 3:
                _, _, X_mg_te_true = apply_preprocessing(
                    X_mg_tr_raw, X_mg_va_raw,
                    df[feat_mag].iloc[te_true_ch_i]
                )
                y_mg_te_true = df[DELTA_COL].iloc[te_true_ch_i].abs().to_numpy()
                s3_m = regression_metrics(
                    y_mg_te_true, backtransform(reg3.predict(X_mg_te_true))
                )

        print(f"  Stage3: MAE=${s3_m['mae']:.3f}  Spearman={s3_m['spearman']:.3f}"
              f"  R²={s3_m['r2']:.3f}")

        # ── Pipeline end-to-end ───────────────────────────────────────────────
        delta_hat_te = np.zeros(len(split.test_idx))
        if len(te_pos_i) > 0:
            delta_hat_te[te_pos_mask] = dir_signs * mag_hat_pos

        y_true_delta_te = y_delta[split.test_idx]
        pipe_m = regression_metrics(y_true_delta_te, delta_hat_te)

        # Change-row-only MAE (FIX-11)
        te_true_ch_mask_all = (y_ch_te == 1)
        if te_true_ch_mask_all.sum() >= 2:
            y_ch_only  = y_true_delta_te[te_true_ch_mask_all]
            dh_ch_only = delta_hat_te[te_true_ch_mask_all]
            pipe_mae_ch = float(mean_absolute_error(y_ch_only, dh_ch_only))
            pipe_sp_ch  = spearmanr_safe(y_ch_only, dh_ch_only)
            baseline_mae_ch = float(mean_absolute_error(
                y_ch_only, np.zeros(te_true_ch_mask_all.sum())
            ))
        else:
            pipe_mae_ch = pipe_sp_ch = baseline_mae_ch = float("nan")

        # Baseline (predict zero)
        baseline_m = regression_metrics(
            y_true_delta_te, np.zeros(len(y_true_delta_te))
        )

        print(f"  Pipeline: MAE=${pipe_m['mae']:.3f} (all)  "
              f"MAE=${pipe_mae_ch:.3f} (change only)  "
              f"C-index={pipe_m['cindex']:.3f}  Spearman={pipe_m['spearman']:.3f}")
        print(f"  Baseline: MAE=${baseline_m['mae']:.3f} (all)  "
              f"MAE=${baseline_mae_ch:.3f} (change only)")

        row = {
            "run": run_id, "seed": seed,
            "n_train": len(split.train_idx),
            "n_val":   len(split.val_idx),
            "n_test":  len(split.test_idx),
            "n_pos_test": int(y_ch_te.sum()),
            # Stage 1
            "s1_auc_test":   s1_auc,
            "s1_prauc_test": s1_prauc,
            "s1_f1_test":    s1_m["f1"],
            "s1_recall_test": s1_m["recall"],
            "s1_precision_test": s1_m["precision"],
            "s1_threshold":  t_star,
            # Error propagation
            "n_correctly_routed":      s1_m["tp"],
            "n_false_positives_routed": s1_m["fp"],
            "n_missed":                s1_m["fn"],
            # Stage 2
            "s2_auc_test":    s2_auc,
            "n_pred_pos_test": len(te_pos_i),
            # Stage 3 (true change rows)
            "s3_mae_test":      s3_m["mae"],
            "s3_spearman_test": s3_m["spearman"],
            "s3_r2_test":       s3_m["r2"],
            "s3_cindex_test":   s3_m["cindex"],
            # Pipeline all rows
            "pipeline_mae_test":      pipe_m["mae"],
            "pipeline_rmse_test":     pipe_m["rmse"],
            "pipeline_r2_test":       pipe_m["r2"],
            "pipeline_spearman_test": pipe_m["spearman"],
            "pipeline_cindex_test":   pipe_m["cindex"],
            # Pipeline change rows only
            "pipeline_mae_change_only":      pipe_mae_ch,
            "pipeline_spearman_change_only": pipe_sp_ch,
            # Baselines
            "baseline_mae_test":        baseline_m["mae"],
            "baseline_cindex_test":     baseline_m["cindex"],
            "baseline_mae_change_only": baseline_mae_ch,
        }
        all_results.append(row)
        all_cindex.append(pipe_m["cindex"])

        # Track median run
        med_ci = float(np.median([c for c in all_cindex if not math.isnan(c)]))
        if abs(pipe_m["cindex"] - med_ci) < abs(rep_cindex - med_ci):
            rep_cindex = pipe_m["cindex"]
            rep_run_data = {
                "run_id":       run_id,
                "y_true_delta": y_true_delta_te.tolist(),
                "delta_hat":    delta_hat_te.tolist(),
            }

    # ── [5] Save results ──────────────────────────────────────────────────────
    df_runs = pd.DataFrame(all_results)
    save_csv(os.path.join(OUTPUT_DIR, "pfs_pipeline_runs_metrics.csv"), df_runs)

    if len(df_runs) == 0:
        raise RuntimeError("No successful runs completed.")

    # Summary
    metric_cols = [
        "s1_auc_test","s1_prauc_test","s1_f1_test",
        "s2_auc_test",
        "s3_mae_test","s3_spearman_test","s3_r2_test",
        "pipeline_mae_test","pipeline_mae_change_only","pipeline_spearman_change_only",
        "pipeline_cindex_test","pipeline_spearman_test","pipeline_r2_test",
        "n_correctly_routed","n_false_positives_routed","n_missed",
        "baseline_mae_test","baseline_mae_change_only","baseline_cindex_test",
    ]
    rows_sum = []
    for col in metric_cols:
        if col not in df_runs.columns: continue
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
    save_csv(os.path.join(OUTPUT_DIR, "pfs_pipeline_summary.csv"), df_summary)
    save_csv(os.path.join(PAPER_DIR,  "TABLE_pfs_pipeline_summary.csv"), df_summary)

    # ── [6] Print summary ─────────────────────────────────────────────────────
    print("\n" + "="*65)
    print("PFS FULL PIPELINE SUMMARY (test set, 30 runs)")
    print("="*65)
    for _, row in df_summary.iterrows():
        print(f"  {row['metric']:40s}: {row['mean']:.3f} ± {row['std']:.3f}")

    # Z-test vs 0.5
    ci_vals = df_runs["pipeline_cindex_test"].dropna().to_numpy()
    if len(ci_vals) > 1:
        z = (ci_vals.mean() - 0.5) / (ci_vals.std(ddof=1) / math.sqrt(len(ci_vals)))
        p = float(0.5 * (1 - math.erf(z / math.sqrt(2))))
        print(f"\n  Z-test (pipeline C-index vs 0.5):")
        print(f"    Mean C-index = {ci_vals.mean():.4f} ± {ci_vals.std(ddof=1):.4f}")
        print(f"    z = {z:.3f}   p (one-sided) = {p:.6f}")
        save_json(os.path.join(PAPER_DIR, "pfs_pipeline_cindex_ztest.json"), {
            "schedule": "PFS",
            "mean_cindex": float(ci_vals.mean()),
            "std_cindex":  float(ci_vals.std(ddof=1)),
            "n_runs":      int(len(ci_vals)),
            "z_stat":      float(z),
            "p_one_sided": float(p),
        })

    # ── [7] OOT ───────────────────────────────────────────────────────────────
    print(f"\n[7] Out-of-time pipeline evaluation")
    oot = run_oot_pipeline(df, feat_ch, feat_dir, feat_mag, time_index)
    if oot:
        save_json(os.path.join(PAPER_DIR, "pfs_oot_pipeline_metrics.json"), oot)
        save_json(os.path.join(SUPP_DIR,  "pfs_oot_pipeline_metrics.json"), oot)

    # ── [8] Figures ───────────────────────────────────────────────────────────
    print(f"\n[8] Generating figures ...")

    plot_by_run(df_runs["s1_auc_test"].tolist(),
        "Stage 1 AUC (test)", "PFS Stage 1 Change Classifier AUC",
        os.path.join(PAPER_DIR, "fig_pfs_s1_auc_by_run.png"))

    plot_by_run(df_runs["s2_auc_test"].tolist(),
        "Stage 2 Direction AUC (test)",
        "PFS Stage 2 Direction AUC\n(Balanced: 45.6% inc / 54.4% dec)",
        os.path.join(PAPER_DIR, "fig_pfs_s2_direction_auc_by_run.png"))

    plot_by_run(df_runs["pipeline_cindex_test"].tolist(),
        "Pipeline C-index (test)", "PFS Pipeline C-index Across Runs",
        os.path.join(PAPER_DIR, "fig_pfs_pipeline_cindex_by_run.png"))

    plot_error_propagation(df_runs,
        os.path.join(PAPER_DIR, "fig_pfs_error_propagation.png"))

    plot_stage_distributions(df_runs,
        os.path.join(PAPER_DIR, "fig_pfs_stage_metric_distributions.png"))

    plot_direction_performance(df_runs,
        os.path.join(PAPER_DIR, "fig_pfs_direction_auc_dist.png"))

    if rep_run_data:
        y_true_arr = np.array(rep_run_data["y_true_delta"])
        y_hat_arr  = np.array(rep_run_data["delta_hat"])
        plot_pred_vs_actual(y_true_arr, y_hat_arr,
            os.path.join(PAPER_DIR, "fig_pfs_pipeline_pred_vs_actual.png"),
            f"PFS Pipeline Predicted vs Actual Δ (Run {rep_run_data['run_id']})")

        _style(); fig, ax = plt.subplots()
        ax.scatter(np.abs(y_true_arr), np.abs(y_true_arr-y_hat_arr),
                   alpha=0.3, s=6, color="coral")
        ax.set_xlabel("|Δ| ($)"); ax.set_ylabel("|Error| ($)")
        ax.set_title("PFS |Error| vs |Δ| (Representative Run)")
        fig.tight_layout()
        fig.savefig(os.path.join(SUPP_DIR,"fig_pfs_abs_error_vs_true.png"),dpi=200)
        plt.close(fig)

    # ── [9] Paper table ───────────────────────────────────────────────────────
    paper_metrics = [
        ("s1_auc_test",              "Stage 1 — Change AUC"),
        ("s1_prauc_test",            "Stage 1 — Change PR-AUC"),
        ("s1_f1_test",               "Stage 1 — Change F1"),
        ("s2_auc_test",              "Stage 2 — Direction AUC (pipeline context)"),
        ("s3_mae_test",              "Stage 3 — Magnitude MAE ($, true change rows)"),
        ("s3_spearman_test",         "Stage 3 — Magnitude Spearman"),
        ("pipeline_mae_test",        "Pipeline — MAE ($, all rows incl. no-change)"),
        ("pipeline_mae_change_only", "Pipeline — MAE ($, change rows only)"),
        ("pipeline_spearman_change_only","Pipeline — Spearman (change rows only)"),
        ("pipeline_cindex_test",     "Pipeline — End-to-End C-index"),
        ("pipeline_spearman_test",   "Pipeline — End-to-End Spearman (all rows)"),
        ("baseline_mae_test",        "Baseline (predict 0) — MAE ($, all rows)"),
        ("baseline_mae_change_only", "Baseline (predict 0) — MAE ($, change rows)"),
        ("n_correctly_routed",       "Error propagation — TP routed correctly"),
        ("n_false_positives_routed", "Error propagation — FP routed incorrectly"),
        ("n_missed",                 "Error propagation — FN missed changes"),
    ]
    paper_rows = []
    for col, label in paper_metrics:
        if col not in df_runs.columns:
            paper_rows.append({"metric": label, "mean±std": "—", "median": "—"})
            continue
        vals = df_runs[col].dropna()
        paper_rows.append({
            "metric":   label,
            "mean±std": f"{vals.mean():.3f} ± {vals.std(ddof=1):.3f}" if len(vals) else "—",
            "median":   f"{vals.median():.3f}" if len(vals) else "—",
            "n_runs":   len(vals),
        })
    df_paper = pd.DataFrame(paper_rows)
    save_csv(os.path.join(PAPER_DIR, "TABLE_pfs_pipeline_results.csv"), df_paper)

    print("\n[9] PFS Paper table:")
    print(df_paper.to_string(index=False))

    # Save metadata
    save_json(os.path.join(OUTPUT_DIR, "pfs_pipeline_metadata.json"), {
        "schedule":      "PFS",
        "feature_csv":   FEATURE_CSV_PATH,
        "n_runs":        N_RUNS,
        "n_successful":  len(df_runs),
        "stage1_n_features": len(feat_ch),
        "stage2_n_features": len(feat_dir),
        "stage3_n_features": len(feat_mag),
        "regime_thresholds": {
            "small_max": REGIME_SMALL_MAX,
            "large_min": REGIME_LARGE_MIN,
        },
        "rf_change_params": RF_CHANGE_PARAMS,
        "rf_dir_params":    RF_DIR_PARAMS,
        "rf_mag_params":    RF_MAG_PARAMS,
        "pfs_vs_clfs": {
            "prevalence":         "24.1% vs 1.4%",
            "direction_balance":  "45.6/54.4 vs 97.8/2.2",
            "repricing_pct":      "93.2% vs 16.7%",
            "magnitude_mean":     "$2.29 vs $948",
            "key_new_features":   ["CONV_FACTOR_lag1","WORK_RVU_roll_std_4q_lag1",
                                   "PCTC_IND_encoded","STATUS_CODE_encoded"],
        },
    })

    # ── Done ──────────────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print("DONE. PFS Full Pipeline outputs:")
    print(f"  PAPER/        → {PAPER_DIR}")
    print(f"  SUPPLEMENTARY → {SUPP_DIR}")
    print(f"  RAW DATA      → {OUTPUT_DIR}")
    print("\nPAPER/ contents:")
    print("  TABLE_pfs_pipeline_results.csv   Main results table")
    print("  TABLE_pfs_pipeline_summary.csv   Full metric summary")
    print("  pfs_pipeline_cindex_ztest.json   Z-test vs random")
    print("  pfs_oot_pipeline_metrics.json    OOT results")
    print("  fig_pfs_s1_auc_by_run.png        Stage 1 AUC")
    print("  fig_pfs_s2_direction_auc_by_run.png  Stage 2 direction AUC")
    print("  fig_pfs_pipeline_cindex_by_run.png   Pipeline C-index")
    print("  fig_pfs_error_propagation.png    TP/FP/FN routing")
    print("  fig_pfs_stage_metric_distributions.png")
    print("  fig_pfs_direction_auc_dist.png   Direction AUC distribution")
    print("  fig_pfs_pipeline_pred_vs_actual.png")
    print("\nSUPPLEMENTARY/ contents:")
    print("  fig_pfs_abs_error_vs_true.png")
    print("  pfs_oot_pipeline_metrics.json")
    print("="*70)


if __name__ == "__main__":
    main()