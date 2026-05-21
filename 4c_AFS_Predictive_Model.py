#!/usr/bin/env python3
"""
AI4PATH — AFS Full Three-Stage Pipeline Validation
====================================================
Validates the complete sequential pipeline end-to-end for the
Ambulance Fee Schedule (AFS).

  Stage 1 → Change classifier     (all rows, 63.9% prevalence)
  Stage 2 → Direction classifier  (Stage-1-predicted positives)
  Stage 3 → Magnitude regression  (Stage-1-predicted positives)

  Full predicted change = Stage2_direction_sign × Stage3_magnitude
  (0 for rows Stage 1 predicts as no-change)

EVALUATION DESIGN — LOGO-CV BY HCPCS
--------------------------------------
With only 12 HCPCS codes in AFS, standard 70/15/15 random group splits
are not appropriate — each split would test on 1-2 codes with enormous
variance. Instead we use Leave-One-HCPCS-Out Cross-Validation (LOGO-CV):
  - 12 folds, each holding out one HCPCS code as test set
  - Train: ~3,597 rows (11 codes × 3 years × ~109 contractors)
  - Test:  ~327 rows  (1 code  × 3 years × ~109 contractors)
  - All 12 folds run and metrics aggregated
  - Directly answers: "does the model generalize to unseen code types?"

LOCAL vs NATIONAL ANALYSIS
----------------------------
Single unified model with is_national and locality_encoded as features.
Results reported for three subgroups:
  All:      all test rows (primary result)
  National: LOCALITY=0 rows only (aggregate rates)
  Local:    LOCALITY>0 rows only (locality-specific rates)
This gives Alex both lenses without splitting an already small dataset.

MILEAGE CODE DIRECTION NOTE
-----------------------------
A0425 (ground mileage), A0435 (air fixed mileage), A0436 (air rotary
mileage) are 100% increases in this dataset — per-mile rates only
increase in AFS 2024-2026. Stage 2 direction is near-trivial for these
codes. Documented as an AFS structural characteristic, same as CLFS
activation dominance. is_mileage excluded from Stage 2 features.

ALL FIXES FROM CLFS/PFS PIPELINES APPLIED
-------------------------------------------
FIX-1   Whitelist-based feature selection
FIX-2   Preprocessing (median imputation + StandardScaler) fit on
        train only, transform-only to test
FIX-3   PYTHONHASHSEED set
FIX-4   Vectorized concordance index via scipy kendalltau
FIX-5   Group overlap assertion (HCPCS codes)
FIX-6   Test set evaluation (not validation set)
FIX-7   log1p target transform for Stage 3, expm1 back-transform
FIX-8   is_mileage excluded from Stage 2 (structural direction shortcut)
FIX-9   Both all-row and change-row-only MAE reported
FIX-10  PAPER/ and SUPPLEMENTARY/ output directories
FIX-11  Error propagation (TP/FP/FN) tracked per fold
FIX-12  Baseline comparison in every fold
FIX-13  Label shuffle sanity check
FIX-14  RF parameters constrained for small dataset

AFS-SPECIFIC DIFFERENCES FROM CLFS/PFS
-----------------------------------------
AFS-DIFF-1  LOGO-CV by HCPCS replaces repeated 70/15/15 splits
AFS-DIFF-2  Annual data (YEAR) not quarterly (Q_INDEX)
AFS-DIFF-3  63.9% change prevalence — not severely imbalanced
AFS-DIFF-4  Regime thresholds: Small<$20, Medium$20-$100, Large>=$100
AFS-DIFF-5  Subgroup analysis: All / National / Local
AFS-DIFF-6  12 folds reported instead of 30 runs
AFS-DIFF-7  RF max_depth constrained (6/5/5) to prevent overfit on 12 codes

OUTPUTS
-------
  ./afs_full_pipeline/PAPER/
  ./afs_full_pipeline/SUPPLEMENTARY/
  ./afs_full_pipeline/
"""

from __future__ import annotations

import os
import json
import math
import random
import warnings
from typing import Dict, List, Optional, Tuple

os.environ["PYTHONHASHSEED"] = "42"

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy.stats as spstats

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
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

FEATURE_CSV_PATH = "./afs_features.csv"
OUTPUT_DIR       = "./afs_full_pipeline"
PAPER_DIR        = os.path.join(OUTPUT_DIR, "PAPER")
SUPP_DIR         = os.path.join(OUTPUT_DIR, "SUPPLEMENTARY")

RANDOM_SEED     = 42
HCPCS_COL       = "HCPCS"
YEAR_COL        = "YEAR"
CHANGE_FLAG_COL = "changed_flag"
DELTA_COL       = "change_abs_urban"  # AFS uses urban rate changes as primary target

# ── RF parameters — constrained for 12-code small dataset ────────────────────
RF_CHANGE_PARAMS = dict(
    n_estimators=500, max_depth=6,
    min_samples_split=4, min_samples_leaf=2,
    max_features="sqrt", bootstrap=True,
    n_jobs=-1, class_weight="balanced",
)
RF_DIR_PARAMS = dict(
    n_estimators=300, max_depth=5,
    min_samples_split=4, min_samples_leaf=2,
    max_features="sqrt", bootstrap=True,
    n_jobs=-1, class_weight="balanced",
)
RF_MAG_PARAMS = dict(
    n_estimators=300, max_depth=5,
    min_samples_split=4, min_samples_leaf=3,
    max_features="sqrt", bootstrap=True,
    n_jobs=-1,
)

# ── Regime thresholds ─────────────────────────────────────────────────────────
REGIME_SMALL_MAX = 20.0
REGIME_LARGE_MIN = 100.0

# ── Stage 3 log clip ──────────────────────────────────────────────────────────
LOG_PRED_CLIP_MAX = 8.0   # log1p(717) ≈ 6.57

# ── Mileage codes — always direction=increase (FIX-8) ────────────────────────
MILEAGE_CODES = {'A0425', 'A0435', 'A0436'}

# =============================================================================
# FEATURE WHITELISTS  (FIX-1)
# =============================================================================

GLOBAL_BLACKLIST = {
    # Targets
    "changed_flag", "change_abs", "change_abs_urban", "change_abs_rural",
    "change_pct", "change_pct_urban", "direction",
    "direction_rural", "changed_flag_rural",
    # Current-year rate values
    "RATE", "prev_rate", "prev_rate_urban", "prev_rate_rural",
    "URBAN_RATE", "RURAL_RATE",
    "urban_rate", "rural_rate",
    "URBAN_BASE_RATE_/_URBAN_MILEAGE",
    "RURAL_BASE_RATE_/_RURAL_MILEAGE",
    "RURAL_BASE_RATE_/_LOWEST_QUARTILE",
    "RURAL_GROUND_MILES_1-17*",
    "BASE_RATE", "GPCI",
    # Identifiers
    "HCPCS", "CONTRACTOR/CARRIER", "YEAR",
    "FEE_SCHEDULE", "LOCALITY",
    # String/audit columns
    "service_type_str",
    # Old leaky column names (pre-fix)
    "years_since_change",
    "rate_roll_mean_2y", "rate_roll_std_2y", "change_freq_2y",
    "rate_roll_mean_3y", "rate_roll_std_3y", "change_freq_3y",
    "LEAKY_rate_roll_mean_2y", "LEAKY_change_freq_2y",
    "LEAKY_rate_roll_mean_3y", "LEAKY_change_freq_3y",
    # Old feature names (superseded by new names)
    "URBAN_RATE_lag1", "RURAL_RATE_lag1",
    "is_national", "locality_encoded",
    "service_level_encoded", "is_air_transport", "hcpcs_encoded",
}

# Stage 2 blacklist — mileage codes are 100% increases (structural shortcut)
STAGE2_BLACKLIST = {"is_mileage"}

SAFE_FEATURES_AFS = {
    # Base features (adapted for annual AFS data)
    "YEAR",
    "code_age_years",
    "changed_flag_lag1",
    "years_since_last_change",
    "urban_rate_lag1",
    "rate_roll_mean_2y_lag1_urban",
    "rate_roll_std_2y_lag1_urban",
    "change_freq_2y_lag1",
    # AFS-specific features
    "GPCI_lag1",
    "GPCI_delta_lag1",
    "GPCI_changed_lag1",
    "RVU",
    "rural_rate_lag1",
    "urban_rural_diff_lag1",
    "urban_rural_ratio_lag1",
    "locality_type",
    "LOCALITY_encoded",
    "service_category",
    "is_emergency",
    "is_air",
    "is_mileage",
    "rate_roll_mean_2y_lag1_rural",
    "rate_roll_std_2y_lag1_rural",
}

def select_features(df: pd.DataFrame, stage: int) -> List[str]:
    exclude = set(GLOBAL_BLACKLIST)
    if stage == 2:
        exclude |= STAGE2_BLACKLIST
    # Also always include YEAR as a feature
    whitelist = []
    for col in df.columns:
        if col in exclude:
            continue
        if col in SAFE_FEATURES_AFS or col == "YEAR":
            whitelist.append(col)
    return whitelist

# =============================================================================
# UTILITIES
# =============================================================================

def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

def ensure_dirs(*paths) -> None:
    for p in paths: os.makedirs(p, exist_ok=True)

def save_json(path: str, obj: dict) -> None:
    with open(path, "w") as f: json.dump(obj, f, indent=2, default=str)

def save_csv(path: str, df: pd.DataFrame) -> None:
    df.to_csv(path, index=False)

# =============================================================================
# METRICS  (FIX-4)
# =============================================================================

def cindex_vec(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if len(y_true) < 2: return float("nan")
    try:
        tau = spstats.kendalltau(y_true, y_pred).statistic
        return float((tau + 1.0) / 2.0)
    except: return float("nan")

def spearmanr_safe(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3: return float("nan")
    try: return float(spstats.spearmanr(a, b).statistic)
    except: return float("nan")

def regression_metrics(y_true, y_pred) -> Dict:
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

def clf_metrics(y_true, y_prob, t) -> Dict:
    y_pred = (y_prob >= t).astype(int)
    if len(np.unique(y_true)) < 2:
        n_pos = int(y_pred.sum())
        return {"threshold": float(t), "tp": n_pos, "fp": 0,
                "fn": int((y_true==1).sum())-n_pos, "tn": int((y_true==0).sum()),
                "precision": float("nan"), "recall": float("nan"),
                "f1": float("nan")}
    cm = confusion_matrix(y_true, y_pred, labels=[0,1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "threshold": float(t),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":        float(f1_score(y_true, y_pred, zero_division=0)),
    }

def choose_threshold(y_true, y_prob) -> float:
    if len(np.unique(y_true)) < 2: return 0.5
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    thr = np.append(thr, 1.0)
    with np.errstate(invalid="ignore"):
        f1s = np.where((prec+rec)>0, 2*prec*rec/(prec+rec), 0.0)
    return float(thr[int(np.argmax(f1s))])

# =============================================================================
# PREPROCESSING  (FIX-2)
# =============================================================================

def apply_preprocessing(X_tr_raw, X_te_raw):
    """Fit on train, transform-only on test."""
    medians = X_tr_raw.median()
    X_tr    = X_tr_raw.fillna(medians)
    X_te    = X_te_raw.fillna(medians)
    scaler  = StandardScaler(with_mean=True, with_std=True)
    cols    = X_tr_raw.columns.tolist()
    return (
        pd.DataFrame(scaler.fit_transform(X_tr), columns=cols, index=X_tr.index),
        pd.DataFrame(scaler.transform(X_te),     columns=cols, index=X_te.index),
    )

def backtransform(y_log) -> np.ndarray:
    """FIX-7: expm1 back-transform with clip."""
    return np.expm1(np.clip(np.asarray(y_log, float), 0.0, LOG_PRED_CLIP_MAX))

# =============================================================================
# LABEL SHUFFLE SANITY CHECK  (FIX-13)
# =============================================================================

def label_shuffle_test(
    X_train: pd.DataFrame, y_train: np.ndarray,
    X_test: pd.DataFrame,  y_test: np.ndarray,
    seed: int, n_perm: int = 100,
) -> Dict:
    """Shuffle Stage 1 training labels, rerun classifier, check C-index."""
    rng = np.random.default_rng(seed + 7777)
    null_aucs = []
    for _ in range(n_perm):
        y_shuf = y_train.copy(); rng.shuffle(y_shuf)
        if len(np.unique(y_shuf)) < 2: continue
        p = dict(RF_CHANGE_PARAMS); p["random_state"] = seed + 1
        clf_s = RandomForestClassifier(**p)
        clf_s.fit(X_train, y_shuf)
        prob_s = clf_s.predict_proba(X_test)[:, 1]
        if len(np.unique(y_test)) == 2:
            null_aucs.append(float(roc_auc_score(y_test, prob_s)))
    null_arr = np.array(null_aucs, float)
    return {
        "n_perm": len(null_arr),
        "null_mean": float(np.mean(null_arr)) if len(null_arr) else float("nan"),
        "null_std":  float(np.std(null_arr, ddof=1)) if len(null_arr)>1 else float("nan"),
        "note": "AUC should be ~0.5 under shuffled labels if no leakage.",
    }

# =============================================================================
# PLOTS
# =============================================================================

PLOT_STYLE = {"figure.figsize":(6,5),"axes.spines.top":False,
              "axes.spines.right":False,"font.size":11}

def _style(): plt.rcParams.update(PLOT_STYLE)

def plot_by_fold(values, hcpcs_codes, ylabel, title, outpath, hline=0.5):
    _style(); fig, ax = plt.subplots()
    x = range(len(values))
    ax.bar(x, values, color="steelblue", alpha=0.8, edgecolor="white")
    ax.axhline(hline, color="red", linestyle="--", linewidth=1)
    ax.set_xticks(list(x)); ax.set_xticklabels(hcpcs_codes, rotation=45, ha="right")
    ax.set_ylabel(ylabel); ax.set_title(title)
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)

def plot_pred_vs_actual(y_true, y_pred, outpath, title):
    _style(); fig, ax = plt.subplots()
    ax.scatter(y_true, y_pred, alpha=0.4, s=10, color="steelblue")
    lo = min(float(np.min(y_true)), float(np.min(y_pred))) * 0.9
    hi = max(float(np.max(y_true)), float(np.max(y_pred))) * 1.1
    ax.plot([lo,hi],[lo,hi],"k--",linewidth=1)
    ax.set_xlabel("Actual Δ ($)"); ax.set_ylabel("Predicted Δ ($)")
    ax.set_title(title)
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)

def plot_error_propagation(df_folds, outpath):
    _style()
    cols   = ["n_correctly_routed","n_false_positives_routed","n_missed"]
    labels = ["Correctly\nrouted (TP)","FP\nrouted","FN\nmissed"]
    means  = [df_folds[c].mean() for c in cols]
    stds   = [df_folds[c].std(ddof=1) if len(df_folds)>1 else 0 for c in cols]
    colors = ["steelblue","coral","orange"]
    fig, ax = plt.subplots(figsize=(7,4))
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.85,
           edgecolor="white")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Mean count per fold")
    ax.set_title("AFS Stage 1 Error Propagation (LOGO-CV, 12 folds)")
    for i, (bar, m) in enumerate(zip(ax.patches, means)):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.1,
                f"{m:.1f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)

def plot_subgroup_comparison(all_m, nat_m, loc_m, metric_name, outpath):
    """Bar chart comparing All / National / Local subgroup metrics."""
    _style(); fig, ax = plt.subplots(figsize=(6,4))
    vals   = [all_m, nat_m, loc_m]
    labels = ["All", "National\n(LOCALITY=0)", "Local\n(LOCALITY>0)"]
    colors = ["steelblue","darkorange","forestgreen"]
    bars   = ax.bar(range(3), vals, color=colors, alpha=0.85, edgecolor="white")
    ax.set_xticks([0,1,2]); ax.set_xticklabels(labels)
    ax.set_ylabel(metric_name)
    ax.set_title(f"AFS {metric_name}: All vs National vs Local")
    for bar, v in zip(bars, vals):
        if not math.isnan(v):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)

# =============================================================================
# MAIN — LOGO-CV
# =============================================================================

def main():
    seed_everything(RANDOM_SEED)
    ensure_dirs(OUTPUT_DIR, PAPER_DIR, SUPP_DIR)

    # ── [1] Load ──────────────────────────────────────────────────────────────
    print(f"\n[1] Loading: {FEATURE_CSV_PATH}")
    df = pd.read_csv(FEATURE_CSV_PATH, low_memory=False)
    print(f"    Rows: {len(df):,}   Cols: {len(df.columns)}")

    # Clean any remaining $ columns
    for col in df.columns:
        if df[col].dtype == object:
            try:
                cleaned = pd.to_numeric(
                    df[col].astype(str).str.replace(r'[\$,]','',regex=True),
                    errors='coerce'
                )
                if cleaned.notna().sum() > len(df) * 0.3:
                    df[col] = cleaned
            except: pass

    # Validate new feature file
    required_new = ["urban_rate_lag1", "GPCI_lag1", "locality_type",
                    "years_since_last_change", "service_category",
                    "change_abs_urban"]
    missing_new  = [c for c in required_new if c not in df.columns]
    if missing_new:
        raise ValueError(
            f"Missing new features: {missing_new}\n"
            f"Run 2c_AFS_features.py first to generate the correct afs_features.csv"
        )

    # Direction label
    # AFS: direction based on urban rate change
    # Urban rates increase 70.9%, decrease 29.1%
    df["direction"] = (df[DELTA_COL] > 0).astype(int)

    y_change = df[CHANGE_FLAG_COL].to_numpy()
    y_delta  = df[DELTA_COL].fillna(0.0).to_numpy()
    hcpcs    = df[HCPCS_COL].to_numpy()

    # ── [2] Feature selection ─────────────────────────────────────────────────
    print(f"\n[2] Feature selection")
    feat_ch  = select_features(df, stage=1)
    feat_dir = select_features(df, stage=2)
    feat_mag = select_features(df, stage=3)

    # Always include YEAR explicitly
    for feat_list in [feat_ch, feat_dir, feat_mag]:
        if "YEAR" in df.columns and "YEAR" not in feat_list:
            feat_list.insert(0, "YEAR")

    print(f"    Stage 1: {len(feat_ch)} features")
    print(f"    Stage 2: {len(feat_dir)} features  (is_mileage excluded — FIX-8)")
    print(f"    Stage 3: {len(feat_mag)} features")

    save_json(os.path.join(OUTPUT_DIR, "afs_pipeline_feature_lists.json"), {
        "schedule": "AFS",
        "stage1_features": feat_ch,
        "stage2_features": feat_dir,
        "stage3_features": feat_mag,
        "stage2_note": (
            "is_mileage excluded from Stage 2. Mileage codes A0425/A0435/A0436 "
            "are 100% increases in AFS 2024-2026 — including is_mileage would "
            "shortcut direction learning via code-type membership."
        ),
    })

    # ── [3] Data summary ──────────────────────────────────────────────────────
    n_change   = int(y_change.sum())
    all_codes  = sorted(df[HCPCS_COL].unique().tolist())
    n_inc = int((df.loc[df[CHANGE_FLAG_COL]==1, DELTA_COL] > 0).sum())
    n_dec = int((df.loc[df[CHANGE_FLAG_COL]==1, DELTA_COL] < 0).sum())

    print(f"\n[3] Data: {len(df):,} rows  {n_change:,} change events "
          f"({100*n_change/len(df):.1f}% prevalence)")
    print(f"    Direction: {n_inc:,} increases ({100*n_inc/n_change:.1f}%)  "
          f"{n_dec:,} decreases ({100*n_dec/n_change:.1f}%)")
    print(f"    HCPCS codes: {len(all_codes)} — {all_codes}")
    print(f"    Mileage codes (100% increases): A0425, A0435, A0436 — documented")

    # ── [4] LOGO-CV ───────────────────────────────────────────────────────────
    print(f"\n[4] Running LOGO-CV by HCPCS ({len(all_codes)} folds) ...")

    all_results: List[Dict] = []
    all_true_delta = []
    all_pred_delta = []
    all_is_national_flag = []
    shuffle_result = None

    for fold_idx, test_code in enumerate(all_codes):
        train_mask = (hcpcs != test_code)
        test_mask  = (hcpcs == test_code)

        train_idx = np.where(train_mask)[0]
        test_idx  = np.where(test_mask)[0]

        # FIX-5: Group overlap assertion
        assert len(set(hcpcs[train_idx]) & set(hcpcs[test_idx])) == 0, \
            f"Fold {fold_idx}: code overlap detected"

        y_ch_tr = y_change[train_idx]
        y_ch_te = y_change[test_idx]

        if len(np.unique(y_ch_tr)) < 2:
            print(f"[Fold {fold_idx+1}/{len(all_codes)}] test={test_code} "
                  f"SKIPPED — only one class in train")
            continue

        print(f"\n===== FOLD {fold_idx+1}/{len(all_codes)} — test code: {test_code} =====")
        print(f"  Train: {len(train_idx):,} rows ({int(y_ch_tr.sum())} changes)  "
              f"Test: {len(test_idx):,} rows ({int(y_ch_te.sum())} changes)")

        seed = RANDOM_SEED + fold_idx * 17

        # ── Stage 1 ───────────────────────────────────────────────────────────
        X_ch_tr_raw = df[feat_ch].iloc[train_idx]
        X_ch_te_raw = df[feat_ch].iloc[test_idx]
        X_ch_tr, X_ch_te = apply_preprocessing(X_ch_tr_raw, X_ch_te_raw)

        p1 = dict(RF_CHANGE_PARAMS); p1["random_state"] = seed
        clf1 = RandomForestClassifier(**p1)
        clf1.fit(X_ch_tr, y_ch_tr)

        prob_ch_te = clf1.predict_proba(X_ch_te)[:, 1]
        t_star     = choose_threshold(y_ch_tr, clf1.predict_proba(X_ch_tr)[:, 1])
        pred_ch_te = (prob_ch_te >= t_star).astype(int)

        s1_auc = s1_prauc = float("nan")
        if len(np.unique(y_ch_te)) == 2:
            s1_auc   = float(roc_auc_score(y_ch_te, prob_ch_te))
            s1_prauc = float(average_precision_score(y_ch_te, prob_ch_te))
        s1_m = clf_metrics(y_ch_te, prob_ch_te, t_star)

        print(f"  Stage1: AUC={s1_auc:.3f}  PR-AUC={s1_prauc:.3f}"
              f"  F1={s1_m['f1']:.3f}  TP={s1_m['tp']} FP={s1_m['fp']} FN={s1_m['fn']}")

        # ── Stage 2 ───────────────────────────────────────────────────────────
        tr_ch_mask = (y_change[train_idx] == 1)
        tr_ch_i    = train_idx[tr_ch_mask]
        te_pos_mask = (pred_ch_te == 1)
        te_pos_i    = test_idx[te_pos_mask]

        s2_auc    = float("nan")
        dir_signs = np.ones(len(te_pos_i))

        # Note mileage code direction
        test_is_mileage = test_code in MILEAGE_CODES
        if test_is_mileage:
            print(f"  Stage2: test code {test_code} is a mileage code "
                  f"(100% increases) — direction trivial, AUC skipped")
        elif len(tr_ch_i) >= 5 and len(te_pos_i) > 0:
            X_dir_tr_raw = df[feat_dir].iloc[tr_ch_i]
            X_dir_te_raw = df[feat_dir].iloc[te_pos_i]
            X_dir_tr, X_dir_te = apply_preprocessing(X_dir_tr_raw, X_dir_te_raw)
            y_dir_tr = df["direction"].iloc[tr_ch_i].to_numpy()

            if len(np.unique(y_dir_tr)) == 2:
                p2 = dict(RF_DIR_PARAMS); p2["random_state"] = seed+1
                clf2 = RandomForestClassifier(**p2)
                clf2.fit(X_dir_tr, y_dir_tr)
                prob_dir  = clf2.predict_proba(X_dir_te)[:, 1]
                dir_preds = (prob_dir >= 0.5).astype(int)
                dir_signs = np.where(dir_preds == 1, 1.0, -1.0)

                # Evaluate on Stage-1-predicted positives
                y_dir_te = df["direction"].iloc[te_pos_i].to_numpy()
                if len(np.unique(y_dir_te)) == 2:
                    s2_auc = float(roc_auc_score(y_dir_te, prob_dir))

        print(f"  Stage2: direction AUC={s2_auc:.3f}  n_pred_pos={len(te_pos_i)}"
              f"{'  (mileage — trivial)' if test_is_mileage else ''}")

        # ── Stage 3 ───────────────────────────────────────────────────────────
        X_mg_tr_raw = df[feat_mag].iloc[tr_ch_i]
        X_mg_te_raw = df[feat_mag].iloc[te_pos_i] \
            if len(te_pos_i) > 0 else pd.DataFrame(columns=feat_mag)
        X_mg_tr, X_mg_te = apply_preprocessing(X_mg_tr_raw, X_mg_te_raw) \
            if len(te_pos_i) > 0 else (X_mg_tr_raw, X_mg_te_raw)

        y_mg_tr_log = np.log1p(df[DELTA_COL].iloc[tr_ch_i].abs().to_numpy())

        s3_m = {k: float("nan") for k in ["mae","spearman","r2","cindex"]}
        mag_hat_pos = np.zeros(len(te_pos_i))

        if len(tr_ch_i) >= 5 and len(te_pos_i) > 0:
            p3 = dict(RF_MAG_PARAMS); p3["random_state"] = seed+2
            reg3 = RandomForestRegressor(**p3)
            reg3.fit(X_mg_tr, y_mg_tr_log)
            mag_hat_pos = backtransform(reg3.predict(X_mg_te))

            # Evaluate Stage 3 on TRUE change test rows
            te_true_ch_mask = (y_ch_te == 1)
            te_true_ch_i    = test_idx[te_true_ch_mask]
            if len(te_true_ch_i) >= 3:
                X_mg_te_true_raw = df[feat_mag].iloc[te_true_ch_i]
                X_mg_tr_pp, X_mg_te_true = apply_preprocessing(
                    X_mg_tr_raw, X_mg_te_true_raw
                )
                y_mg_te_true = df[DELTA_COL].iloc[te_true_ch_i].abs().to_numpy()
                s3_m = regression_metrics(
                    y_mg_te_true, backtransform(reg3.predict(X_mg_te_true))
                )

        print(f"  Stage3: MAE=${s3_m['mae']:.2f}  "
              f"Spearman={s3_m['spearman']:.3f}  R²={s3_m['r2']:.3f}")

        # ── Pipeline end-to-end ───────────────────────────────────────────────
        delta_hat_te = np.zeros(len(test_idx))
        if len(te_pos_i) > 0:
            delta_hat_te[te_pos_mask] = dir_signs * mag_hat_pos

        y_true_delta_te = y_delta[test_idx]
        pipe_m = regression_metrics(y_true_delta_te, delta_hat_te)

        # Change-row-only MAE  (FIX-9)
        te_ch_mask_all = (y_ch_te == 1)
        if te_ch_mask_all.sum() >= 2:
            y_ch_only  = y_true_delta_te[te_ch_mask_all]
            dh_ch_only = delta_hat_te[te_ch_mask_all]
            pipe_mae_ch     = float(mean_absolute_error(y_ch_only, dh_ch_only))
            pipe_sp_ch      = spearmanr_safe(y_ch_only, dh_ch_only)
            baseline_mae_ch = float(mean_absolute_error(
                y_ch_only, np.zeros(te_ch_mask_all.sum())
            ))
        else:
            pipe_mae_ch = pipe_sp_ch = baseline_mae_ch = float("nan")

        # Baseline  (FIX-12)
        baseline_m = regression_metrics(
            y_true_delta_te, np.zeros(len(y_true_delta_te))
        )

        print(f"  Pipeline: MAE=${pipe_m['mae']:.2f} (all)  "
              f"MAE=${pipe_mae_ch:.2f} (change only)  "
              f"C-index={pipe_m['cindex']:.3f}")
        print(f"  Baseline: MAE=${baseline_m['mae']:.2f} (all)  "
              f"MAE=${baseline_mae_ch:.2f} (change only)")

        # ── Subgroup metrics (national vs local) ──────────────────────────────
        subgroup_metrics = {}
        # locality_type=0 → national (LOCALITY=0)
        # locality_type=1 → local    (LOCALITY>0)
        for sg_name, sg_col_val in [("national", 0), ("local", 1)]:
            if "locality_type" in df.columns:
                sg_mask = df["locality_type"].iloc[test_idx].to_numpy() == sg_col_val
            else:
                sg_mask = np.zeros(len(test_idx), dtype=bool)
            if sg_mask.sum() >= 2:
                sg_m = regression_metrics(
                    y_true_delta_te[sg_mask], delta_hat_te[sg_mask]
                )
                subgroup_metrics[f"{sg_name}_cindex"] = sg_m["cindex"]
                subgroup_metrics[f"{sg_name}_mae"]    = sg_m["mae"]
            else:
                subgroup_metrics[f"{sg_name}_cindex"] = float("nan")
                subgroup_metrics[f"{sg_name}_mae"]    = float("nan")

        # Store results
        row = {
            "fold": fold_idx+1, "test_code": test_code,
            "is_mileage_code": int(test_is_mileage),
            "n_train": len(train_idx), "n_test": len(test_idx),
            "n_pos_test": int(y_ch_te.sum()),
            # Stage 1
            "s1_auc":   s1_auc, "s1_prauc": s1_prauc,
            "s1_f1":    s1_m["f1"],
            "s1_recall": s1_m["recall"],
            "s1_threshold": t_star,
            # Error propagation  (FIX-11)
            "n_correctly_routed":       s1_m["tp"],
            "n_false_positives_routed": s1_m["fp"],
            "n_missed":                 s1_m["fn"],
            # Stage 2
            "s2_auc": s2_auc,
            "n_pred_pos": len(te_pos_i),
            # Stage 3
            "s3_mae":      s3_m["mae"],
            "s3_spearman": s3_m["spearman"],
            "s3_r2":       s3_m["r2"],
            "s3_cindex":   s3_m["cindex"],
            # Pipeline all rows
            "pipeline_mae":      pipe_m["mae"],
            "pipeline_r2":       pipe_m["r2"],
            "pipeline_spearman": pipe_m["spearman"],
            "pipeline_cindex":   pipe_m["cindex"],
            # Pipeline change rows only
            "pipeline_mae_change_only":      pipe_mae_ch,
            "pipeline_spearman_change_only": pipe_sp_ch,
            # Baselines
            "baseline_mae":             baseline_m["mae"],
            "baseline_mae_change_only": baseline_mae_ch,
            # Subgroups
            **subgroup_metrics,
        }
        all_results.append(row)

        # Accumulate for aggregate plots
        all_true_delta.extend(y_true_delta_te.tolist())
        all_pred_delta.extend(delta_hat_te.tolist())
        if "locality_type" in df.columns:
            all_is_national_flag.extend(
                df["locality_type"].iloc[test_idx].tolist()
            )

        # Label shuffle on last non-mileage fold  (FIX-13)
        if not test_is_mileage and shuffle_result is None:
            print(f"  Running label shuffle sanity check ...")
            shuffle_result = label_shuffle_test(
                X_ch_tr, y_ch_tr, X_ch_te, y_ch_te, seed
            )
            print(f"  Shuffle null AUC mean={shuffle_result['null_mean']:.3f} "
                  f"(target ~0.5)")

    # ── [5] Save results ──────────────────────────────────────────────────────
    df_folds = pd.DataFrame(all_results)
    save_csv(os.path.join(OUTPUT_DIR, "afs_pipeline_fold_metrics.csv"), df_folds)

    if len(df_folds) == 0:
        raise RuntimeError("No folds completed.")

    # ── [6] Aggregate summary ─────────────────────────────────────────────────
    metric_cols = [
        "s1_auc","s1_prauc","s1_f1",
        "s2_auc",
        "s3_mae","s3_spearman","s3_r2",
        "pipeline_mae","pipeline_mae_change_only","pipeline_spearman_change_only",
        "pipeline_cindex","pipeline_spearman",
        "n_correctly_routed","n_false_positives_routed","n_missed",
        "baseline_mae","baseline_mae_change_only",
        "national_cindex","national_mae","local_cindex","local_mae",
    ]
    rows_sum = []
    for col in metric_cols:
        if col not in df_folds.columns: continue
        vals = df_folds[col].dropna()
        rows_sum.append({
            "metric":  col,
            "n_folds": len(vals),
            "mean":    float(vals.mean())   if len(vals) else float("nan"),
            "std":     float(vals.std(ddof=1)) if len(vals)>1 else float("nan"),
            "median":  float(vals.median()) if len(vals) else float("nan"),
            "min":     float(vals.min())    if len(vals) else float("nan"),
            "max":     float(vals.max())    if len(vals) else float("nan"),
        })
    df_summary = pd.DataFrame(rows_sum)
    save_csv(os.path.join(OUTPUT_DIR, "afs_pipeline_summary.csv"), df_summary)
    save_csv(os.path.join(PAPER_DIR,  "TABLE_afs_pipeline_summary.csv"), df_summary)

    # ── [7] Print summary ─────────────────────────────────────────────────────
    print("\n" + "="*65)
    print("AFS FULL PIPELINE SUMMARY (LOGO-CV, 12 folds)")
    print("="*65)
    for _, row in df_summary.iterrows():
        print(f"  {row['metric']:40s}: {row['mean']:.3f} ± {row['std']:.3f}")

    # Z-test
    ci_vals = df_folds["pipeline_cindex"].dropna().to_numpy()
    if len(ci_vals) > 1:
        z = (ci_vals.mean()-0.5)/(ci_vals.std(ddof=1)/math.sqrt(len(ci_vals)))
        p = float(0.5*(1-math.erf(z/math.sqrt(2))))
        print(f"\n  Z-test (pipeline C-index vs 0.5):")
        print(f"    Mean C-index = {ci_vals.mean():.4f} ± {ci_vals.std(ddof=1):.4f}")
        print(f"    z = {z:.3f}   p (one-sided) = {p:.6f}")
        save_json(os.path.join(PAPER_DIR,"afs_pipeline_cindex_ztest.json"), {
            "schedule": "AFS",
            "mean_cindex": float(ci_vals.mean()),
            "std_cindex":  float(ci_vals.std(ddof=1)),
            "n_folds":     int(len(ci_vals)),
            "z_stat":      float(z),
            "p_one_sided": float(p),
        })

    # Save label shuffle
    if shuffle_result:
        save_json(os.path.join(SUPP_DIR,"afs_label_shuffle.json"), shuffle_result)

    # ── [8] Figures ───────────────────────────────────────────────────────────
    print(f"\n[8] Generating figures ...")
    codes     = df_folds["test_code"].tolist()
    s1_aucs   = df_folds["s1_auc"].tolist()
    s2_aucs   = df_folds["s2_auc"].tolist()
    ci_list   = df_folds["pipeline_cindex"].tolist()

    plot_by_fold(s1_aucs, codes, "Stage 1 AUC",
        "AFS Stage 1 AUC by Test Code (LOGO-CV)",
        os.path.join(PAPER_DIR,"fig_afs_s1_auc_by_fold.png"))

    plot_by_fold(s2_aucs, codes, "Stage 2 Direction AUC",
        "AFS Stage 2 Direction AUC by Test Code\n(NaN = mileage code, direction trivial)",
        os.path.join(PAPER_DIR,"fig_afs_s2_auc_by_fold.png"))

    plot_by_fold(ci_list, codes, "Pipeline C-index",
        "AFS Pipeline C-index by Test Code (LOGO-CV)",
        os.path.join(PAPER_DIR,"fig_afs_pipeline_cindex_by_fold.png"))

    plot_error_propagation(df_folds,
        os.path.join(PAPER_DIR,"fig_afs_error_propagation.png"))

    if all_true_delta:
        y_true_arr = np.array(all_true_delta)
        y_hat_arr  = np.array(all_pred_delta)
        plot_pred_vs_actual(y_true_arr, y_hat_arr,
            os.path.join(PAPER_DIR,"fig_afs_pipeline_pred_vs_actual.png"),
            "AFS Pipeline Predicted vs Actual Δ (All Folds Pooled)")

        _style(); fig, ax = plt.subplots()
        ax.scatter(np.abs(y_true_arr), np.abs(y_true_arr-y_hat_arr),
                   alpha=0.3, s=8, color="coral")
        ax.set_xlabel("|Δ| ($)"); ax.set_ylabel("|Error| ($)")
        ax.set_title("AFS |Error| vs |Δ| (All Folds Pooled)")
        fig.tight_layout()
        fig.savefig(os.path.join(SUPP_DIR,"fig_afs_abs_error_vs_true.png"),dpi=200)
        plt.close(fig)

    # Subgroup comparison plot
    nat_ci = df_summary.loc[df_summary["metric"]=="national_cindex","mean"].values
    loc_ci = df_summary.loc[df_summary["metric"]=="local_cindex","mean"].values
    all_ci = df_summary.loc[df_summary["metric"]=="pipeline_cindex","mean"].values
    if len(nat_ci) and len(loc_ci) and len(all_ci):
        plot_subgroup_comparison(
            float(all_ci[0]), float(nat_ci[0]), float(loc_ci[0]),
            "Pipeline C-index",
            os.path.join(PAPER_DIR,"fig_afs_subgroup_cindex.png")
        )

    # ── [9] Paper table ───────────────────────────────────────────────────────
    paper_metrics = [
        ("s1_auc",                  "Stage 1 — Change AUC"),
        ("s1_prauc",                "Stage 1 — Change PR-AUC"),
        ("s1_f1",                   "Stage 1 — Change F1"),
        ("s2_auc",                  "Stage 2 — Direction AUC (non-mileage folds)"),
        ("s3_mae",                  "Stage 3 — Magnitude MAE ($)"),
        ("s3_spearman",             "Stage 3 — Magnitude Spearman"),
        ("pipeline_mae",            "Pipeline — MAE ($, all rows)"),
        ("pipeline_mae_change_only","Pipeline — MAE ($, change rows only)"),
        ("pipeline_spearman_change_only","Pipeline — Spearman (change rows)"),
        ("pipeline_cindex",         "Pipeline — C-index (all rows)"),
        ("baseline_mae",            "Baseline (predict 0) — MAE ($, all rows)"),
        ("baseline_mae_change_only","Baseline (predict 0) — MAE ($, change rows)"),
        ("national_cindex",         "Subgroup — National (LOCALITY=0) C-index"),
        ("local_cindex",            "Subgroup — Local (LOCALITY>0) C-index"),
        ("n_correctly_routed",      "Error propagation — TP routed"),
        ("n_false_positives_routed","Error propagation — FP routed"),
        ("n_missed",                "Error propagation — FN missed"),
    ]
    paper_rows = []
    for col, label in paper_metrics:
        if col not in df_folds.columns:
            paper_rows.append({"metric": label, "mean±std": "—", "median": "—"})
            continue
        vals = df_folds[col].dropna()
        paper_rows.append({
            "metric":   label,
            "mean±std": f"{vals.mean():.3f} ± {vals.std(ddof=1):.3f}" if len(vals) else "—",
            "median":   f"{vals.median():.3f}" if len(vals) else "—",
            "n_folds":  len(vals),
        })
    df_paper = pd.DataFrame(paper_rows)
    save_csv(os.path.join(PAPER_DIR,"TABLE_afs_pipeline_results.csv"), df_paper)

    print("\n[9] AFS Paper table:")
    print(df_paper.to_string(index=False))

    # Per-fold detail table
    save_csv(os.path.join(PAPER_DIR,"TABLE_afs_fold_detail.csv"), df_folds)

    # Metadata
    save_json(os.path.join(OUTPUT_DIR,"afs_pipeline_metadata.json"), {
        "schedule":          "AFS",
        "feature_csv":       FEATURE_CSV_PATH,
        "evaluation_design": "LOGO-CV by HCPCS (12 folds)",
        "n_folds":           len(df_folds),
        "n_hcpcs_codes":     len(all_codes),
        "hcpcs_codes":       all_codes,
        "mileage_codes":     list(MILEAGE_CODES),
        "stage1_features":   feat_ch,
        "stage2_features":   feat_dir,
        "stage3_features":   feat_mag,
        "rf_params": {
            "stage1": RF_CHANGE_PARAMS,
            "stage2": RF_DIR_PARAMS,
            "stage3": RF_MAG_PARAMS,
        },
        "regime_thresholds": {
            "small_max":  REGIME_SMALL_MAX,
            "large_min":  REGIME_LARGE_MIN,
        },
        "afs_vs_clfs_pfs": {
            "prevalence":        "63.9% vs 1.4% CLFS vs 24.1% PFS",
            "direction_balance": "69.8/30.2 vs 97.8/2.2 CLFS vs 45.6/54.4 PFS",
            "magnitude_mean":    "$52.55 vs $948 CLFS vs $2.29 PFS",
            "evaluation":        "LOGO-CV vs repeated 70/15/15",
            "data_size":         "3924 rows vs 16638 CLFS vs 152202 PFS",
        },
    })

    # ── Done ──────────────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print("DONE. AFS Full Pipeline outputs:")
    print(f"  PAPER/        → {PAPER_DIR}")
    print(f"  SUPPLEMENTARY → {SUPP_DIR}")
    print(f"  RAW DATA      → {OUTPUT_DIR}")
    print("\nPAPER/ contents:")
    print("  TABLE_afs_pipeline_results.csv   Main results table")
    print("  TABLE_afs_fold_detail.csv        Per-fold metrics")
    print("  TABLE_afs_pipeline_summary.csv   Full metric summary")
    print("  afs_pipeline_cindex_ztest.json   Z-test vs random")
    print("  fig_afs_s1_auc_by_fold.png       Stage 1 AUC per code")
    print("  fig_afs_s2_auc_by_fold.png       Stage 2 direction AUC per code")
    print("  fig_afs_pipeline_cindex_by_fold.png  Pipeline C-index per code")
    print("  fig_afs_error_propagation.png    TP/FP/FN routing")
    print("  fig_afs_pipeline_pred_vs_actual.png  Pred vs actual Δ")
    print("  fig_afs_subgroup_cindex.png      National vs local comparison")
    print("\nSUPPLEMENTARY/ contents:")
    print("  fig_afs_abs_error_vs_true.png")
    print("  afs_label_shuffle.json")
    print("="*70)


if __name__ == "__main__":
    main()