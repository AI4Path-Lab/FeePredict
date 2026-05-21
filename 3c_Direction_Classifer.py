#!/usr/bin/env python3
"""
AI4PATH Stage 2 — Direction Classifier (Paper-Ready)
=====================================================
Task: Given that a rate change occurred, predict direction:
        direction = 1  if change_abs > 0  (increase)
        direction = 0  if change_abs < 0  (decrease)

Position in pipeline:
  Stage 1 → predicts WHETHER a change occurs  (all 16,638 rows)
  Stage 2 → predicts DIRECTION of the change  (233 change rows)
  Stage 3 → predicts MAGNITUDE of the change  (233 change rows)

Each stage is validated independently before the combined pipeline.

TWO PARALLEL ANALYSES
---------------------
A. Full change population (233 rows, 228 increases / 5 decreases)
   - 97.8% class imbalance — documented and reported honestly
   - Majority-class baseline (always predict increase) included in
     every results table as the minimum bar to beat
   - Repeated group-aware 70/15/15 splits (N_RUNS=30)
   - Many runs will have zero minority-class samples in the test set
     → tracked, reported, and only valid runs contribute to metrics
   - Framed as CLFS-specific characteristic (activation dominance)
     that will differ across other fee schedules (PFS, AFS, DMEPOS)

B. Repricing-only subpopulation (39 rows, 34 increases / 5 decreases)
   - Established codes whose rate changed (RATE_lag1 > 0)
   - Direction is genuinely uncertain here
   - Leave-One-Group-Out CV (LOGO-CV) by HCPCS — only valid design
     at this sample size
   - Reported as exploratory / secondary analysis
   - Provides the methodological foundation for other fee schedules
     where repricings dominate

ALL STAGE 1 FIXES APPLIED
--------------------------
FIX-1   Whitelist-based feature selection (no silent drops)
FIX-2   Preprocessing (imputation + scaling) fit on train only,
        applied transform-only to val and test
FIX-3   precision_recall_curve thresholds for threshold selection
FIX-4   StandardScaler with_mean=True
FIX-5   Median-run selection (not Run 1) for representative split
FIX-6   Three-way chronological OOT split (train/val/test)
FIX-7   Post-split group overlap assertion
FIX-8   PYTHONHASHSEED set for full reproducibility
FIX-9   RuntimeWarning suppressed with np.errstate

STAGE 2 SPECIFIC ADDITIONS
---------------------------
NEW-1   Class balance report + majority-class baseline before modeling
NEW-2   Valid-run tracking: runs where test set has both classes
NEW-3   RATE_lag1 flagged as near-trivial predictor for full population
        (activation rows always have direction=1) — documented, kept
NEW-4   LOGO-CV for repricing subanalysis
NEW-5   Majority-class baseline row in all results tables
NEW-6   Cross-schedule context note in metadata
        (CLFS activation dominance is schedule/period specific)

Outputs:
  ./direction_outputs/PAPER/
  ./direction_outputs/SUPPLEMENTARY/
  ./direction_outputs/  (raw data)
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

from sklearn.model_selection import GroupShuffleSplit, GroupKFold, LeaveOneGroupOut
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    precision_recall_curve, roc_curve, confusion_matrix,
    precision_score, recall_score, f1_score, accuracy_score, log_loss,
)
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# =============================================================================
# CONFIG
# =============================================================================

FEATURE_CSV_PATH = "./clfs_features.csv"
OUTPUT_DIR       = "./direction_outputs"
PAPER_DIR        = os.path.join(OUTPUT_DIR, "PAPER")
SUPP_DIR         = os.path.join(OUTPUT_DIR, "SUPPLEMENTARY")

RANDOM_SEED = 42

TARGET_COL           = "direction"
GROUP_COL_CANDIDATES = ["HCPCS", "hcpcs", "code", "CODE"]
TIME_COL_CANDIDATES  = ["Q_INDEX", "q_index", "YEAR_QUARTER", "year_quarter"]

# ── Blacklist ─────────────────────────────────────────────────────────────────
# direction and change_abs are the most critical exclusions here.
# change_abs directly encodes both direction (sign) and magnitude.
# change_pct is also directly derived from change_abs.
NON_FEATURE_COLS: Dict[str, str] = {
    "direction":       "TARGET — the label we are predicting",
    "changed_flag":    "UPSTREAM — Stage 1 target, not a feature for Stage 2",
    "change_abs":      "LEAK — directly encodes direction (sign) and magnitude",
    "change_pct":      "LEAK — directly derived from change_abs",
    "RATE":            "LEAK — current-quarter rate (post-change value)",
    "prev_rate":       "LEAK — used to compute change_abs",
    "Ceiling":         "STRUCTURAL — policy cap",
    "Floor":           "STRUCTURAL — policy floor",
    "HCPCS":           "IDENTIFIER — group column",
    "YEAR_QUARTER":    "IDENTIFIER — time column",
    "MOD":             "IDENTIFIER — modifier code",
    "INDICATOR":       "IDENTIFIER — billing indicator",
    # Old leaky rolling columns
    "rate_roll_mean_4q":          "LEAK — rolling window includes current RATE",
    "rate_roll_std_4q":           "LEAK — rolling window includes current RATE",
    "rate_roll_mean_8q":          "LEAK — rolling window includes current RATE",
    "rate_roll_std_8q":           "LEAK — rolling window includes current RATE",
    "quarters_since_change":      "LEAK — computed using current-quarter event",
    "change_freq_4q":             "LEAK — rolling window includes current flag",
    "change_freq_8q":             "LEAK — rolling window includes current flag",
    # Option A subtype columns
    "event_subtype":              "AUDIT — subtype label, not a feature",
    "repricing_flag":             "AUDIT — subtype flag, not a feature",
    # Leaky audit columns
    "LEAKY_rate_roll_mean_4q":    "AUDIT ONLY — never use as feature",
    "LEAKY_rate_roll_mean_8q":    "AUDIT ONLY — never use as feature",
    "LEAKY_rate_roll_std_4q":     "AUDIT ONLY — never use as feature",
    "LEAKY_rate_roll_std_8q":     "AUDIT ONLY — never use as feature",
    "LEAKY_change_freq_4q":       "AUDIT ONLY — never use as feature",
    "LEAKY_change_freq_8q":       "AUDIT ONLY — never use as feature",
    "LEAKY_quarters_since_change_OLD": "AUDIT ONLY — never use as feature",
}

# ── Whitelist ─────────────────────────────────────────────────────────────────
# Same 12 features as Stage 1 for consistency across stages and schedules.
# RATE_lag1 is kept but flagged — for full population it is near-trivial
# (activation rows always have RATE_lag1==0 and direction==1) but this is
# documented and the sensitivity analysis quantifies its marginal contribution.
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
    "lag",
    "hist_",
    "trend_",
    "age",
    "rate_lag",
    "change_freq",
]

# ── Split settings ────────────────────────────────────────────────────────────
TEST_SIZE           = 0.15
VAL_SIZE_FROM_TRAIN = 0.15
N_RUNS              = 30     # for full population analysis

# ── OOT settings ─────────────────────────────────────────────────────────────
OOT_TRAIN_FRAC = 0.80
OOT_VAL_FRAC   = 0.10

# ── RF parameters ─────────────────────────────────────────────────────────────
RF_PARAMS = dict(
    n_estimators=500,        # reduced from Stage 1 given small n
    max_depth=5,             # constrained to avoid overfitting on 233 rows
    min_samples_split=4,     # higher than Stage 1 to prevent tiny leaf nodes
    min_samples_leaf=2,
    max_features="sqrt",
    bootstrap=True,
    n_jobs=-1,
    random_state=RANDOM_SEED,
    class_weight="balanced",  # balanced (not balanced_subsample) for small n
)

# ── Hyperparameter sweep ──────────────────────────────────────────────────────
N_ESTIMATORS_GRID = [100, 300, 500]
MAX_DEPTH_GRID    = [3, 5, 10]

# ── Evaluation ───────────────────────────────────────────────────────────────
PERM_REPEATS        = 10
BOOTSTRAP_N         = 1000   # reduced from Stage 1 given small n
CV_FOLDS            = 5
THRESHOLD_RULE      = "max_f1_on_val"
LEAKAGE_AUC_WARN    = 0.85

# Minimum minority class samples required in a test set for the run to be valid
MIN_MINORITY_IN_TEST = 1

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

def detect_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None

def save_json(path: str, obj: dict) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)

def save_csv(path: str, df: pd.DataFrame) -> None:
    df.to_csv(path, index=False)

def assert_no_group_overlap(
    train_g: np.ndarray, val_g: np.ndarray,
    test_g: np.ndarray, run_id: int
) -> None:
    tr, va, te = set(train_g), set(val_g), set(test_g)
    overlaps = {
        "train∩val":  len(tr & va),
        "train∩test": len(tr & te),
        "val∩test":   len(va & te),
    }
    if any(v > 0 for v in overlaps.values()):
        raise RuntimeError(
            f"[Run {run_id}] Group overlap detected: {overlaps}"
        )

# =============================================================================
# METRICS
# =============================================================================

def compute_prob_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    prevalence: Optional[float] = None,
) -> Dict[str, float]:
    prev = float(np.mean(y_true)) if prevalence is None else prevalence
    out  = dict(
        auc=float("nan"), pr_auc=float("nan"),
        noskill_pr_auc=prev, pr_auc_lift=float("nan"),
        brier=float("nan"), logloss=float("nan"),
        n_pos=int(y_true.sum()), n_neg=int((y_true == 0).sum()),
    )
    if len(np.unique(y_true)) < 2:
        return out
    out["auc"]         = float(roc_auc_score(y_true, y_prob))
    out["pr_auc"]      = float(average_precision_score(y_true, y_prob))
    out["pr_auc_lift"] = float(out["pr_auc"] - prev)
    out["brier"]       = float(brier_score_loss(y_true, y_prob))
    out["logloss"]     = float(log_loss(y_true, y_prob))
    return out

def majority_class_metrics(y_true: np.ndarray) -> Dict[str, float]:
    """
    NEW-1 / NEW-5: Majority-class baseline.
    Always predicts the majority class (increase = 1).
    This is the minimum bar Stage 2 must beat.
    """
    majority = int(np.bincount(y_true).argmax())
    y_pred   = np.full_like(y_true, fill_value=majority)
    cm       = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    acc  = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec  = float(recall_score(y_true, y_pred, zero_division=0))
    f1   = float(f1_score(y_true, y_pred, zero_division=0))
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    # AUC for constant predictor = 0.5
    return {
        "model": "MajorityClass_Baseline",
        "majority_class": majority,
        "accuracy":    acc,
        "precision":   prec,
        "recall":      rec,
        "f1":          f1,
        "specificity": spec,
        "auc":         0.5,
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "note": "Always predicts majority class (increase=1). Minimum bar to beat.",
    }

def bootstrap_ci(
    y_true: np.ndarray, y_prob: np.ndarray, n: int, seed: int
) -> Dict[str, Tuple[float, float]]:
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y_true))
    aucs, pras, briers = [], [], []
    for _ in range(n):
        bs = rng.choice(idx, size=len(idx), replace=True)
        m  = compute_prob_metrics(y_true[bs], y_prob[bs])
        if not math.isnan(m["auc"]):
            aucs.append(m["auc"]); pras.append(m["pr_auc"])
            briers.append(m["brier"])
    def pct(a, p): return float(np.percentile(a, p)) if a else float("nan")
    return {
        "auc":    (pct(aucs,   2.5), pct(aucs,   97.5)),
        "pr_auc": (pct(pras,   2.5), pct(pras,   97.5)),
        "brier":  (pct(briers, 2.5), pct(briers, 97.5)),
    }

def choose_threshold(
    y_true_val: np.ndarray, y_prob_val: np.ndarray
) -> Tuple[float, Dict[str, float]]:
    """FIX-3: Uses precision_recall_curve thresholds."""
    if len(np.unique(y_true_val)) < 2:
        return 0.5, {"val_f1": float("nan")}
    prec, rec, thr = precision_recall_curve(y_true_val, y_prob_val)
    thr = np.append(thr, 1.0)
    with np.errstate(invalid="ignore"):   # FIX-9
        f1s = np.where(
            (prec + rec) > 0,
            2 * prec * rec / (prec + rec),
            0.0,
        )
    best_i = int(np.argmax(f1s))
    return float(thr[best_i]), {"val_f1": float(f1s[best_i])}

def threshold_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, t: float
) -> Dict[str, float]:
    y_pred = (y_prob >= t).astype(int)
    cm     = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    return {
        "threshold":   float(t),
        "accuracy":    float(accuracy_score(y_true, y_pred)),
        "precision":   float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":      float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":          float(f1_score(y_true, y_pred, zero_division=0)),
        "specificity": float(spec),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }

def calibration_slope_intercept(
    y_true: np.ndarray, y_prob: np.ndarray
) -> Tuple[float, float]:
    try:
        from scipy.special import logit
        lp  = logit(np.clip(y_prob, 1e-6, 1 - 1e-6)).reshape(-1, 1)
        cal = LogisticRegression(
            fit_intercept=True, max_iter=1000, solver="lbfgs", C=1e6
        )
        cal.fit(lp, y_true)
        return float(cal.coef_[0][0]), float(cal.intercept_[0])
    except Exception:
        return float("nan"), float("nan")

# =============================================================================
# PLOTS
# =============================================================================

PLOT_STYLE = {
    "figure.figsize": (6, 5),
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
}

def _style():
    plt.rcParams.update(PLOT_STYLE)

def plot_roc_multi(curves, outpath, title):
    _style()
    fig, ax = plt.subplots()
    for label, fpr, tpr, auc in curves:
        ax.plot(fpr, tpr, label=f"{label} (AUC={auc:.3f})", linewidth=1.8)
    ax.plot([0,1],[0,1],"k--",linewidth=1,label="Random / Majority-class")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title(title); ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)

def plot_pr_multi(curves, baseline, outpath, title):
    _style()
    fig, ax = plt.subplots()
    for label, rec, prec, pr_auc in curves:
        ax.plot(rec, prec, label=f"{label} (PR-AUC={pr_auc:.3f})", linewidth=1.8)
    ax.axhline(baseline, color="k", linestyle="--", linewidth=1,
               label=f"No-skill baseline={baseline:.3f}")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title(title); ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)

def plot_calibration_single(y_true, y_prob, slope, intercept, outpath, title,
                             n_bins=8):
    _style()
    fig, ax = plt.subplots()
    try:
        fp, mp = calibration_curve(
            y_true, y_prob, n_bins=n_bins, strategy="quantile"
        )
        ax.plot(mp, fp, marker="o", linewidth=1.8, label="RF")
    except ValueError:
        ax.text(0.5, 0.5, "Insufficient bins", ha="center",
                transform=ax.transAxes)
    ax.plot([0,1],[0,1],"k--",linewidth=1,label="Perfect")
    ax.text(0.05, 0.92, f"Slope={slope:.3f}, Intercept={intercept:.3f}",
            transform=ax.transAxes, fontsize=9, va="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.4))
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title(title); ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)

def plot_confusion_single(cm, outpath, title):
    _style()
    fig, ax = plt.subplots()
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks([0,1]); ax.set_xticklabels(["Pred 0\n(decrease)","Pred 1\n(increase)"])
    ax.set_yticks([0,1]); ax.set_yticklabels(["True 0\n(decrease)","True 1\n(increase)"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i,j]), ha="center", va="center",
                    color="white" if cm[i,j] > cm.max()/2 else "black",
                    fontsize=13, fontweight="bold")
    ax.set_title(title); fig.tight_layout()
    fig.savefig(outpath, dpi=200); plt.close(fig)

def plot_permutation_importance(df_imp, outpath, top_n=12):
    _style()
    top = df_imp.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, max(4, top_n * 0.4)))
    ax.barh(top["feature"], top["importance_mean"],
            xerr=top["importance_std"], capsize=3,
            color="steelblue", ecolor="gray", alpha=0.85)
    ax.set_xlabel("Permutation Importance (Δ AUC)")
    ax.set_title(f"Top {top_n} Feature Importances (RF, Test Set)")
    ax.axvline(0, color="k", linewidth=0.8)
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)

def plot_feature_stability(stability_df, outpath, top_n=12):
    _style()
    top = stability_df.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, max(4, top_n * 0.4)))
    ax.barh(top["feature"], top["top10_frac"], color="teal", alpha=0.8)
    ax.set_xlabel("Fraction of Valid Runs in Top-10 Permutation Importance")
    ax.set_title("Feature Importance Stability Across Runs (RF)")
    ax.set_xlim(0, 1)
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)

def plot_auc_gap(df_runs, outpath):
    _style()
    rf = df_runs[
        (df_runs["model"] == "RandomForest") &
        (df_runs["valid_run"] == True)
    ].copy()
    piv = rf.pivot_table(
        index="run", columns="split", values="auc", aggfunc="mean"
    )
    if "train" not in piv.columns or "test" not in piv.columns:
        return
    piv["gap"] = piv["train"] - piv["test"]
    runs = piv.index.tolist()
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    axes[0].plot(runs, piv["train"], label="Train AUC", marker="o", markersize=3)
    axes[0].plot(runs, piv["test"],  label="Test AUC",  marker="s", markersize=3)
    axes[0].set_ylabel("AUC"); axes[0].legend(fontsize=9)
    axes[0].set_title("Train vs Test AUC Across Valid Runs (RF, Direction)")
    axes[1].bar(runs, piv["gap"], color="coral", alpha=0.7)
    axes[1].axhline(0, color="k", linewidth=0.8)
    axes[1].set_xlabel("Run"); axes[1].set_ylabel("Train − Test AUC")
    axes[1].set_title("Overfitting Gap (valid runs only)")
    fig.tight_layout(); fig.savefig(outpath, dpi=200); plt.close(fig)

# =============================================================================
# DATA PREPARATION
# =============================================================================

@dataclass
class DataBundle:
    X_raw:             pd.DataFrame
    y:                 np.ndarray
    groups:            np.ndarray
    time_index:        Optional[np.ndarray]
    feature_cols:      List[str]
    group_col:         str
    time_col:          Optional[str]
    global_prevalence: float
    n_minority:        int
    n_majority:        int
    analysis_label:    str


def build_direction_population(
    df_full: pd.DataFrame,
    repricing_only: bool = False,
) -> pd.DataFrame:
    """
    Restrict to change rows and add direction label.
    If repricing_only=True, further restrict to RATE_lag1 > 0 rows
    (established codes only — the scientifically meaningful subproblem).
    """
    df = df_full[
        (df_full["changed_flag"] == 1) &
        (df_full["change_abs"] != 0)
    ].copy()
    df["direction"] = (df["change_abs"] > 0).astype(int)

    if repricing_only:
        col = "RATE_lag1" if "RATE_lag1" in df.columns else "prev_rate"
        df  = df[df[col] > 0].copy()

    return df


def report_class_balance(
    df: pd.DataFrame,
    label: str,
    outdir: str,
    paper_dir: str,
) -> Dict:
    """
    NEW-1: Report class balance BEFORE any modeling.
    Compute majority-class baseline metrics.
    Document RATE_lag1 near-trivial predictor concern.
    """
    n_total    = len(df)
    n_increase = int((df["direction"] == 1).sum())
    n_decrease = int((df["direction"] == 0).sum())
    prev       = n_increase / n_total

    # Majority-class baseline (always predict increase)
    mc_acc  = max(prev, 1 - prev)
    mc_f1_minority = 0.0  # recall of minority class = 0

    # RATE_lag1 trivial predictor check for full population
    trivial_note = ""
    if "RATE_lag1" in df.columns and not (df["RATE_lag1"] > 0).all():
        n_zero_lag_increase = int(
            ((df["RATE_lag1"] == 0) & (df["direction"] == 1)).sum()
        )
        n_zero_lag_total = int((df["RATE_lag1"] == 0).sum())
        trivial_note = (
            f"Of {n_zero_lag_total} rows with RATE_lag1==0 (activation events), "
            f"{n_zero_lag_increase} ({100*n_zero_lag_increase/max(n_zero_lag_total,1):.1f}%) "
            f"have direction=1. RATE_lag1==0 is therefore a near-trivial predictor "
            f"of direction=1 in the full population. This is a CLFS-specific "
            f"characteristic (activation dominance). Sensitivity analysis without "
            f"RATE_lag1 is included to quantify its marginal contribution."
        )

    payload = {
        "analysis":           label,
        "n_total":            n_total,
        "n_increase":         n_increase,
        "n_decrease":         n_decrease,
        "pct_increase":       round(100 * n_increase / n_total, 2),
        "pct_decrease":       round(100 * n_decrease / n_total, 2),
        "majority_class":     1,
        "majority_class_label": "increase",
        "majority_class_accuracy": round(mc_acc, 4),
        "majority_class_minority_f1": mc_f1_minority,
        "majority_class_note": (
            "Always predicting increase achieves this accuracy but zero recall "
            "on decreases. Any useful model must beat this F1 on the minority class."
        ),
        "rate_lag1_trivial_predictor_note": trivial_note,
        "cross_schedule_note": (
            "This class imbalance is specific to CLFS during 2024-2026, "
            "dominated by activation of newly-priced molecular pathology codes. "
            "Other fee schedules (PFS, AFS, DMEPOS) are expected to have more "
            "balanced direction distributions with more repricing events."
        ),
    }

    save_json(os.path.join(outdir,   f"class_balance_{label}.json"), payload)
    save_json(os.path.join(paper_dir,f"class_balance_{label}.json"), payload)

    print(f"\n[Class Balance — {label}]")
    print(f"  Total rows    : {n_total}")
    print(f"  Increases (1) : {n_increase}  ({100*n_increase/n_total:.1f}%)")
    print(f"  Decreases (0) : {n_decrease}  ({100*n_decrease/n_total:.1f}%)")
    print(f"  Majority-class baseline accuracy: {mc_acc:.4f}")
    print(f"  Majority-class minority-class F1: {mc_f1_minority:.4f}  "
          f"(recall of decreases = 0)")
    if trivial_note:
        print(f"\n  [RATE_lag1 note] {trivial_note[:120]}...")

    return payload


def prepare_Xy(
    df: pd.DataFrame,
    analysis_label: str,
    drop_rate_lag1: bool = False,
) -> DataBundle:
    """
    FIX-1: Whitelist-based feature selection.
    Same 12 features as Stage 1 for cross-stage and cross-schedule consistency.
    """
    group_col = detect_col(df, GROUP_COL_CANDIDATES)
    if group_col is None:
        raise ValueError(f"Could not detect group column.")
    time_col = detect_col(df, TIME_COL_CANDIDATES)

    always_exclude = set(NON_FEATURE_COLS.keys())
    always_exclude.add("direction")
    always_exclude.add(group_col)
    if time_col:
        always_exclude.add(time_col)
    if drop_rate_lag1:
        always_exclude.add("RATE_lag1")

    whitelist, unresolved = [], []
    for col in df.columns:
        if col in always_exclude:
            continue
        col_lower = col.lower()
        is_safe = (
            col in SAFE_STRUCTURAL_COLS
            or any(pat in col_lower for pat in SAFE_NAME_PATTERNS)
        )
        if is_safe:
            whitelist.append(col)
        else:
            unresolved.append(col)

    if unresolved:
        print(f"\n[WARN — {analysis_label}] {len(unresolved)} unresolved columns "
              f"excluded: {unresolved}")

    tag = f"(NO RATE_LAG1)" if drop_rate_lag1 else ""
    print(f"\n[Features — {analysis_label} {tag}] {len(whitelist)} kept:")
    for c in whitelist:
        print(f"   ✓  {c}")

    X = df[whitelist].copy()
    for c in X.columns:
        if X[c].dtype == bool:
            X[c] = X[c].astype(int)
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = pd.to_numeric(X[c], errors="coerce")
    all_nan = [c for c in X.columns if X[c].isna().all()]
    if all_nan:
        X = X.drop(columns=all_nan)

    y      = df["direction"].astype(int).to_numpy()
    groups = df[group_col].astype(str).to_numpy()

    t_idx = None
    if time_col is not None:
        if pd.api.types.is_numeric_dtype(df[time_col]):
            t_idx = df[time_col].to_numpy()
        else:
            t_idx = pd.factorize(df[time_col].astype(str))[0]

    prev       = float(np.mean(y))
    n_minority = int((y == 0).sum())
    n_majority = int((y == 1).sum())

    print(f"   Rows={len(y)}  Prev={prev:.4f}  "
          f"n_increase={n_majority}  n_decrease={n_minority}")

    return DataBundle(
        X_raw=X, y=y, groups=groups, time_index=t_idx,
        feature_cols=list(X.columns),
        group_col=group_col, time_col=time_col,
        global_prevalence=prev,
        n_minority=n_minority, n_majority=n_majority,
        analysis_label=analysis_label,
    )


def apply_preprocessing(
    X_train_raw: pd.DataFrame,
    X_val_raw:   pd.DataFrame,
    X_test_raw:  pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """FIX-2: Fit on train only, transform val and test."""
    medians   = X_train_raw.median()
    X_tr      = X_train_raw.fillna(medians)
    X_val     = X_val_raw.fillna(medians)
    X_te      = X_test_raw.fillna(medians)
    scaler    = StandardScaler(with_mean=True, with_std=True)  # FIX-4
    X_tr_arr  = scaler.fit_transform(X_tr)
    X_val_arr = scaler.transform(X_val)
    X_te_arr  = scaler.transform(X_te)
    cols = X_train_raw.columns.tolist()
    return (
        pd.DataFrame(X_tr_arr,  columns=cols, index=X_tr.index),
        pd.DataFrame(X_val_arr, columns=cols, index=X_val.index),
        pd.DataFrame(X_te_arr,  columns=cols, index=X_te.index),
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
    groups: np.ndarray, test_size: float,
    val_size: float, seed: int
) -> Split:
    idx  = np.arange(len(groups))
    gss1 = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tv_idx, te_idx = next(gss1.split(idx, groups=groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed+1)
    tr_rel, va_rel = next(gss2.split(tv_idx, groups=groups[tv_idx]))
    return Split(
        train_idx=tv_idx[tr_rel], val_idx=tv_idx[va_rel], test_idx=te_idx
    )


def out_of_time_split_three_way(
    time_index: np.ndarray,
    train_frac: float = OOT_TRAIN_FRAC,
    val_frac:   float = OOT_VAL_FRAC,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """FIX-6: Chronological three-way split."""
    uniq = np.sort(np.unique(time_index))
    n_tr = max(1, int(round(len(uniq) * train_frac)))
    n_va = max(1, int(round(len(uniq) * val_frac)))
    tr_t = set(uniq[:n_tr].tolist())
    va_t = set(uniq[n_tr: n_tr+n_va].tolist())
    tr_m = np.array([t in tr_t for t in time_index])
    va_m = np.array([t in va_t for t in time_index])
    te_m = ~tr_m & ~va_m
    return np.where(tr_m)[0], np.where(va_m)[0], np.where(te_m)[0]

# =============================================================================
# MODEL FITTING
# =============================================================================

def fit_rf(X_tr, y_tr, seed=RANDOM_SEED):
    p = dict(RF_PARAMS); p["random_state"] = seed
    clf = RandomForestClassifier(**p)
    clf.fit(X_tr, y_tr)
    return clf

def fit_logreg(X_tr, y_tr):
    lr = LogisticRegression(
        max_iter=2000, class_weight="balanced",
        solver="lbfgs", random_state=RANDOM_SEED, C=0.1,
    )
    lr.fit(X_tr, y_tr); return lr

def fit_lda(X_tr, y_tr):
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    lda.fit(X_tr, y_tr); return lda

def fit_qda(X_tr, y_tr):
    uniq, counts = np.unique(y_tr, return_counts=True)
    if len(uniq) < 2 or np.min(counts) < 2:
        return None
    for reg in [0.1, 0.25, 0.5, 0.8]:
        try:
            qda = QuadraticDiscriminantAnalysis(reg_param=reg)
            qda.fit(X_tr, y_tr); return qda
        except (np.linalg.LinAlgError, ValueError):
            pass
    return None

def predict_proba(model, X):
    return model.predict_proba(X)[:, 1]

# =============================================================================
# RECALIBRATION
# =============================================================================

def recalibrate_rf(rf_fitted, X_val, y_val):
    """Isotonic recalibration on val set only. Version-agnostic implementation."""
    from sklearn.isotonic import IsotonicRegression
    raw = rf_fitted.predict_proba(X_val)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(raw, y_val)

    class _CalibratedRF:
        def __init__(self, base, iso):
            self.base = base; self.iso = iso
            self.classes_ = base.classes_
        def predict_proba(self, X):
            raw = self.base.predict_proba(X)[:, 1]
            cal = np.clip(self.iso.predict(raw), 0, 1)
            return np.column_stack([1 - cal, cal])

    return _CalibratedRF(rf_fitted, iso)

# =============================================================================
# LEAKAGE SCAN
# =============================================================================

def single_feature_auc_scan(
    X_raw: pd.DataFrame, y: np.ndarray,
    groups: np.ndarray, outdir: str, supp_dir: str,
    label: str,
) -> pd.DataFrame:
    """
    Direction-specific leakage scan.
    RATE_lag1 is expected to flag for full population (documented).
    For repricing-only, RATE_lag1 should NOT flag since all rows have
    RATE_lag1 > 0.
    """
    gkf  = GroupKFold(n_splits=min(CV_FOLDS, len(np.unique(groups))))
    rows = []
    flagged = []

    known_explanations = {
        "RATE_lag1": (
            "RATE_lag1 flags in full population because activation rows "
            "(RATE_lag1==0) are always direction=1. This is documented "
            "in the class balance report. Sensitivity analysis without "
            "RATE_lag1 is included."
        ),
        "QUARTER": (
            "QUARTER reflects CMS annual update cycles. Valid predictive "
            "signal, not leakage."
        ),
        "YEAR": (
            "YEAR captures policy era trends. Valid structural feature."
        ),
    }

    for feat in X_raw.columns:
        vals      = X_raw[feat].to_numpy()
        fold_aucs = []
        for _, te_i in gkf.split(X_raw, y, groups=groups):
            y_te = y[te_i]; s_te = vals[te_i]
            if len(np.unique(y_te)) < 2 or np.all(s_te == s_te[0]):
                continue
            try:
                auc = float(roc_auc_score(y_te, s_te))
                auc = max(auc, 1.0 - auc)
                fold_aucs.append(auc)
            except ValueError:
                pass
        mean = float(np.mean(fold_aucs)) if fold_aucs else float("nan")
        std  = float(np.std(fold_aucs, ddof=1)) if len(fold_aucs) > 1 else float("nan")
        if not math.isnan(mean) and mean >= LEAKAGE_AUC_WARN:
            flagged.append((feat, mean))
        rows.append({
            "feature": feat, "n_folds_valid": len(fold_aucs),
            "auc_mean": mean, "auc_std": std,
            "leakage_flag": (not math.isnan(mean)) and mean >= LEAKAGE_AUC_WARN,
        })

    df = (pd.DataFrame(rows)
            .sort_values("auc_mean", ascending=False)
            .reset_index(drop=True))
    save_csv(os.path.join(supp_dir, f"single_feature_auc_{label}.csv"), df)

    if flagged:
        print(f"\n[Leakage scan — {label}] ⚠ {len(flagged)} flagged "
              f"(AUC ≥ {LEAKAGE_AUC_WARN}):")
        for f, a in flagged:
            print(f"   ⚠  {f}: {a:.3f}")
            if f in known_explanations:
                print(f"      → {known_explanations[f]}")
    else:
        print(f"\n[Leakage scan — {label}] ✓ No features exceed {LEAKAGE_AUC_WARN}.")

    print(f"\n[Leakage scan — {label}] Top 10:")
    print(df.head(10).to_string(index=False))
    return df

# =============================================================================
# CV / IMPORTANCE / SANITY
# =============================================================================

def run_groupkfold_cv_rf(
    X_raw: pd.DataFrame, y: np.ndarray,
    groups: np.ndarray, outdir: str, label: str,
) -> pd.DataFrame:
    n_folds = min(CV_FOLDS, len(np.unique(groups)))
    gkf     = GroupKFold(n_splits=n_folds)
    rows    = []
    for fold, (tr_i, te_i) in enumerate(
        gkf.split(X_raw, y, groups=groups), start=1
    ):
        X_tr, _, X_te = apply_preprocessing(
            X_raw.iloc[tr_i], X_raw.iloc[tr_i], X_raw.iloc[te_i]
        )
        y_te  = y[te_i]
        rf    = fit_rf(X_tr, y[tr_i])
        prob  = predict_proba(rf, X_te)
        valid = len(np.unique(y_te)) == 2
        m     = compute_prob_metrics(y_te, prob) if valid else {}
        rows.append({
            "fold": fold, "n_train": len(tr_i), "n_test": len(te_i),
            "n_pos_test": int(y_te.sum()), "n_neg_test": int((y_te==0).sum()),
            "valid": valid,
            "auc":    m.get("auc",    float("nan")),
            "pr_auc": m.get("pr_auc", float("nan")),
            "brier":  m.get("brier",  float("nan")),
        })
    df_cv = pd.DataFrame(rows)
    save_csv(os.path.join(outdir, f"groupkfold_rf_{label}.csv"), df_cv)
    valid_folds = df_cv[df_cv["valid"]]
    print(f"\n[GroupKFold — {label}] {len(valid_folds)}/{n_folds} folds valid")
    if len(valid_folds):
        print(f"  Mean AUC (valid folds) = {valid_folds['auc'].mean():.3f} "
              f"± {valid_folds['auc'].std(ddof=1):.3f}")
    return df_cv


def run_permutation_importance(
    model, X_test: pd.DataFrame, y_test: np.ndarray,
    outdir: str, paper_dir: str, label: str,
) -> pd.DataFrame:
    result = permutation_importance(
        model, X_test, y_test, scoring="roc_auc",
        n_repeats=PERM_REPEATS, random_state=RANDOM_SEED, n_jobs=-1,
    )
    df_imp = pd.DataFrame({
        "feature":         X_test.columns,
        "importance_mean": result.importances_mean,
        "importance_std":  result.importances_std,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    save_csv(os.path.join(outdir, f"permutation_importance_{label}.csv"), df_imp)
    plot_permutation_importance(
        df_imp,
        os.path.join(paper_dir, f"fig_permutation_importance_{label}.png"),
    )
    return df_imp


def compute_feature_stability(
    records: List[Dict], outdir: str, paper_dir: str, label: str,
) -> pd.DataFrame:
    if not records:
        return pd.DataFrame()
    all_feats: set = set()
    for r in records:
        all_feats.update(r.keys())
    counts = {f: 0 for f in all_feats}
    n = len(records)
    for rec in records:
        for f in sorted(rec, key=rec.get, reverse=True)[:10]:
            counts[f] += 1
    df_s = pd.DataFrame([
        {"feature": f, "top10_count": c, "top10_frac": c/n}
        for f, c in counts.items()
    ]).sort_values("top10_frac", ascending=False).reset_index(drop=True)
    save_csv(os.path.join(outdir, f"feature_stability_{label}.csv"), df_s)
    plot_feature_stability(
        df_s,
        os.path.join(paper_dir, f"fig_feature_stability_{label}.png"),
    )
    return df_s


def label_shuffle_sanity(
    X_raw: pd.DataFrame, y: np.ndarray,
    groups: np.ndarray, split: Split,
    outdir: str, label: str,
) -> Dict:
    rng    = np.random.default_rng(RANDOM_SEED + 777)
    y_shuf = y.copy()
    y_tr_c = y_shuf[split.train_idx].copy()
    rng.shuffle(y_tr_c)
    y_shuf[split.train_idx] = y_tr_c
    if np.array_equal(y[split.train_idx], y_shuf[split.train_idx]):
        print(f"[WARN — {label}] Label shuffle produced identical labels "
              f"(likely only one class in train). Skipping.")
        return {}
    X_tr, _, X_te = apply_preprocessing(
        X_raw.iloc[split.train_idx], X_raw.iloc[split.train_idx],
        X_raw.iloc[split.test_idx]
    )
    rf_s    = fit_rf(X_tr, y_shuf[split.train_idx])
    prob_s  = predict_proba(rf_s, X_te)
    y_te    = y[split.test_idx]
    valid   = len(np.unique(y_te)) == 2
    m       = compute_prob_metrics(y_te, prob_s) if valid else {}
    const_p = np.full(len(y_te), float(np.mean(y[split.train_idx])))
    m_c     = compute_prob_metrics(y_te, const_p) if valid else {}
    payload = {
        "auc_shuffled":      m.get("auc", float("nan")),
        "auc_constant_pred": m_c.get("auc", float("nan")),
        "valid_test_set":    valid,
        "n_test":            int(len(y_te)),
        "n_pos_test":        int(y_te.sum()),
        "n_neg_test":        int((y_te==0).sum()),
        "note": "AUC ~0.5 confirms no leakage. Invalid if test has only one class.",
    }
    save_json(os.path.join(outdir, f"label_shuffle_{label}.json"), payload)
    print(f"\n[Sanity — {label}] Label-shuffle AUC = "
          f"{payload['auc_shuffled']:.3f}  (target ~0.50)"
          f"{'  ⚠ test set had only one class' if not valid else ''}")
    return payload

# =============================================================================
# REPEATED 70/15/15 RUNS — FULL POPULATION
# =============================================================================

def run_repeated_splits_full(
    bundle: DataBundle,
    outdir: str,
    supp_dir: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[Split], Optional[Dict]]:
    """
    NEW-2: Track valid runs separately from total runs.
    A run is valid only if the test set contains both classes.
    Metrics are reported over valid runs only.
    """
    X_raw  = bundle.X_raw
    y      = bundle.y
    groups = bundle.groups
    label  = bundle.analysis_label
    prev   = bundle.global_prevalence

    results:               List[Dict] = []
    rf_test_aucs:          List[Tuple] = []
    run_importance_records: List[Dict] = []
    qda_success = 0
    n_valid_runs = 0
    n_invalid_runs = 0

    for run_id in range(1, N_RUNS + 1):
        seed  = RANDOM_SEED + run_id * 17
        split = grouped_train_val_test(
            groups, TEST_SIZE, VAL_SIZE_FROM_TRAIN, seed
        )
        assert_no_group_overlap(   # FIX-7
            groups[split.train_idx], groups[split.val_idx],
            groups[split.test_idx], run_id
        )

        y_tr  = y[split.train_idx]
        y_val = y[split.val_idx]
        y_te  = y[split.test_idx]

        # NEW-2: check if test set has both classes
        test_valid = len(np.unique(y_te)) == 2
        train_valid = (
            len(np.unique(y_tr))  == 2 and
            len(np.unique(y_val)) == 2
        )

        if not test_valid:
            n_invalid_runs += 1

        if not train_valid:
            print(f"[Run {run_id}] Skipped — only one class in train or val.")
            continue

        n_valid_runs += 1 if test_valid else 0
        print(f"\n===== RUN {run_id}/{N_RUNS} [{label}] =====")
        print(f"  Train:{len(y_tr)}  Val:{len(y_val)}  Test:{len(y_te)}"
              f"  n_decrease_test={int((y_te==0).sum())}"
              f"  valid={'✓' if test_valid else '✗ (no decreases in test)'}")

        X_tr, X_val, X_te = apply_preprocessing(
            X_raw.iloc[split.train_idx],
            X_raw.iloc[split.val_idx],
            X_raw.iloc[split.test_idx],
        )

        rf  = fit_rf(X_tr, y_tr, seed=seed)
        lr  = fit_logreg(X_tr, y_tr)
        lda = fit_lda(X_tr, y_tr)
        qda = fit_qda(X_tr, y_tr)
        if qda is not None:
            qda_success += 1

        models = {"RandomForest": rf, "LogisticRegression": lr, "LDA": lda}
        if qda is not None:
            models["QDA"] = qda

        for model_name, model in models.items():
            prob_tr  = predict_proba(model, X_tr)
            prob_val = predict_proba(model, X_val)
            prob_te  = predict_proba(model, X_te)

            t_star, _ = choose_threshold(y_val, prob_val)

            # Recalibrate RF on val
            if model_name == "RandomForest":
                try:
                    rf_cal      = recalibrate_rf(rf, X_val, y_val)
                    prob_te_cal = predict_proba(rf_cal, X_te)
                except Exception:
                    prob_te_cal = None
            else:
                prob_te_cal = None

            for split_name, yt, yp in [
                ("train", y_tr,  prob_tr),
                ("val",   y_val, prob_val),
                ("test",  y_te,  prob_te),
            ]:
                pm = compute_prob_metrics(yt, yp, prevalence=prev)
                tm = threshold_metrics(yt, yp, t_star)
                row = {
                    "run":        run_id,
                    "model":      model_name,
                    "split":      split_name,
                    "n":          len(yt),
                    "n_pos":      int(yt.sum()),
                    "n_neg":      int((yt==0).sum()),
                    "prevalence": float(np.mean(yt)),
                    "valid_run":  test_valid,
                    **{k: pm[k] for k in [
                        "auc","pr_auc","pr_auc_lift","brier","logloss","n_pos"
                    ]},
                    **{k: tm[k] for k in [
                        "threshold","precision","recall","f1","specificity",
                        "tp","fp","tn","fn"
                    ]},
                }
                if (model_name == "RandomForest" and split_name == "test"
                        and prob_te_cal is not None and test_valid):
                    pm_cal = compute_prob_metrics(yt, prob_te_cal)
                    row["brier_recal"]  = pm_cal["brier"]
                    row["auc_recal"]    = pm_cal["auc"]
                results.append(row)

            if model_name == "RandomForest" and test_valid:
                rf_auc_te = compute_prob_metrics(y_te, prob_te)["auc"]
                rf_test_aucs.append((run_id, split, rf_auc_te, t_star))

            if model_name == "RandomForest":
                try:
                    pi = permutation_importance(
                        rf, X_te, y_te, scoring="roc_auc",
                        n_repeats=3, random_state=seed, n_jobs=-1,
                    )
                    if test_valid:
                        run_importance_records.append(
                            dict(zip(X_te.columns, pi.importances_mean))
                        )
                except Exception:
                    pass

    df_runs = pd.DataFrame(results)
    save_csv(
        os.path.join(outdir, f"direction_repeated_runs_metrics_{label}.csv"),
        df_runs,
    )

    valid_total = n_valid_runs
    print(f"\n[{label}] Valid runs (test had both classes): "
          f"{valid_total}/{N_RUNS}")
    print(f"[{label}] Invalid runs (test had only increases): "
          f"{n_invalid_runs}/{N_RUNS}")

    save_json(os.path.join(outdir, f"run_validity_{label}.json"), {
        "n_total_runs":   N_RUNS,
        "n_valid_runs":   valid_total,
        "n_invalid_runs": n_invalid_runs,
        "note": (
            "A run is valid if the test set contains at least one decrease "
            "(minority class). Metrics are reported over valid runs only. "
            "The high invalid rate reflects the extreme class imbalance "
            f"({bundle.n_minority} total decreases in {len(y)} rows)."
        ),
    })

    if len(df_runs) == 0:
        raise RuntimeError("No runs completed.")

    # Summary over VALID runs only
    valid_runs = df_runs[df_runs["valid_run"] == True]
    metrics_to_summarize = [
        "auc","pr_auc","pr_auc_lift","brier","logloss",
        "precision","recall","f1","specificity",
    ]
    rows_summary = []
    for (model, spl), grp in valid_runs.groupby(["model","split"]):
        row = {
            "model":           model, "split": spl,
            "n_valid_runs":    int(grp["run"].nunique()),
            "mean_n":          float(grp["n"].mean()),
            "mean_n_pos":      float(grp["n_pos"].mean()),
            "mean_n_neg":      float(grp["n_neg"].mean()),
            "mean_prevalence": float(grp["prevalence"].mean()),
            "noskill_pr_auc":  prev,
        }
        for m in metrics_to_summarize:
            vals = grp[m].dropna()
            row[f"{m}_mean"] = float(vals.mean()) if len(vals) else float("nan")
            row[f"{m}_std"]  = float(vals.std(ddof=1)) if len(vals) > 1 else float("nan")
        if model == "RandomForest" and spl == "test" and "brier_recal" in grp:
            bc = grp["brier_recal"].dropna()
            row["brier_recal_mean"] = float(bc.mean()) if len(bc) else float("nan")
            row["brier_recal_std"]  = float(bc.std(ddof=1)) if len(bc) > 1 else float("nan")
        rows_summary.append(row)

    df_summary = pd.DataFrame(rows_summary)
    save_csv(
        os.path.join(outdir, f"direction_repeated_runs_summary_{label}.csv"),
        df_summary,
    )

    # FIX-5: median-run selection from valid runs only
    median_split, median_payload = None, None
    if rf_test_aucs:
        all_aucs = np.array([a for _,_,a,_ in rf_test_aucs])
        med_auc  = float(np.median(all_aucs))
        best_i   = int(np.argmin(np.abs(all_aucs - med_auc)))
        rep_id, median_split, rep_auc, rep_t = rf_test_aucs[best_i]
        print(f"\n[Median run — {label}] Run {rep_id}  "
              f"AUC={rep_auc:.3f}  median={med_auc:.3f}")
        median_payload = {
            "run": rep_id, "median_auc": med_auc,
            "rep_auc": rep_auc, "threshold": rep_t,
        }

    save_json(
        os.path.join(outdir, f"qda_availability_{label}.json"),
        {"n_runs": N_RUNS, "n_qda_succeeded": qda_success,
         "fraction": qda_success / N_RUNS},
    )

    _ = compute_feature_stability(
        run_importance_records, outdir=outdir,
        paper_dir=PAPER_DIR, label=label,
    )

    return df_runs, df_summary, median_split, median_payload

# =============================================================================
# LOGO-CV — REPRICING SUBANALYSIS
# =============================================================================

def run_logo_cv_repricing(
    bundle: DataBundle,
    outdir: str,
    paper_dir: str,
    supp_dir: str,
) -> pd.DataFrame:
    """
    NEW-4: Leave-One-Group-Out CV for the repricing subpopulation.
    With only 39 rows, LOGO-CV is the only valid CV design.
    Each fold holds out all rows from one HCPCS code.
    """
    X_raw  = bundle.X_raw
    y      = bundle.y
    groups = bundle.groups
    label  = bundle.analysis_label

    logo = LeaveOneGroupOut()
    rows = []
    prob_all, y_all = [], []

    print(f"\n[LOGO-CV — {label}]")
    print(f"  Total rows: {len(y)}  n_increase={bundle.n_majority}"
          f"  n_decrease={bundle.n_minority}")
    print(f"  Groups (HCPCS): {len(np.unique(groups))}")

    for fold, (tr_i, te_i) in enumerate(
        logo.split(X_raw, y, groups=groups), start=1
    ):
        y_te   = y[te_i]
        y_tr   = y[tr_i]

        # Only evaluate folds where test has both classes (very rare)
        # OR where test has minority class (even one decrease is informative)
        has_decrease = int((y_te == 0).sum()) > 0
        has_both     = len(np.unique(y_te)) == 2

        if len(np.unique(y_tr)) < 2:
            rows.append({
                "fold": fold, "group": groups[te_i[0]],
                "n_test": len(y_te), "n_decrease_test": int((y_te==0).sum()),
                "valid": False, "note": "train has only one class",
                "auc": float("nan"), "brier": float("nan"),
            })
            continue

        X_tr, _, X_te = apply_preprocessing(
            X_raw.iloc[tr_i], X_raw.iloc[tr_i], X_raw.iloc[te_i]
        )
        rf   = fit_rf(X_tr, y_tr)
        prob = predict_proba(rf, X_te)

        m = compute_prob_metrics(y_te, prob) if has_both else {}

        rows.append({
            "fold":              fold,
            "group":             groups[te_i[0]],
            "n_test":            len(y_te),
            "n_increase_test":   int(y_te.sum()),
            "n_decrease_test":   int((y_te==0).sum()),
            "valid":             has_both,
            "has_minority":      has_decrease,
            "auc":               m.get("auc",    float("nan")),
            "pr_auc":            m.get("pr_auc", float("nan")),
            "brier":             m.get("brier",  float("nan")),
        })

        if has_decrease:
            prob_all.extend(prob.tolist())
            y_all.extend(y_te.tolist())

    df_logo = pd.DataFrame(rows)
    save_csv(os.path.join(supp_dir, f"logo_cv_{label}.csv"), df_logo)

    valid_folds     = df_logo[df_logo["valid"] == True]
    minority_folds  = df_logo[df_logo.get("has_minority", False) == True]

    # Aggregate AUC across valid folds
    auc_vals = valid_folds["auc"].dropna()
    summary  = {
        "analysis":              label,
        "cv_method":             "Leave-One-Group-Out by HCPCS",
        "n_total_folds":         len(df_logo),
        "n_valid_folds":         len(valid_folds),
        "n_folds_with_minority": len(minority_folds),
        "auc_mean":    float(auc_vals.mean())    if len(auc_vals) > 0 else float("nan"),
        "auc_std":     float(auc_vals.std(ddof=1)) if len(auc_vals) > 1 else float("nan"),
        "auc_min":     float(auc_vals.min())     if len(auc_vals) > 0 else float("nan"),
        "auc_max":     float(auc_vals.max())     if len(auc_vals) > 0 else float("nan"),
    }

    # Pooled AUC across all folds with minority class
    if len(y_all) > 0 and len(np.unique(y_all)) == 2:
        try:
            summary["auc_pooled"] = float(
                roc_auc_score(np.array(y_all), np.array(prob_all))
            )
        except ValueError:
            summary["auc_pooled"] = float("nan")
    else:
        summary["auc_pooled"] = float("nan")

    summary["note"] = (
        "LOGO-CV is the only valid CV design for 39 rows. "
        "Most folds have no decreases in the test set, so valid "
        "per-fold AUC is available only for a subset of folds. "
        "Pooled AUC aggregates predictions across all folds that "
        "contained at least one decrease. Wide CIs are expected "
        "and reported honestly as a limitation."
    )
    save_json(os.path.join(paper_dir, f"logo_cv_summary_{label}.json"), summary)

    print(f"\n[LOGO-CV — {label}] Results:")
    print(f"  Total folds       : {summary['n_total_folds']}")
    print(f"  Valid folds (both classes) : {summary['n_valid_folds']}")
    print(f"  Folds with ≥1 decrease     : {summary['n_folds_with_minority']}")
    print(f"  Per-fold AUC (valid folds) : "
          f"{summary['auc_mean']:.3f} ± {summary['auc_std']:.3f}")
    print(f"  Pooled AUC                 : {summary['auc_pooled']:.3f}")

    return df_logo

# =============================================================================
# OOT EVALUATION
# =============================================================================

def run_oot_evaluation(
    bundle: DataBundle, outdir: str, supp_dir: str
) -> Optional[Dict]:
    """FIX-6: Three-way chronological OOT split."""
    X_raw  = bundle.X_raw
    y      = bundle.y
    t_idx  = bundle.time_index
    label  = bundle.analysis_label

    if t_idx is None:
        print(f"\n[OOT — {label}] No time column — skipping.")
        return None

    tr_i, va_i, te_i = out_of_time_split_three_way(t_idx)

    if len(te_i) == 0 or len(np.unique(y[te_i])) < 2:
        print(f"\n[OOT — {label}] Skipped — test set has only one class.")
        save_json(os.path.join(supp_dir, f"oot_skipped_{label}.json"), {
            "reason": "OOT test set has only one direction class. "
                      "Reflects extreme class imbalance in this period.",
        })
        return None

    X_tr, X_val, X_te = apply_preprocessing(
        X_raw.iloc[tr_i], X_raw.iloc[va_i], X_raw.iloc[te_i]
    )
    rf    = fit_rf(X_tr, y[tr_i])
    t_st  = 0.5
    if len(np.unique(y[va_i])) == 2:
        t_st, _ = choose_threshold(y[va_i], predict_proba(rf, X_val))

    prob = predict_proba(rf, X_te)
    m    = compute_prob_metrics(y[te_i], prob)
    tm   = threshold_metrics(y[te_i], prob, t_st)
    ci   = bootstrap_ci(y[te_i], prob, BOOTSTRAP_N, RANDOM_SEED + 200)

    payload = {
        "label": label,
        "n_train": len(tr_i), "n_val": len(va_i), "n_test": len(te_i),
        "n_pos_test": int(y[te_i].sum()), "n_neg_test": int((y[te_i]==0).sum()),
        **m, **tm,
        "ci_auc_95": list(ci["auc"]),
    }
    save_json(os.path.join(supp_dir, f"oot_rf_{label}.json"), payload)
    print(f"\n[OOT — {label}] AUC={m['auc']:.3f}  "
          f"F1={tm['f1']:.3f}  n_pos={y[te_i].sum()}")
    return payload

# =============================================================================
# REPRESENTATIVE RUN — PAPER FIGURES
# =============================================================================

def run_representative_rf(
    bundle: DataBundle,
    split: Split,
    t_star: float,
    outdir: str,
    paper_dir: str,
    supp_dir: str,
) -> Dict:
    label  = bundle.analysis_label
    X_raw  = bundle.X_raw
    y      = bundle.y

    X_tr, X_val, X_te = apply_preprocessing(
        X_raw.iloc[split.train_idx],
        X_raw.iloc[split.val_idx],
        X_raw.iloc[split.test_idx],
    )
    y_tr = y[split.train_idx]
    y_val = y[split.val_idx]
    y_te  = y[split.test_idx]

    rf  = fit_rf(X_tr, y_tr)
    lr  = fit_logreg(X_tr, y_tr)
    lda = fit_lda(X_tr, y_tr)
    qda = fit_qda(X_tr, y_tr)

    models = {"RandomForest": rf, "LogisticRegression": lr, "LDA": lda}
    if qda is not None:
        models["QDA"] = qda

    # Only plot if test set is valid
    if len(np.unique(y_te)) < 2:
        print(f"\n[Rep Run — {label}] Test set has only one class — "
              f"skipping plots. Metrics will be NaN.")

    roc_curves, pr_curves = [], []
    for mname, model in models.items():
        prob = predict_proba(model, X_te)
        m    = compute_prob_metrics(y_te, prob)
        if len(np.unique(y_te)) == 2:
            fpr, tpr, _ = roc_curve(y_te, prob)
            prec, rec, _ = precision_recall_curve(y_te, prob)
            roc_curves.append((mname, fpr, tpr, m["auc"]))
            pr_curves.append((mname, rec, prec, m["pr_auc"]))

    if roc_curves:
        plot_roc_multi(
            roc_curves,
            os.path.join(paper_dir, f"fig_roc_all_models_{label}.png"),
            f"ROC Curves — Direction Classifier (Test Set) [{label}]",
        )
        plot_pr_multi(
            pr_curves, bundle.global_prevalence,
            os.path.join(paper_dir, f"fig_pr_all_models_{label}.png"),
            f"PR Curves — Direction Classifier (Test Set) [{label}]",
        )

    # RF calibration
    prob_rf = predict_proba(rf, X_te)
    try:
        rf_cal      = recalibrate_rf(rf, X_val, y_val)
        prob_rf_cal = predict_proba(rf_cal, X_te)
    except Exception:
        prob_rf_cal = None

    slope_raw, int_raw = calibration_slope_intercept(y_te, prob_rf)
    slope_cal = int_cal = float("nan")
    if prob_rf_cal is not None and len(np.unique(y_te)) == 2:
        slope_cal, int_cal = calibration_slope_intercept(y_te, prob_rf_cal)

    if len(np.unique(y_te)) == 2:
        plot_calibration_single(
            y_te, prob_rf, slope_raw, int_raw,
            os.path.join(paper_dir, f"fig_calibration_rf_{label}.png"),
            f"RF Calibration [{label}]",
        )

    # Confusion matrix
    tm_rf = threshold_metrics(y_te, prob_rf, t_star)
    cm    = np.array([[tm_rf["tn"], tm_rf["fp"]], [tm_rf["fn"], tm_rf["tp"]]])
    plot_confusion_single(
        cm,
        os.path.join(supp_dir, f"fig_confusion_matrix_rf_{label}.png"),
        f"RF Confusion Matrix (t={t_star:.3f}) [{label}]",
    )

    # Permutation importance
    if len(np.unique(y_te)) == 2:
        _ = run_permutation_importance(
            rf, X_te, y_te, outdir, paper_dir, label
        )

    # Bootstrap CI
    m_rf = compute_prob_metrics(y_te, prob_rf, prevalence=bundle.global_prevalence)
    ci   = bootstrap_ci(y_te, prob_rf, BOOTSTRAP_N, RANDOM_SEED + 300)

    payload = {
        "label":           label,
        "n_test":          int(len(y_te)),
        "n_pos_test":      int(y_te.sum()),
        "n_neg_test":      int((y_te==0).sum()),
        "valid_test":      len(np.unique(y_te)) == 2,
        **m_rf, **tm_rf,
        "ci_auc_95":              list(ci["auc"]),
        "ci_pr_auc_95":           list(ci["pr_auc"]),
        "calibration_slope_raw":  slope_raw,
        "calibration_int_raw":    int_raw,
        "calibration_slope_recal": slope_cal,
        "calibration_int_recal":   int_cal,
    }
    save_json(
        os.path.join(outdir, f"rf_representative_test_{label}.json"), payload
    )
    print(f"\n[Rep Run — {label}] RF  AUC={m_rf['auc']:.3f}"
          f"  F1={tm_rf['f1']:.3f}"
          f"  n_decrease_test={int((y_te==0).sum())}"
          f"  valid={'✓' if payload['valid_test'] else '✗'}")
    return payload

# =============================================================================
# PAPER TABLE BUILDERS
# =============================================================================

def build_paper_results_table(
    df_summary: pd.DataFrame,
    outdir: str,
    global_prevalence: float,
    majority_baseline: Dict,
    label: str,
) -> pd.DataFrame:
    """
    NEW-5: Includes majority-class baseline row in every results table.
    Reports only over valid runs.
    """
    paper_metrics = [
        "auc","pr_auc","pr_auc_lift","f1","brier","recall","precision","specificity"
    ]
    rows = []

    # Majority-class baseline row first
    rows.append({
        "model":           "MajorityClass_Baseline",
        "split":           "test",
        "n_valid_runs":    "—",
        "mean_n_pos":      "—",
        "noskill_pr_auc":  f"{global_prevalence:.4f}",
        "auc":             "0.500",
        "pr_auc":          f"{global_prevalence:.3f}",
        "pr_auc_lift":     "0.000",
        "f1":              f"{majority_baseline.get('f1', 0):.3f}",
        "recall":          f"{majority_baseline.get('recall', 1.0):.3f}",
        "precision":       f"{majority_baseline.get('precision', global_prevalence):.3f}",
        "specificity":     f"{majority_baseline.get('specificity', 0):.3f}",
        "brier":           "—",
        "note":            "Always predicts majority class (increase). Minimum bar.",
    })

    for _, r in df_summary.iterrows():
        row = {
            "model":          r["model"],
            "split":          r["split"],
            "n_valid_runs":   r.get("n_valid_runs", "—"),
            "mean_n_pos":     r.get("mean_n_pos", float("nan")),
            "noskill_pr_auc": global_prevalence,
            "note":           "",
        }
        for m in paper_metrics:
            mc, sc = f"{m}_mean", f"{m}_std"
            if mc in r and not (isinstance(r[mc], float) and math.isnan(r[mc])):
                row[m] = f"{r[mc]:.3f} ± {r[sc]:.3f}"
            else:
                row[m] = "—"
        rows.append(row)

    df_paper = pd.DataFrame(rows)
    save_csv(os.path.join(outdir, f"TABLE_direction_results_{label}.csv"), df_paper)
    return df_paper


def build_sanity_check_table(
    shuffle_payload: Dict, real_rf_auc: float,
    prevalence: float, outdir: str, label: str,
) -> pd.DataFrame:
    rows = [
        {"Model / Condition": "RF (real labels)",
         "AUC": f"{real_rf_auc:.3f}",
         "No-skill": f"{prevalence:.3f}",
         "Note": "Full pipeline on true labels"},
        {"Model / Condition": "RF (labels shuffled in train)",
         "AUC": f"{shuffle_payload.get('auc_shuffled', float('nan')):.3f}",
         "No-skill": f"{prevalence:.3f}",
         "Note": "Should be ≈ 0.50 if no leakage"},
        {"Model / Condition": "Majority-class predictor",
         "AUC": "0.500",
         "No-skill": f"{prevalence:.3f}",
         "Note": "Always predicts increase"},
    ]
    df = pd.DataFrame(rows)
    save_csv(os.path.join(outdir, f"TABLE_sanity_check_{label}.csv"), df)
    return df

# =============================================================================
# HYPERPARAMETER SWEEP
# =============================================================================

def run_rf_hyperparam_sweep(
    X_raw: pd.DataFrame, y: np.ndarray,
    groups: np.ndarray, train_idx: np.ndarray,
    outdir: str, label: str,
) -> pd.DataFrame:
    X_tr_raw   = X_raw.iloc[train_idx]
    y_tr       = y[train_idx]
    groups_tr  = groups[train_idx]
    n_folds    = min(CV_FOLDS, len(np.unique(groups_tr)))
    gkf        = GroupKFold(n_splits=n_folds)
    configs    = [
        {"config_name": f"trees{n}_depth{d if d else 'None'}",
         "n_estimators": n, "max_depth": d}
        for n in N_ESTIMATORS_GRID for d in MAX_DEPTH_GRID
    ]
    rows = []
    for ci, cfg in enumerate(configs, 1):
        print(f"  [Sweep — {label}] {ci}/{len(configs)}: {cfg['config_name']}")
        for fold, (tr_r, te_r) in enumerate(
            gkf.split(X_tr_raw, y_tr, groups=groups_tr), 1
        ):
            X_f_tr, _, X_f_te = apply_preprocessing(
                X_tr_raw.iloc[tr_r], X_tr_raw.iloc[tr_r],
                X_tr_raw.iloc[te_r]
            )
            rf_cfg = RandomForestClassifier(
                n_estimators=cfg["n_estimators"],
                max_depth=cfg["max_depth"],
                min_samples_split=RF_PARAMS["min_samples_split"],
                min_samples_leaf=RF_PARAMS["min_samples_leaf"],
                max_features=RF_PARAMS["max_features"],
                bootstrap=RF_PARAMS["bootstrap"],
                n_jobs=RF_PARAMS["n_jobs"],
                class_weight=RF_PARAMS["class_weight"],
                random_state=RANDOM_SEED + ci * 100 + fold,
            )
            rf_cfg.fit(X_f_tr, y_tr[tr_r])
            y_f_te = y_tr[te_r]
            # Both conditions required: model must have seen both classes
            # in training AND test set must contain both classes
            model_has_both = len(rf_cfg.classes_) == 2
            test_has_both  = len(np.unique(y_f_te)) == 2
            valid = model_has_both and test_has_both
            if valid:
                prob = rf_cfg.predict_proba(X_f_te)[:, 1]
                m    = compute_prob_metrics(y_f_te, prob)
            else:
                m = {"auc": float("nan"), "pr_auc": float("nan"),
                     "brier": float("nan"), "logloss": float("nan")}
            rows.append({
                "config_name":  cfg["config_name"],
                "n_estimators": cfg["n_estimators"],
                "max_depth":    cfg["max_depth"],
                "fold": fold, "valid": valid,
                **{k: m[k] for k in ["auc","pr_auc","brier","logloss"]},
            })
    df_long = pd.DataFrame(rows)
    save_csv(os.path.join(outdir, f"rf_hyperparam_sweep_{label}.csv"), df_long)

    rows_sum = []
    for cfg_name, grp in df_long.groupby("config_name"):
        valid_grp = grp[grp["valid"] == True]
        row = {"config_name": cfg_name,
               "n_estimators": grp["n_estimators"].iloc[0],
               "max_depth":    grp["max_depth"].iloc[0],
               "n_valid_folds": len(valid_grp)}
        for col in ["auc","pr_auc","brier"]:
            vals = valid_grp[col].dropna()
            row[f"{col}_mean"] = float(vals.mean()) if len(vals) else float("nan")
            row[f"{col}_std"]  = float(vals.std(ddof=1)) if len(vals) > 1 else float("nan")
        rows_sum.append(row)
    df_sum = pd.DataFrame(rows_sum)
    save_csv(os.path.join(outdir, f"rf_hyperparam_sweep_summary_{label}.csv"), df_sum)
    return df_long

# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    seed_everything(RANDOM_SEED)
    ensure_dirs(OUTPUT_DIR, PAPER_DIR, SUPP_DIR)

    # ── [1] Load ──────────────────────────────────────────────────────────────
    print(f"\n[1] Loading: {FEATURE_CSV_PATH}")
    df_full = pd.read_csv(FEATURE_CSV_PATH)
    print(f"    Rows: {len(df_full):,}   Cols: {len(df_full.columns):,}")

    # ── [2] Build populations ─────────────────────────────────────────────────
    df_full_pop    = build_direction_population(df_full, repricing_only=False)
    df_repricing   = build_direction_population(df_full, repricing_only=True)

    print(f"\n[2] Population sizes:")
    print(f"    Full change population : {len(df_full_pop):,} rows")
    print(f"    Repricing-only         : {len(df_repricing):,} rows")

    # ── [3] Class balance reports ─────────────────────────────────────────────
    print(f"\n[3] Class balance reports")
    cb_full = report_class_balance(df_full_pop, "full",      OUTPUT_DIR, PAPER_DIR)
    cb_rep  = report_class_balance(df_repricing, "repricing", OUTPUT_DIR, PAPER_DIR)

    # ── [4] Prepare feature bundles ───────────────────────────────────────────
    bundle_full = prepare_Xy(df_full_pop,  "full")
    bundle_rep  = prepare_Xy(df_repricing, "repricing")

    # RATE_lag1 sensitivity bundle for full population
    bundle_nrl  = prepare_Xy(df_full_pop,  "full_no_rate_lag1", drop_rate_lag1=True)

    save_json(os.path.join(OUTPUT_DIR, "run_metadata.json"), {
        "feature_csv":         FEATURE_CSV_PATH,
        "n_full_pop":          int(len(df_full_pop)),
        "n_repricing_pop":     int(len(df_repricing)),
        "n_features_full":     int(bundle_full.X_raw.shape[1]),
        "n_features_repricing":int(bundle_rep.X_raw.shape[1]),
        "prevalence_full":     bundle_full.global_prevalence,
        "prevalence_repricing":bundle_rep.global_prevalence,
        "rf_params":           RF_PARAMS,
        "n_runs":              N_RUNS,
        "split_config":        {"test_size": TEST_SIZE,
                                "val_size_from_train": VAL_SIZE_FROM_TRAIN},
        "cross_schedule_note": (
            "CLFS 2024-2026 is activation-dominated (97.8% increases). "
            "PFS, AFS, DMEPOS are expected to have more balanced "
            "direction distributions. This analysis establishes the "
            "methodology for all four fee schedules."
        ),
    })

    # ── [5] Leakage scans ─────────────────────────────────────────────────────
    print(f"\n[5] Single-feature AUC leakage scans")
    _ = single_feature_auc_scan(
        bundle_full.X_raw, bundle_full.y, bundle_full.groups,
        OUTPUT_DIR, SUPP_DIR, "full"
    )
    _ = single_feature_auc_scan(
        bundle_rep.X_raw, bundle_rep.y, bundle_rep.groups,
        OUTPUT_DIR, SUPP_DIR, "repricing"
    )

    # ── [6] FULL POPULATION — repeated 70/15/15 runs ─────────────────────────
    print(f"\n[6] Repeated 70/15/15 runs — FULL population")
    df_runs_full, df_sum_full, rep_split_full, rep_payload_full = \
        run_repeated_splits_full(bundle_full, OUTPUT_DIR, SUPP_DIR)

    print("\n[6a] Summary (valid runs, test split, full):")
    test_sum = df_sum_full[df_sum_full["split"] == "test"]
    if len(test_sum):
        print(test_sum[["model","n_valid_runs","auc_mean","auc_std",
                         "f1_mean","brier_mean"]].to_string(index=False))

    # ── [7] RATE_lag1 SENSITIVITY — full population ───────────────────────────
    print(f"\n[7] RATE_lag1 sensitivity — full population (no RATE_lag1)")
    df_runs_nrl, df_sum_nrl, rep_split_nrl, rep_payload_nrl = \
        run_repeated_splits_full(bundle_nrl, OUTPUT_DIR, SUPP_DIR)

    # ── [8] AUC gap plot ──────────────────────────────────────────────────────
    plot_auc_gap(
        df_runs_full,
        os.path.join(SUPP_DIR, "fig_train_test_auc_gap_full.png")
    )

    # ── [9] GroupKFold CV — full population ───────────────────────────────────
    print(f"\n[9] GroupKFold CV — full population")
    _ = run_groupkfold_cv_rf(
        bundle_full.X_raw, bundle_full.y, bundle_full.groups,
        SUPP_DIR, "full"
    )

    # ── [10] Hyperparameter sweep — full population ───────────────────────────
    if rep_split_full is not None:
        print(f"\n[10] RF hyperparameter sweep — full population")
        _ = run_rf_hyperparam_sweep(
            bundle_full.X_raw, bundle_full.y, bundle_full.groups,
            rep_split_full.train_idx, SUPP_DIR, "full"
        )

    # ── [11] OOT evaluation — full population ─────────────────────────────────
    print(f"\n[11] OOT evaluation — full population")
    _ = run_oot_evaluation(bundle_full, OUTPUT_DIR, SUPP_DIR)

    # ── [12] Representative run — full population ─────────────────────────────
    real_rf_auc_full = float("nan")
    if rep_split_full is not None:
        print(f"\n[12] Representative run figures — full population")
        rep_result_full = run_representative_rf(
            bundle_full, rep_split_full,
            t_star=rep_payload_full["threshold"],
            outdir=OUTPUT_DIR, paper_dir=PAPER_DIR, supp_dir=SUPP_DIR,
        )
        real_rf_auc_full = rep_result_full.get("auc", float("nan"))

    # ── [13] Label-shuffle sanity — full population ───────────────────────────
    if rep_split_full is not None:
        print(f"\n[13] Label-shuffle sanity check — full population")
        shuffle_full = label_shuffle_sanity(
            bundle_full.X_raw, bundle_full.y, bundle_full.groups,
            rep_split_full, OUTPUT_DIR, "full"
        )
        sanity_tbl = build_sanity_check_table(
            shuffle_full, real_rf_auc_full,
            bundle_full.global_prevalence, PAPER_DIR, "full"
        )
        print(sanity_tbl.to_string(index=False))

    # ── [14] Paper table — full population ────────────────────────────────────
    mc_full = majority_class_metrics(bundle_full.y)
    paper_tbl_full = build_paper_results_table(
        df_sum_full[df_sum_full["split"] == "test"],
        PAPER_DIR, bundle_full.global_prevalence, mc_full, "full"
    )
    print("\n[14] Paper table (full population, test, valid runs only):")
    print(paper_tbl_full.to_string(index=False))

    # ── [15] REPRICING SUBANALYSIS — LOGO-CV ──────────────────────────────────
    print(f"\n{'='*60}")
    print("[15] REPRICING SUBANALYSIS — Leave-One-Group-Out CV")
    print(f"{'='*60}")
    df_logo = run_logo_cv_repricing(
        bundle_rep, OUTPUT_DIR, PAPER_DIR, SUPP_DIR
    )

    # ── [16] OOT — repricing ──────────────────────────────────────────────────
    print(f"\n[16] OOT evaluation — repricing subpopulation")
    _ = run_oot_evaluation(bundle_rep, OUTPUT_DIR, SUPP_DIR)

    # ── [17] Paper table — repricing ─────────────────────────────────────────
    mc_rep = majority_class_metrics(bundle_rep.y)
    # For repricing, we use LOGO-CV summary rather than repeated splits table
    logo_summary_path = os.path.join(PAPER_DIR, "logo_cv_summary_repricing.json")
    if os.path.exists(logo_summary_path):
        with open(logo_summary_path) as f:
            logo_sum = json.load(f)
        logo_row = pd.DataFrame([{
            "model":        "RandomForest (LOGO-CV)",
            "split":        "leave-one-group-out",
            "n_valid_runs": logo_sum.get("n_valid_folds", "—"),
            "auc":          f"{logo_sum.get('auc_mean', float('nan')):.3f} "
                            f"± {logo_sum.get('auc_std', float('nan')):.3f}",
            "auc_pooled":   f"{logo_sum.get('auc_pooled', float('nan')):.3f}",
            "note":         "Exploratory. Wide CIs expected at n=39.",
        }])
        save_csv(
            os.path.join(PAPER_DIR, "TABLE_direction_results_repricing.csv"),
            logo_row
        )
        print("\n[17] Repricing LOGO-CV table:")
        print(logo_row.to_string(index=False))

    # ── Done ──────────────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print("DONE. Stage 2 Direction Classifier outputs written to:")
    print(f"  PAPER/        → {PAPER_DIR}")
    print(f"  SUPPLEMENTARY → {SUPP_DIR}")
    print(f"  RAW DATA      → {OUTPUT_DIR}")
    print("\nPAPER/ contents:")
    print("  class_balance_full.json              Class balance + majority baseline")
    print("  class_balance_repricing.json         Repricing subpop balance")
    print("  TABLE_direction_results_full.csv     Main results table (valid runs)")
    print("  TABLE_direction_results_repricing.csv LOGO-CV repricing results")
    print("  TABLE_sanity_check_full.csv          Sanity check table")
    print("  fig_roc_all_models_full.png          ROC curves")
    print("  fig_pr_all_models_full.png           PR curves")
    print("  fig_calibration_rf_full.png          Calibration")
    print("  fig_permutation_importance_full.png  Feature importance")
    print("  fig_feature_stability_full.png       Importance stability")
    print("  logo_cv_summary_repricing.json       Repricing LOGO-CV summary")
    print("\nSUPPLEMENTARY/ contents:")
    print("  fig_train_test_auc_gap_full.png      Overfitting gap (valid runs)")
    print("  fig_confusion_matrix_rf_full.png     Confusion matrix")
    print("  single_feature_auc_full.csv          Leakage scan (full pop)")
    print("  single_feature_auc_repricing.csv     Leakage scan (repricing)")
    print("  groupkfold_rf_full.csv               GroupKFold results")
    print("  rf_hyperparam_sweep_full.csv         Sweep results")
    print("  logo_cv_repricing.csv                Full LOGO fold detail")
    print("  oot_rf_full.json / oot_skipped*.json OOT results")
    print("="*70)


if __name__ == "__main__":
    main()