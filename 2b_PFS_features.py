#!/usr/bin/env python3
"""
Script 2a: Feature Engineering for PFS Quarterly Modeling
==========================================================
Input : pfs_master_long.csv
Output: pfs_features.csv
        pfs_features_no_quarter.csv  (ablation — YEAR/QUARTER removed)

SCHEDULE CONTEXT
----------------
The Physician Fee Schedule (PFS) is fundamentally different from CLFS:
  - 21.6% change prevalence vs 1.4% in CLFS
  - Direction is balanced: 45.6% increases, 54.4% decreases
    (vs 97.8% increases in CLFS — direction classification is a REAL problem here)
  - Magnitude scale: mean $2.29, max $264 (vs mean $948, max $7,582 in CLFS)
  - 34,179 repricing events vs 39 in CLFS — robust repricing analysis possible
  - Primary rate column: NON-FACILITY TOTAL (renamed to RATE)
  - Rich structural features: RVU components, conversion factor,
    status code, global days — none of which exist in CLFS

LEAKAGE FIXES — same framework as CLFS (all fixes applied)
------------------------------------------------------------
LEAK-FIX-1  Rolling RATE stats use .shift(1) BEFORE .rolling()
            Window at time t covers [t-w .. t-1], never RATE_t.

LEAK-FIX-2  change_freq rolling windows built from changed_flag_lag1
            (lagged flag), so current-quarter event is excluded.

LEAK-FIX-3  quarters_since_last_change counts time since most recent
            change STRICTLY BEFORE current row (uses lagged flag).

LEAK-FIX-4  All lag-1 columns built explicitly.

LEAK-FIX-5  CONV_FACTOR features use only lagged values.
            CONV_FACTOR_lag1        = prior quarter's conversion factor
            CONV_FACTOR_delta_lag1  = change in CF from t-2 to t-1
            CONV_FACTOR_changed_lag1 = binary: CF changed at t-1?
            The current-quarter CF is NOT used even though it is
            publicly available before rates take effect, to maintain
            strict temporal leakage-free evaluation.

LEAK-FIX-6  WORK_RVU, TOTAL_RVU, STATUS_CODE, GLOB_DAYS all use
            lag-1 versions as features. Current-quarter values
            are audit-only.

NEW PFS-SPECIFIC FEATURES
--------------------------
PFS-1  CONV_FACTOR_lag1         — prior quarter conversion factor
PFS-2  CONV_FACTOR_delta_lag1   — CF change from t-2 to t-1
PFS-3  CONV_FACTOR_changed_lag1 — binary: CF changed last quarter?
PFS-4  WORK_RVU_lag1            — prior quarter work RVU
PFS-5  WORK_RVU_roll_mean_4q_lag1 — rolling mean of prior work RVUs
PFS-6  WORK_RVU_roll_std_4q_lag1  — rolling std of prior work RVUs
PFS-7  TOTAL_RVU_lag1           — prior quarter total RVU
PFS-8  STATUS_CODE_encoded      — integer encoding of STATUS CODE
PFS-9  STATUS_CODE_changed_lag1 — binary: status changed last quarter?
PFS-10 GLOB_DAYS_encoded        — integer encoding of GLOB DAYS
PFS-11 is_surgical              — binary: 000/010/090 global period?
PFS-12 PCTC_IND_encoded         — professional/technical component
PFS-13 hcpcs_prefix_encoded     — HCPCS code family (first char)
PFS-14 proc_category_encoded    — procedure category from DESCRIPTION
PFS-15 description_length       — char length of DESCRIPTION

REGIME THRESHOLDS (for Stage 3)
---------------------------------
Based on PFS magnitude distribution (mean=$2.29, max=$264):
  Small  : |Δ| < $1.00    (covers ~33rd percentile)
  Medium : $1.00 ≤ |Δ| < $5.00  (covers ~33rd-90th percentile)
  Large  : |Δ| ≥ $5.00    (covers top ~10%)
These are fixed dollar values for cross-schedule comparability.

AUDIT COLUMNS
-------------
LEAKY_* columns reproduce original (incorrect) rolling computations
for verification. Never use as model features.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# =============================================================================
# CONFIG
# =============================================================================

INPUT_FILE             = "pfs_master_long.csv"
OUTPUT_FILE            = "pfs_features.csv"
OUTPUT_FILE_NO_QUARTER = "pfs_features_no_quarter.csv"

ROLL_WINDOWS      = [4, 8]
MIN_QUARTERS      = 2

# ── Rate column in master ────────────────────────────────────────────────────
RATE_COL_MASTER = "NON-FACILITY TOTAL"

# ── Regime thresholds ─────────────────────────────────────────────────────────
REGIME_SMALL_MAX = 1.00    # |Δ| < $1.00
REGIME_LARGE_MIN = 5.00    # |Δ| ≥ $5.00

# ── STATUS CODE encoding ──────────────────────────────────────────────────────
STATUS_CODE_MAP = {
    'A': 0,   # Active — separately payable
    'R': 1,   # Restricted coverage
    'B': 2,   # Bundled
    'C': 3,   # Carrier-priced
    'E': 4,   # Excluded
    'I': 5,   # Informational / not separately payable
    'J': 6,   # Anesthesia
    'M': 7,   # Multiple surgery rules
    'N': 8,   # Non-covered
    'P': 9,   # Bundled/excluded
    'T': 10,  # Injections
    'X': 11,  # Bundled/excluded
}

# ── GLOB DAYS encoding ────────────────────────────────────────────────────────
GLOB_DAYS_MAP = {
    '000': 0,   # Minor surgery, no follow-up
    '010': 1,   # Minor surgery, 10-day global
    '090': 2,   # Major surgery, 90-day global
    'MMM': 3,   # Endoscopic/maternity
    'XXX': 4,   # Global concept not applicable
    'YYY': 5,   # Payer determines global period
    'ZZZ': 6,   # Add-on code
}

# ── PCTC IND encoding ────────────────────────────────────────────────────────
# 0=complete, 1=professional, 2=technical, 3=both, 9=concept
PCTC_IND_MAP = {
    0.0: 0,   # Complete service
    1.0: 1,   # Professional component only
    2.0: 2,   # Technical component only
    3.0: 3,   # Both components
    9.0: 4,   # Concept of a procedure
}

# ── HCPCS prefix encoding ─────────────────────────────────────────────────────
def _encode_hcpcs_prefix(hcpcs: str) -> int:
    """
    Encode HCPCS code family from first character.
    Consistent with CLFS encoding for cross-schedule comparability.
    """
    if pd.isna(hcpcs) or len(str(hcpcs)) < 1:
        return 9
    h = str(hcpcs).upper()
    if h[0].isdigit():
        return int(h[0])   # 0-9 numeric prefixes
    char_map = {
        'A': 10, 'B': 11, 'C': 12, 'D': 13, 'E': 14,
        'G': 15, 'H': 16, 'J': 17, 'K': 18, 'L': 19,
        'M': 20, 'P': 21, 'Q': 22, 'R': 23, 'S': 24,
        'T': 25, 'U': 26, 'V': 27,
    }
    return char_map.get(h[0], 99)

# ── Procedure category from DESCRIPTION ───────────────────────────────────────
PROC_CATEGORY_MAP = {
    'anesthesia':  0,
    'surgery':     1,
    'radiology':   2,
    'pathology':   3,
    'medicine':    4,
    'evaluation':  5,
    'other':       6,
}

def _classify_proc_category(desc: str) -> str:
    if pd.isna(desc):
        return 'other'
    d = str(desc).lower()
    if re.search(r'\banesth\b', d):
        return 'anesthesia'
    if re.search(r'\brepair\b|\bexcision\b|\bincision\b|\bsurg\b|\btransplant\b|\bamputation\b|\bfusion\b|\barthroplasty\b', d):
        return 'surgery'
    if re.search(r'\bx-ray\b|\bct\b|\bmri\b|\bultra\b|\bimaging\b|\bscan\b|\bray\b|\bnuclear\b|\bpet\b', d):
        return 'radiology'
    if re.search(r'\bpath\b|\bbiopsy\b|\bculture\b|\bsmear\b|\bspecimen\b|\bcytology\b|\bhistology\b', d):
        return 'pathology'
    if re.search(r'\binjection\b|\binfusion\b|\bvaccin\b|\btherapy\b|\btreatment\b|\bdialysis\b|\bchemotherapy\b', d):
        return 'medicine'
    if re.search(r'\boffice\b|\bvisit\b|\bconsult\b|\bexam\b|\bevaluation\b|\bmanagement\b', d):
        return 'evaluation'
    return 'other'

# =============================================================================
# HELPERS
# =============================================================================

def quarter_index_from_yq(df: pd.DataFrame) -> pd.Series:
    """Build global Q_INDEX from YEAR and QUARTER columns."""
    return df["YEAR"].astype(int) * 4 + (df["QUARTER"].astype(int) - 1)


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """LEAK-FIX-4: Build lag-1 versions of RATE and changed_flag."""
    for col in ["RATE", "changed_flag"]:
        if col in df.columns:
            df[f"{col}_lag1"] = df.groupby("HCPCS")[col].shift(1)
    return df


def add_rolling_rate_features(df: pd.DataFrame, windows: list) -> pd.DataFrame:
    """LEAK-FIX-1 + LEAK-FIX-2: Rolling windows on lagged series."""
    for w in windows:
        df[f"rate_roll_mean_{w}q_lag1"] = (
            df.groupby("HCPCS")["RATE_lag1"]
              .transform(lambda s: s.rolling(window=w, min_periods=2).mean())
        )
        df[f"rate_roll_std_{w}q_lag1"] = (
            df.groupby("HCPCS")["RATE_lag1"]
              .transform(lambda s: s.rolling(window=w, min_periods=2).std())
        )
        df[f"change_freq_{w}q_lag1"] = (
            df.groupby("HCPCS")["changed_flag_lag1"]
              .transform(lambda s: s.rolling(window=w, min_periods=2).mean())
        )
    return df


def add_quarters_since_change(df: pd.DataFrame) -> pd.DataFrame:
    """LEAK-FIX-3: quarters_since_last_change from lagged flag only."""
    def _qslc(group: pd.DataFrame) -> pd.DataFrame:
        flag_lag = group["changed_flag_lag1"].to_numpy()
        n        = len(flag_lag)
        result   = np.full(n, np.nan, dtype=float)
        last_at  = -1
        for i in range(n):
            if np.isnan(flag_lag[i]):
                result[i] = np.nan
                continue
            if flag_lag[i] == 1:
                last_at = i
            if last_at >= 0:
                result[i] = float(i - last_at)
        group["quarters_since_last_change"] = result
        return group

    df = df.groupby("HCPCS", group_keys=False).apply(_qslc)
    return df


def add_conv_factor_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    LEAK-FIX-5: All CONV_FACTOR features use only lagged values.

    The conversion factor is schedule-level (same for all codes in
    a given quarter), so we compute lags at the schedule level
    (by Q_INDEX) not per-HCPCS.

    PFS-1: CONV_FACTOR_lag1         — CF from prior quarter
    PFS-2: CONV_FACTOR_delta_lag1   — change in CF from t-2 to t-1
    PFS-3: CONV_FACTOR_changed_lag1 — binary: CF changed at t-1?
    """
    if "CONV FACTOR" not in df.columns:
        print("[WARN] CONV FACTOR not found — skipping CF features.")
        df["CONV_FACTOR_lag1"]         = np.nan
        df["CONV_FACTOR_delta_lag1"]   = np.nan
        df["CONV_FACTOR_changed_lag1"] = 0
        return df

    # One CF value per Q_INDEX (schedule-level, not code-level)
    qindex_cf = (
        df[["Q_INDEX", "CONV FACTOR"]]
        .drop_duplicates("Q_INDEX")
        .sort_values("Q_INDEX")
        .set_index("Q_INDEX")["CONV FACTOR"]
    )

    # Lag by 1 quarter at the schedule level
    cf_lag1      = qindex_cf.shift(1)
    cf_lag2      = qindex_cf.shift(2)
    cf_delta_lag = cf_lag1 - cf_lag2
    cf_changed   = (cf_delta_lag != 0).astype(int)
    cf_changed[cf_lag1.isna() | cf_lag2.isna()] = 0

    # Map back to full df by Q_INDEX
    df["CONV_FACTOR_lag1"]         = df["Q_INDEX"].map(cf_lag1)
    df["CONV_FACTOR_delta_lag1"]   = df["Q_INDEX"].map(cf_delta_lag)
    df["CONV_FACTOR_changed_lag1"] = df["Q_INDEX"].map(cf_changed).fillna(0).astype(int)

    n_cf = df["CONV_FACTOR_lag1"].notna().sum()
    print(f"  CONV_FACTOR_lag1: {n_cf:,} non-null rows")
    print(f"  CONV_FACTOR values by quarter:")
    for qi, cf in qindex_cf.items():
        lag = cf_lag1.get(qi, np.nan)
        delta = cf_delta_lag.get(qi, np.nan)
        print(f"    Q_INDEX={qi}  CF={cf:.4f}  lag1={lag:.4f}  delta={delta:.4f}")

    return df


def add_rvu_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    LEAK-FIX-6: All RVU features use lag-1 values.

    PFS-4: WORK_RVU_lag1               — prior quarter work RVU
    PFS-5: WORK_RVU_roll_mean_4q_lag1  — rolling mean of prior work RVUs
    PFS-6: WORK_RVU_roll_std_4q_lag1   — rolling std of prior work RVUs
    PFS-7: TOTAL_RVU_lag1              — prior quarter total RVU
    """
    if "WORK RVU" not in df.columns:
        print("[WARN] WORK RVU not found — skipping RVU features.")
        for col in ["WORK_RVU_lag1","WORK_RVU_roll_mean_4q_lag1",
                    "WORK_RVU_roll_std_4q_lag1","TOTAL_RVU_lag1"]:
            df[col] = np.nan
        return df

    # Compute TOTAL_RVU = WORK + NON-FAC PE + MP (current quarter for target only)
    df["_TOTAL_RVU_current"] = (
        df["WORK RVU"].fillna(0) +
        df["NON-FAC PE RVU"].fillna(0) +
        df["MP RVU"].fillna(0)
    )

    # Lag all RVU values per HCPCS
    df["WORK_RVU_lag1"]   = df.groupby("HCPCS")["WORK RVU"].shift(1)
    df["TOTAL_RVU_lag1"]  = df.groupby("HCPCS")["_TOTAL_RVU_current"].shift(1)

    # Rolling stats on lagged WORK_RVU
    df["WORK_RVU_roll_mean_4q_lag1"] = (
        df.groupby("HCPCS")["WORK_RVU_lag1"]
          .transform(lambda s: s.rolling(window=4, min_periods=2).mean())
    )
    df["WORK_RVU_roll_std_4q_lag1"] = (
        df.groupby("HCPCS")["WORK_RVU_lag1"]
          .transform(lambda s: s.rolling(window=4, min_periods=2).std())
    )

    # Drop temp column
    df = df.drop(columns=["_TOTAL_RVU_current"])
    return df


def add_structural_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add PFS-specific structural features.

    PFS-8:  STATUS_CODE_encoded      — integer from STATUS CODE
    PFS-9:  STATUS_CODE_changed_lag1 — binary: status changed last quarter?
    PFS-10: GLOB_DAYS_encoded        — integer from GLOB DAYS
    PFS-11: is_surgical              — binary surgical indicator
    PFS-12: PCTC_IND_encoded         — professional/technical component
    PFS-13: hcpcs_prefix_encoded     — HCPCS code family
    """
    # STATUS CODE encoding (current quarter — not a feature, used to derive lag)
    if "STATUS CODE" in df.columns:
        df["_status_encoded_current"] = (
            df["STATUS CODE"].map(STATUS_CODE_MAP).fillna(99).astype(int)
        )
        # Lag status code — this is the feature
        df["STATUS_CODE_encoded"] = (
            df.groupby("HCPCS")["_status_encoded_current"].shift(1)
        )
        # Did status change last quarter?
        df["_status_lag2"] = df.groupby("HCPCS")["_status_encoded_current"].shift(2)
        df["STATUS_CODE_changed_lag1"] = (
            (df["STATUS_CODE_encoded"] != df["_status_lag2"]).astype(int)
        )
        df["STATUS_CODE_changed_lag1"] = df["STATUS_CODE_changed_lag1"].where(
            df["STATUS_CODE_encoded"].notna() & df["_status_lag2"].notna(), 0
        )
        df = df.drop(columns=["_status_encoded_current", "_status_lag2"])
        print(f"  STATUS_CODE_encoded: {df['STATUS_CODE_encoded'].notna().sum():,} non-null")
    else:
        print("[WARN] STATUS CODE not found.")
        df["STATUS_CODE_encoded"]      = np.nan
        df["STATUS_CODE_changed_lag1"] = 0

    # GLOB DAYS encoding (structural property of code — use current value as feature)
    # GLOB DAYS is a code property that rarely changes, so current value is safe
    # as long as we lag by 1 to avoid using the current-quarter assignment
    if "GLOB DAYS" in df.columns:
        df["_glob_current"] = (
            df["GLOB DAYS"].astype(str).str.strip().map(GLOB_DAYS_MAP).fillna(4).astype(int)
        )
        df["GLOB_DAYS_encoded"] = df.groupby("HCPCS")["_glob_current"].shift(1)
        df["is_surgical"] = (
            df.groupby("HCPCS")["_glob_current"]
              .shift(1)
              .isin([0, 1, 2])
              .astype(int)
        )
        df = df.drop(columns=["_glob_current"])
        print(f"  GLOB_DAYS_encoded: {df['GLOB_DAYS_encoded'].notna().sum():,} non-null")
        print(f"  is_surgical: {df['is_surgical'].sum():,} surgical rows")
    else:
        print("[WARN] GLOB DAYS not found.")
        df["GLOB_DAYS_encoded"] = np.nan
        df["is_surgical"]       = 0

    # PCTC IND encoding (lag-1)
    if "PCTC IND" in df.columns:
        df["_pctc_current"] = df["PCTC IND"].map(PCTC_IND_MAP).fillna(4).astype(int)
        df["PCTC_IND_encoded"] = df.groupby("HCPCS")["_pctc_current"].shift(1)
        df = df.drop(columns=["_pctc_current"])
        print(f"  PCTC_IND_encoded: {df['PCTC_IND_encoded'].notna().sum():,} non-null")
    else:
        print("[WARN] PCTC IND not found.")
        df["PCTC_IND_encoded"] = np.nan

    # HCPCS prefix encoding (code-level, constant — no lag needed)
    df["hcpcs_prefix_encoded"] = df["HCPCS"].apply(_encode_hcpcs_prefix)
    print(f"  hcpcs_prefix_encoded distribution: {df['hcpcs_prefix_encoded'].value_counts().head(5).to_dict()}")

    return df


def add_text_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    PFS-14: proc_category_encoded — procedure category from DESCRIPTION
    PFS-15: description_length    — character length of DESCRIPTION

    Note: PFS has only DESCRIPTION (no EXTENDED_LONGDESC).
    Gene count, specimen type, and algorithm features from CLFS do not apply.
    These are computed per unique HCPCS and merged back.
    """
    if "DESCRIPTION" not in df.columns:
        print("[WARN] DESCRIPTION not found — skipping text features.")
        df["proc_category_encoded"] = PROC_CATEGORY_MAP["other"]
        df["description_length"]    = 0
        return df

    # Compute per unique HCPCS (description doesn't change quarterly)
    code_df = (
        df[["HCPCS", "DESCRIPTION"]]
        .drop_duplicates(subset=["HCPCS"])
        .copy()
    )

    code_df["_cat_str"] = code_df["DESCRIPTION"].apply(_classify_proc_category)
    code_df["proc_category_encoded"] = (
        code_df["_cat_str"].map(PROC_CATEGORY_MAP).fillna(PROC_CATEGORY_MAP["other"]).astype(int)
    )
    code_df["description_length"] = code_df["DESCRIPTION"].fillna("").str.len()

    print(f"\n  proc_category distribution:")
    print(code_df["_cat_str"].value_counts().to_string())
    print(f"\n  description_length: mean={code_df['description_length'].mean():.1f}")

    # Merge back
    df = df.merge(
        code_df[["HCPCS", "proc_category_encoded", "description_length"]],
        on="HCPCS", how="left"
    )
    return df


def add_event_subtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Option A equivalent for PFS: classify change events.

    PFS has three subtypes (vs two in CLFS):
      activation   — prev_rate==0, rate>0, changed_flag==1
      deactivation — prev_rate>0,  rate==0, changed_flag==1
      repricing    — prev_rate>0,  rate>0,  changed_flag==1, rate≠prev_rate

    Unlike CLFS where activations dominated (83%), PFS is
    repricing-dominated (34,179 of 36,672 change events = 93.2%).
    """
    df["event_subtype"]   = "no_change"
    df["repricing_flag"]  = 0
    df["activation_flag"] = 0
    df["deactivation_flag"] = 0

    changed = df["changed_flag"] == 1

    activation_mask   = changed & (df["prev_rate"] == 0) & (df["RATE"] > 0)
    deactivation_mask = changed & (df["prev_rate"] > 0)  & (df["RATE"] == 0)
    repricing_mask    = changed & (df["prev_rate"] > 0)  & (df["RATE"] > 0)

    df.loc[activation_mask,   "event_subtype"] = "activation"
    df.loc[deactivation_mask, "event_subtype"] = "deactivation"
    df.loc[repricing_mask,    "event_subtype"] = "repricing"

    df.loc[repricing_mask,    "repricing_flag"]    = 1
    df.loc[activation_mask,   "activation_flag"]   = 1
    df.loc[deactivation_mask, "deactivation_flag"] = 1

    n_pos   = int(changed.sum())
    n_act   = int(activation_mask.sum())
    n_deact = int(deactivation_mask.sum())
    n_rep   = int(repricing_mask.sum())

    print(f"\n[Event subtypes] {n_pos} total change events:")
    print(f"  Activations   (0→+):  {n_act:5,}  ({100*n_act/n_pos:.1f}%)")
    print(f"  Deactivations (+→0):  {n_deact:5,}  ({100*n_deact/n_pos:.1f}%)")
    print(f"  Repricings    (+→+):  {n_rep:5,}  ({100*n_rep/n_pos:.1f}%)")
    return df


def add_leakage_audit_cols(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reproduce ORIGINAL leaky rolling columns for audit.
    These LEAKY_ columns are NEVER model features.
    """
    for w in [4, 8]:
        df[f"LEAKY_rate_roll_mean_{w}q"] = (
            df.groupby("HCPCS")["RATE"]
              .transform(lambda s: s.rolling(window=w, min_periods=2).mean())
        )
        df[f"LEAKY_change_freq_{w}q"] = (
            df.groupby("HCPCS")["changed_flag"]
              .transform(lambda s: s.rolling(window=w, min_periods=2).mean())
        )
    return df


def run_leakage_audit(df: pd.DataFrame) -> None:
    """Confirm leakage fixes are working by comparing leaky vs corrected."""
    change_rows = df[df["changed_flag"] == 1].copy()
    n = len(change_rows)
    if n == 0:
        print("[Audit] No change rows."); return

    print(f"\n[Leakage Audit] {n:,} change rows:")
    for w in [4, 8]:
        leaky   = f"LEAKY_rate_roll_mean_{w}q"
        correct = f"rate_roll_mean_{w}q_lag1"
        if leaky in change_rows and correct in change_rows:
            diff = (change_rows[leaky] - change_rows[correct]).dropna()
            n_diff = int((diff.abs() > 1e-9).sum())
            print(f"  Window {w}q: {n_diff}/{len(diff)} rows differ — "
                  f"{'✓ fix working' if n_diff > 0 else '⚠ WARNING'}")

    if "quarters_since_last_change" in change_rows.columns:
        new_zero = int((change_rows["quarters_since_last_change"].dropna() == 0).sum())
        n_change = len(change_rows)
        pct = 100 * new_zero / max(n_change, 1)
        # In PFS, qslc=0 is NOT leakage — it means the prior quarter also changed.
        # With 21% change prevalence, consecutive-quarter changes are common.
        # The CLFS check expected 0 because 1.4% prevalence made consecutive
        # changes rare. PFS with annual CF adjustments affecting all codes
        # simultaneously makes consecutive changes the norm.
        print(f"  quarters_since_last_change=0 at change rows: {new_zero:,} ({pct:.1f}%)")
        print(f"    → In PFS this is EXPECTED (consecutive changes from annual CF updates)")
        print(f"    → Not leakage: qslc=0 means prior quarter changed (valid lag-1 info)")


def run_sanity_checks(features: pd.DataFrame) -> None:
    """Quick sanity checks printed to console."""
    print(f"\n[Sanity] event_subtype value counts:")
    print(features["event_subtype"].value_counts().to_string())

    print(f"\n[Sanity] Overall change prevalence: {features['changed_flag'].mean():.4f}")
    print(f"         n_changes: {int(features['changed_flag'].sum()):,}")

    # Direction balance
    change_rows = features[features["changed_flag"] == 1]
    n_inc = int((change_rows["change_abs"] > 0).sum())
    n_dec = int((change_rows["change_abs"] < 0).sum())
    print(f"\n[Sanity] Direction balance (PFS — should be ~50/50):")
    print(f"         Increases: {n_inc:,} ({100*n_inc/len(change_rows):.1f}%)")
    print(f"         Decreases: {n_dec:,} ({100*n_dec/len(change_rows):.1f}%)")
    print(f"         → Direction classification is a REAL problem for PFS")

    # Regime breakdown
    abs_changes = change_rows["change_abs"].abs()
    n_small  = int((abs_changes < 1.0).sum())
    n_medium = int(((abs_changes >= 1.0) & (abs_changes < 5.0)).sum())
    n_large  = int((abs_changes >= 5.0).sum())
    print(f"\n[Sanity] Magnitude regimes:")
    print(f"         Small  (<$1.00):      {n_small:,} ({100*n_small/len(change_rows):.1f}%)")
    print(f"         Medium ($1.00-$5.00): {n_medium:,} ({100*n_medium/len(change_rows):.1f}%)")
    print(f"         Large  (≥$5.00):      {n_large:,} ({100*n_large/len(change_rows):.1f}%)")

    # CONV FACTOR check
    if "CONV_FACTOR_lag1" in features.columns:
        print(f"\n[Sanity] CONV_FACTOR_lag1 unique values: "
              f"{sorted(features['CONV_FACTOR_lag1'].dropna().unique().tolist())}")

    # qslc sanity
    if "quarters_since_last_change" in features.columns:
        frac = float(np.mean(
            (features["changed_flag"] == 1) &
            (features["quarters_since_last_change"] == 0)
        ))
        # NOTE: In PFS, qslc=0 at change rows is EXPECTED and NOT leakage.
        # qslc=0 means the prior quarter (lag-1) also had a change — i.e., consecutive
        # quarter changes. With 21% PFS prevalence, this is common and meaningful.
        # In CLFS (1.4% prevalence) this was rare and a warning was appropriate.
        # Here it indicates high-frequency repricing codes (annual CF adjustment
        # affects the same codes every year).
        print(f"\n[Sanity] P(qslc==0 AND changed_flag==1) = {frac:.6f}")
        print(f"         In PFS this is EXPECTED (consecutive-quarter changes are common)")
        print(f"         qslc=0 means prior quarter also changed — valid historical signal")


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    script_dir  = Path(__file__).resolve().parent
    in_path     = script_dir / INPUT_FILE
    out_path    = script_dir / OUTPUT_FILE
    out_path_nq = script_dir / OUTPUT_FILE_NO_QUARTER

    if not in_path.exists():
        raise FileNotFoundError(f"Input not found: {in_path}")

    # ── [1] Load ──────────────────────────────────────────────────────────────
    print(f"[1] Loading {in_path} ...")
    df = pd.read_csv(in_path)
    print(f"    Raw rows: {len(df):,}   Cols: {len(df.columns)}")

    # ── [2] Validate required columns ─────────────────────────────────────────
    required = ["HCPCS", "YEAR", "QUARTER", RATE_COL_MASTER]
    missing  = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["HCPCS"]   = df["HCPCS"].astype(str)
    df["YEAR"]    = pd.to_numeric(df["YEAR"],    errors="coerce")
    df["QUARTER"] = pd.to_numeric(df["QUARTER"], errors="coerce")
    df["RATE"]    = pd.to_numeric(df[RATE_COL_MASTER], errors="coerce")

    # Drop corrupted rows (control characters in HCPCS)
    n_before = len(df)
    df = df[df["HCPCS"].str.match(r'^[A-Za-z0-9]+$', na=False)].copy()
    n_dropped = n_before - len(df)
    if n_dropped > 0:
        print(f"    Dropped {n_dropped} corrupted HCPCS rows.")

    df = df[df["YEAR"].notna() & df["QUARTER"].notna()].copy()
    df = df[df["HCPCS"].notna()].copy()

    # ── [3] Time index ────────────────────────────────────────────────────────
    df["Q_INDEX"] = quarter_index_from_yq(df)

    # Standardise YEAR_QUARTER format to match CLFS (YYYY_QN)
    df["YEAR_QUARTER"] = (
        df["YEAR"].astype(int).astype(str)
        + "_Q"
        + df["QUARTER"].astype(int).astype(str)
    )

    print(f"    Q_INDEX range: {df['Q_INDEX'].min()} - {df['Q_INDEX'].max()}")
    print(f"    YEAR_QUARTER format: {df['YEAR_QUARTER'].iloc[0]}")

    # ── [4] Sort ──────────────────────────────────────────────────────────────
    df = df.sort_values(["HCPCS", "Q_INDEX"]).reset_index(drop=True)

    # ── [5] Targets ───────────────────────────────────────────────────────────
    df["prev_rate"]  = df.groupby("HCPCS")["RATE"].shift(1)
    df["change_abs"] = df["RATE"] - df["prev_rate"]
    df["change_pct"] = np.where(
        df["prev_rate"].notna() & (df["prev_rate"] != 0),
        df["change_abs"] / df["prev_rate"],
        np.nan,
    )
    df["changed_flag"] = np.where(
        df["change_abs"].notna() & (df["change_abs"] != 0), 1, 0
    ).astype(int)

    # ── [6] Code age ──────────────────────────────────────────────────────────
    df["code_age_quarters"] = (
        df["Q_INDEX"] - df.groupby("HCPCS")["Q_INDEX"].transform("min")
    )

    # ── [7] Event subtypes ────────────────────────────────────────────────────
    print("[7] Adding event subtypes ...")
    df = add_event_subtypes(df)

    # ── [8] Lag features (LEAK-FIX-4) ────────────────────────────────────────
    print("[8] Building lag features ...")
    df = add_lag_features(df)

    # ── [9] Rolling rate features (LEAK-FIX-1 / FIX-2) ───────────────────────
    print("[9] Building rolling rate features ...")
    df = add_rolling_rate_features(df, ROLL_WINDOWS)

    # ── [10] Quarters since change (LEAK-FIX-3) ──────────────────────────────
    print("[10] Building quarters_since_last_change ...")
    df = add_quarters_since_change(df)

    # ── [11] CONV_FACTOR features (LEAK-FIX-5) ────────────────────────────────
    print("\n[11] Building conversion factor features ...")
    df = add_conv_factor_features(df)

    # ── [12] RVU features (LEAK-FIX-6) ───────────────────────────────────────
    print("\n[12] Building RVU features ...")
    df = add_rvu_features(df)

    # ── [13] Structural features (PFS-8 through PFS-13) ──────────────────────
    print("\n[13] Building structural features ...")
    df = add_structural_features(df)

    # ── [14] Text features (PFS-14, PFS-15) ──────────────────────────────────
    print("\n[14] Building text features ...")
    df = add_text_features(df)

    # ── [15] Leakage audit columns ────────────────────────────────────────────
    print("\n[15] Building leaky diagnostic columns (audit only) ...")
    df = add_leakage_audit_cols(df)

    # ── [16] Leakage audit ────────────────────────────────────────────────────
    print("\n[16] Running leakage audit ...")
    run_leakage_audit(df)

    # ── [17] Drop codes with too few quarters ─────────────────────────────────
    code_counts = df.groupby("HCPCS")["Q_INDEX"].count()
    valid_codes = code_counts[code_counts >= MIN_QUARTERS].index
    n_dropped   = df["HCPCS"].nunique() - len(valid_codes)
    if n_dropped > 0:
        print(f"\n[17] Dropping {n_dropped} codes with < {MIN_QUARTERS} quarters.")
    df = df[df["HCPCS"].isin(valid_codes)].copy()

    # ── [18] Drop first-quarter rows (no lag history) ─────────────────────────
    n_before = len(df)
    df       = df[df["RATE_lag1"].notna()].copy()
    print(f"\n[18] Dropped {n_before - len(df):,} rows with no lag history.")

    # ── [19] Define output column sets ───────────────────────────────────────
    id_cols = ["HCPCS", "YEAR", "QUARTER", "YEAR_QUARTER", "Q_INDEX"]

    target_cols = [
        "RATE", "prev_rate", "change_abs", "change_pct", "changed_flag",
        "event_subtype", "repricing_flag", "activation_flag", "deactivation_flag",
    ]

    # Original 12 safe features (same as CLFS)
    original_safe = [
        "YEAR", "QUARTER", "code_age_quarters",
        "RATE_lag1", "changed_flag_lag1", "quarters_since_last_change",
        "rate_roll_mean_4q_lag1", "rate_roll_std_4q_lag1", "change_freq_4q_lag1",
        "rate_roll_mean_8q_lag1", "rate_roll_std_8q_lag1", "change_freq_8q_lag1",
    ]

    # PFS-specific new features
    pfs_new_safe = [
        "CONV_FACTOR_lag1",            # PFS-1
        "CONV_FACTOR_delta_lag1",      # PFS-2
        "CONV_FACTOR_changed_lag1",    # PFS-3
        "WORK_RVU_lag1",               # PFS-4
        "WORK_RVU_roll_mean_4q_lag1",  # PFS-5
        "WORK_RVU_roll_std_4q_lag1",   # PFS-6
        "TOTAL_RVU_lag1",              # PFS-7
        "STATUS_CODE_encoded",         # PFS-8
        "STATUS_CODE_changed_lag1",    # PFS-9
        "GLOB_DAYS_encoded",           # PFS-10
        "is_surgical",                 # PFS-11
        "PCTC_IND_encoded",            # PFS-12
        "hcpcs_prefix_encoded",        # PFS-13
        "proc_category_encoded",       # PFS-14
        "description_length",          # PFS-15
    ]

    safe_feature_cols = original_safe + pfs_new_safe
    safe_feature_cols = [c for c in safe_feature_cols if c in df.columns]

    leaky_cols = [c for c in df.columns if c.startswith("LEAKY_")]

    missing_safe = [c for c in safe_feature_cols if c not in df.columns]
    if missing_safe:
        print(f"\n[WARN] Missing expected features: {missing_safe}")

    print(f"\n[19] Safe model features ({len(safe_feature_cols)}):")
    print(f"     Original CLFS base : {len(original_safe)}")
    print(f"     PFS-specific new   : {len([c for c in pfs_new_safe if c in df.columns])}")
    for c in safe_feature_cols:
        tag = " ← PFS NEW" if c in pfs_new_safe else ""
        print(f"    ✓  {c}{tag}")

    # ── [20] Assemble and save ────────────────────────────────────────────────
    all_output_cols = (
        id_cols
        + [c for c in target_cols if c in df.columns]
        + [c for c in safe_feature_cols if c not in id_cols and c in df.columns]
        + [c for c in ["MOD", "INDICATOR"] if c in df.columns]
        + [c for c in leaky_cols if c in df.columns]
    )
    seen = set()
    all_output_cols = [
        c for c in all_output_cols
        if c in df.columns and not (c in seen or seen.add(c))
    ]

    features = df[all_output_cols].copy()
    features.to_csv(out_path, index=False)
    print(f"\n[20] Saved: {out_path}")

    ablation_cols = [c for c in all_output_cols if c not in ("YEAR", "QUARTER")]
    df[ablation_cols].to_csv(out_path_nq, index=False)
    print(f"     Saved: {out_path_nq}")

    # ── [21] Sanity checks ────────────────────────────────────────────────────
    print("\n[21] Running sanity checks ...")
    run_sanity_checks(features)

    # ── [22] Correlation check of new features with |change_abs| ─────────────
    print("\n[22] Spearman correlation of new features with |change_abs| (change rows):")
    from scipy import stats as _stats
    change_mask = (features["changed_flag"] == 1) & (features["change_abs"].notna())
    if change_mask.sum() > 10:
        y_abs = features.loc[change_mask, "change_abs"].abs().to_numpy()
        for feat in pfs_new_safe:
            if feat not in features.columns:
                continue
            x = features.loc[change_mask, feat].to_numpy()
            if np.std(x[~np.isnan(x)]) > 0:
                mask_valid = ~np.isnan(x)
                if mask_valid.sum() > 10:
                    r, p = _stats.spearmanr(x[mask_valid], y_abs[mask_valid])
                    print(f"    {feat:35s}: r={r:+.3f}  p={p:.4f}")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print("✅  PFS Feature Engineering complete.")
    print(f"    Input              : {in_path}")
    print(f"    Primary output     : {out_path}")
    print(f"    Ablation output    : {out_path_nq}")
    print(f"    Rows               : {len(features):,}")
    print(f"    Total cols         : {len(features.columns)}")
    print(f"    Original features  : {len(original_safe)}")
    print(f"    PFS-specific new   : {len([c for c in pfs_new_safe if c in df.columns])}")
    print(f"    Total safe features: {len(safe_feature_cols)}")
    print(f"    Prevalence         : {features['changed_flag'].mean():.4f} "
          f"({int(features['changed_flag'].sum()):,} positives)")
    print(f"\n    Regime thresholds:")
    print(f"      Small  < ${REGIME_SMALL_MAX:.2f}")
    print(f"      Medium ${REGIME_SMALL_MAX:.2f} – ${REGIME_LARGE_MIN:.2f}")
    print(f"      Large  ≥ ${REGIME_LARGE_MIN:.2f}")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()