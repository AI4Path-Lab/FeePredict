# ============================================================
# Script A (NO-LEAK): Feature Engineering for CLFS Quarterly Modeling
# Input : clfs_master_long.csv
# Output: clfs_features.csv
#
# What it builds (per HCPCS per quarter):
# - prev_rate, change_abs, change_pct, changed_flag
# - changed_flag_lag1 (safe history-only label proxy)
# - quarters_since_change (history-only; based on changes through t-1)
# - rolling volatility (std) + rolling mean of RATE, lagged by 1 quarter
# - rolling change frequency, computed from changed_flag_lag1 (history-only)
# - code_age_quarters
# - keeps MOD and INDICATOR (categorical descriptors; not numeric)
#
# Key rule:
#   Any feature intended to predict changed_flag at time t must be computable
#   using information available through time t-1.
#
# Run:
#   python3 script_A_feature_engineering.py
# ============================================================

import pandas as pd
import numpy as np
from pathlib import Path

# --------- CONFIG ---------
INPUT_FILE = "clfs_master_long.csv"
OUTPUT_FILE = "clfs_features.csv"

ROLL_WINDOWS = [4, 8]        # rolling windows in quarters
DROP_MISSING_RATE = True     # recommended True
MIN_PERIODS = 2              # rolling min periods
# --------------------------


def quarter_index(year: pd.Series, quarter: pd.Series) -> pd.Series:
    """Convert (YEAR, QUARTER) -> integer quarter index for easy differences."""
    return year.astype(int) * 4 + (quarter.astype(int) - 1)


def add_time_since_change_history_only(group: pd.DataFrame) -> pd.DataFrame:
    """
    History-only quarters_since_change computed using changes up to t-1.

    Implementation:
      - changed_flag_lag1 indicates whether the PRIOR quarter changed
      - last_change_qindex is the most recent Q_INDEX where changed_flag_lag1 == 1 (ffill)
      - quarters_since_change = current Q_INDEX - last_change_qindex

    Notes:
      - On a change quarter t, this feature does NOT become 0 because it cannot "see" changed_flag at t.
      - It updates starting at t+1, which is correct for prediction at t.
    """
    group = group.sort_values("Q_INDEX").copy()

    last_change_qindex = group["Q_INDEX"].where(group["changed_flag_lag1"] == 1).ffill()
    qsc = group["Q_INDEX"] - last_change_qindex

    # If never had a prior change, keep NaN (model can fillna later)
    qsc[last_change_qindex.isna()] = np.nan

    group["quarters_since_change"] = qsc
    return group


def main():
    script_dir = Path(__file__).resolve().parent
    in_path = script_dir / INPUT_FILE
    out_path = script_dir / OUTPUT_FILE

    if not in_path.exists():
        raise FileNotFoundError(f"Could not find input file: {in_path}")

    df = pd.read_csv(in_path)

    # ---- Basic column checks ----
    required = ["HCPCS", "YEAR", "QUARTER", "RATE"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {INPUT_FILE}: {missing}")

    # Ensure numeric types
    df["YEAR"] = pd.to_numeric(df["YEAR"], errors="coerce")
    df["QUARTER"] = pd.to_numeric(df["QUARTER"], errors="coerce")
    df["RATE"] = pd.to_numeric(df["RATE"], errors="coerce")

    # Drop rows with missing code/time
    df = df[df["HCPCS"].notna()].copy()
    df = df[df["YEAR"].notna() & df["QUARTER"].notna()].copy()

    # Drop missing rate (recommended)
    if DROP_MISSING_RATE:
        df = df[df["RATE"].notna()].copy()

    # Add quarter index
    df["Q_INDEX"] = quarter_index(df["YEAR"], df["QUARTER"])

    # Create YEAR_QUARTER if missing
    if "YEAR_QUARTER" not in df.columns:
        df["YEAR_QUARTER"] = (
            df["YEAR"].astype(int).astype(str)
            + "_Q"
            + df["QUARTER"].astype(int).astype(str)
        )

    # Ensure MOD and INDICATOR exist (keep as categorical descriptors)
    for col in ["MOD", "INDICATOR"]:
        if col not in df.columns:
            df[col] = pd.NA

    # ---- Sort for correct lagging ----
    df = df.sort_values(["HCPCS", "Q_INDEX"]).reset_index(drop=True)

    # ----------------------------
    # Target + lagged base features
    # ----------------------------
    df["prev_rate"] = df.groupby("HCPCS")["RATE"].shift(1)
    df["change_abs"] = df["RATE"] - df["prev_rate"]
    df["change_pct"] = np.where(
        df["prev_rate"].notna() & (df["prev_rate"] != 0),
        df["change_abs"] / df["prev_rate"],
        np.nan,
    )

    # Label: did RATE change from t-1 to t?
    df["changed_flag"] = np.where(
        df["change_abs"].notna() & (df["change_abs"] != 0),
        1,
        0,
    ).astype(int)

    # Safe history-only proxy: whether a change occurred in prior quarter (available at time t)
    df["changed_flag_lag1"] = (
        df.groupby("HCPCS")["changed_flag"].shift(1).fillna(0).astype(int)
    )

    # Code age in quarters (safe)
    df["first_q_index"] = df.groupby("HCPCS")["Q_INDEX"].transform("min")
    df["code_age_quarters"] = df["Q_INDEX"] - df["first_q_index"]

    # ----------------------------
    # Rolling stats (NO-LEAK)
    # ----------------------------
    # Compute rolling mean/std on RATE, then lag by 1 quarter.
    # This prevents using RATE_t (post-change) to predict change at time t.
    for w in ROLL_WINDOWS:
        roll_mean = df.groupby("HCPCS")["RATE"].transform(
            lambda s: s.rolling(window=w, min_periods=MIN_PERIODS).mean()
        )
        roll_std = df.groupby("HCPCS")["RATE"].transform(
            lambda s: s.rolling(window=w, min_periods=MIN_PERIODS).std()
        )

        df[f"rate_roll_mean_{w}q"] = roll_mean
        df[f"rate_roll_std_{w}q"] = roll_std

        df[f"rate_roll_mean_{w}q_lag1"] = df.groupby("HCPCS")[f"rate_roll_mean_{w}q"].shift(1)
        df[f"rate_roll_std_{w}q_lag1"] = df.groupby("HCPCS")[f"rate_roll_std_{w}q"].shift(1)

        # Rolling change frequency must be based on changed_flag_lag1 (history-only)
        df[f"change_freq_{w}q"] = df.groupby("HCPCS")["changed_flag_lag1"].transform(
            lambda s: s.rolling(window=w, min_periods=MIN_PERIODS).mean()
        )

    # ----------------------------
    # Quarters since last change (NO-LEAK)
    # ----------------------------
    df = df.groupby("HCPCS", group_keys=False).apply(add_time_since_change_history_only)

    # Cleanup helper col
    df = df.drop(columns=["first_q_index"])

    # ----------------------------
    # Final output columns
    # ----------------------------
    keep_cols = [
        "HCPCS", "YEAR", "QUARTER", "YEAR_QUARTER", "Q_INDEX",
        "RATE", "prev_rate", "change_abs", "change_pct", "changed_flag",
        "changed_flag_lag1",
        "quarters_since_change", "code_age_quarters",
        "INDICATOR", "MOD",
    ]

    for w in ROLL_WINDOWS:
        keep_cols += [
            f"rate_roll_mean_{w}q", f"rate_roll_std_{w}q",
            f"rate_roll_mean_{w}q_lag1", f"rate_roll_std_{w}q_lag1",
            f"change_freq_{w}q",
        ]

    keep_cols = [c for c in keep_cols if c in df.columns]
    features = df[keep_cols].copy()

    # Save
    features.to_csv(out_path, index=False)

    print("✅ Script A (NO-LEAK) complete.")
    print("Input :", in_path)
    print("Output:", out_path)
    print("Rows  :", len(features))
    print("Cols  :", len(features.columns))

    # Quick leakage sanity checks (prints only)
    # 1) quarters_since_change should NOT be identically 0 on change quarters
    tmp = features.dropna(subset=["quarters_since_change"]).copy()
    if len(tmp) > 0:
        frac_zero_on_change = float(np.mean((tmp["changed_flag"] == 1) & (tmp["quarters_since_change"] == 0)))
        print("\nSanity check: P(quarters_since_change==0 AND changed_flag==1) =", round(frac_zero_on_change, 6))
        print("  (Should be ~0 after no-leak fix)")

    # 2) change_freq should not jump *because* changed_flag at t is included (we use lag1)
    print("\nPreview:")
    print(features.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
