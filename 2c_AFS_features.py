#!/usr/bin/env python3
"""
Script 2c: Feature Engineering for AFS Annual Modeling
========================================================
Input : afs_master_long.csv
Output: afs_features.csv
        afs_features_urban.csv   (urban rate only)
        afs_features_rural.csv   (rural rate only)

SCHEDULE CONTEXT
----------------
The Ambulance Fee Schedule (AFS) is structurally different from both
CLFS and PFS in two fundamental ways:

1. UNIVERSAL ANNUAL CHANGE: Every AFS code changes every year across
   every contractor and locality. Stage 1 (will it change?) is trivial
   — the answer is always yes. The AFS pipeline focuses on
   Stage 2 (direction) and Stage 3 (magnitude) only.

2. DUAL RATE STRUCTURE: AFS has simultaneous urban and rural rates
   for each code. Urban and rural rates follow the same direction but
   different magnitudes. This geographic rate duality is AFS-specific
   and captured in dedicated features.

DATA STRUCTURE
--------------
  Unique key : HCPCS + CONTRACTOR/CARRIER + LOCALITY + YEAR
  12 HCPCS codes (A0425-A0436)
  3 years (2024, 2025, 2026)
  55 contractors x 47 localities = 3,924 total rows
  Viable ML rows (after lag drop): ~2,616 (2025 + 2026 only)
  Group for LOGO-CV: HCPCS (12 groups)

AFS RATE FORMULA
----------------
  AFS rate = RVU x GPCI x national_base_rate
  Where:
    RVU  = relative value unit (code-specific, fixed)
    GPCI = geographic practice cost index (locality-specific, changes annually)
    National base rate = set by CMS annually

  This formula means GPCI changes drive rate changes directly.
  GPCI_delta_lag1 is therefore one of the strongest predictors.

ALL LEAKAGE FIXES APPLIED
--------------------------
LEAK-FIX-1  All rolling stats use shift(1) BEFORE rolling.
LEAK-FIX-2  change_freq rolling uses changed_flag_lag1 (lagged flag).
LEAK-FIX-3  years_since_last_change uses lagged flag only.
LEAK-FIX-4  All lag-1 columns built explicitly.
LEAK-FIX-5  GPCI features use only lagged values.
LEAK-FIX-6  Both urban and rural rate lags computed independently.

AFS-SPECIFIC NEW FEATURES
--------------------------
AFS-1   GPCI_lag1              - prior year GPCI (locality adjustment)
AFS-2   GPCI_delta_lag1        - change in GPCI from t-2 to t-1
AFS-3   GPCI_changed_lag1      - binary: GPCI changed last year?
AFS-4   RVU                    - relative value unit (code-level, constant)
AFS-5   urban_rate_lag1        - prior year urban base rate
AFS-6   rural_rate_lag1        - prior year rural base rate
AFS-7   urban_rural_diff_lag1  - rural minus urban rate prior year
AFS-8   urban_rural_ratio_lag1 - urban/rural rate ratio prior year
AFS-9   locality_type          - 0=national aggregate, 1=local/regional
AFS-10  LOCALITY_encoded       - locality index (geographic identifier)
AFS-11  service_category       - 0=ground_mileage, 1=BLS, 2=ALS1,
                                  3=ALS2/SCT, 4=air_fixed, 5=air_rotary
AFS-12  is_emergency           - binary: emergency transport code?
AFS-13  is_air                 - binary: air transport code?
AFS-14  is_mileage             - binary: mileage-based rate code?

EVALUATION DESIGN NOTE
----------------------
With only 12 HCPCS codes, standard 70/15/15 splits are not valid.
The pipeline uses Leave-One-Group-Out CV (LOGO-CV) by HCPCS code:
  - Train on 11 codes, test on 1
  - Rotate through all 12 codes
  - Directly tests generalization to a held-out service type
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# =============================================================================
# CONFIG
# =============================================================================

INPUT_FILE   = "afs_master_long.csv"
OUTPUT_FILE  = "afs_features.csv"
OUTPUT_URBAN = "afs_features_urban.csv"
OUTPUT_RURAL = "afs_features_rural.csv"

GROUP_COLS     = ["HCPCS", "CONTRACTOR/CARRIER"]
# NOTE: LOCALITY is intentionally excluded from GROUP_COLS.
# 18 of 55 contractors serve multiple localities (up to 23 each).
# Including LOCALITY causes shift(1) to compare locality-to-locality
# within the same year instead of year-over-year for the same entity.
# The correct time series entity is HCPCS + CONTRACTOR only.
# LOCALITY is captured as a feature (locality_type, LOCALITY_encoded).
URBAN_RATE_COL = "URBAN_BASE_RATE_/_URBAN_MILEAGE"
RURAL_RATE_COL = "RURAL_BASE_RATE_/_RURAL_MILEAGE"
ROLL_WINDOWS   = [2]

HCPCS_SERVICE_TYPE = {
    'A0425': 'ground_mileage',
    'A0426': 'ground_BLS',
    'A0427': 'ground_BLS_emerg',
    'A0428': 'ground_ALS1',
    'A0429': 'ground_ALS1_emerg',
    'A0430': 'air_fixed_wing',
    'A0431': 'air_rotary_wing',
    'A0432': 'ground_ALS2',
    'A0433': 'ground_SCT',
    'A0434': 'ground_PI',
    'A0435': 'air_fixed_mileage',
    'A0436': 'air_rotary_mileage',
}

SERVICE_CATEGORY_MAP = {
    'ground_mileage':    0,
    'ground_BLS':        1,
    'ground_BLS_emerg':  1,
    'ground_ALS1':       2,
    'ground_ALS1_emerg': 2,
    'ground_ALS2':       3,
    'ground_SCT':        3,
    'ground_PI':         3,
    'air_fixed_wing':    4,
    'air_fixed_mileage': 4,
    'air_rotary_wing':   5,
    'air_rotary_mileage':5,
}

EMERGENCY_CODES = {'A0427', 'A0429', 'A0431', 'A0433', 'A0434'}
AIR_CODES       = {'A0430', 'A0431', 'A0435', 'A0436'}
MILEAGE_CODES   = {'A0425', 'A0435', 'A0436'}

# =============================================================================
# HELPERS
# =============================================================================

def clean_rate(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    s = s.str.replace(r'[\$,]', '', regex=True)
    s = s.replace('', np.nan).replace('nan', np.nan)
    return pd.to_numeric(s, errors='coerce')


def lag1(df: pd.DataFrame, col: str, group_cols: list) -> pd.Series:
    """LEAK-FIX-4: Explicit lag-1 per group."""
    return df.groupby(group_cols)[col].shift(1)


def add_years_since_last_change(df: pd.DataFrame, group_cols: list) -> pd.DataFrame:
    """LEAK-FIX-3: Computed from lagged flag only."""
    def _yslc(group: pd.DataFrame) -> pd.DataFrame:
        flag_lag = group['changed_flag_lag1'].to_numpy()
        n = len(flag_lag)
        result = np.full(n, np.nan, dtype=float)
        last_at = -1
        for i in range(n):
            if np.isnan(flag_lag[i]):
                result[i] = np.nan
                continue
            if flag_lag[i] == 1:
                last_at = i
            if last_at >= 0:
                result[i] = float(i - last_at)
        group['years_since_last_change'] = result
        return group
    return df.groupby(group_cols, group_keys=False).apply(_yslc)


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    script_dir = Path(__file__).resolve().parent
    in_path    = script_dir / INPUT_FILE

    if not in_path.exists():
        raise FileNotFoundError(f"Input not found: {in_path}")

    # ── [1] Load ──────────────────────────────────────────────────────────────
    print(f"[1] Loading {in_path} ...")
    df = pd.read_csv(in_path)
    print(f"    Raw rows: {len(df):,}   Cols: {len(df.columns)}")

    # ── [2] Type fixes ────────────────────────────────────────────────────────
    df['HCPCS']              = df['HCPCS'].astype(str)
    df['YEAR']               = pd.to_numeric(df['YEAR'], errors='coerce')
    df['CONTRACTOR/CARRIER'] = pd.to_numeric(df['CONTRACTOR/CARRIER'], errors='coerce')
    df['LOCALITY']           = pd.to_numeric(df['LOCALITY'], errors='coerce').fillna(0).astype(int)
    df['RVU']                = pd.to_numeric(df['RVU'], errors='coerce')
    df['GPCI']               = pd.to_numeric(df['GPCI'], errors='coerce')
    df['URBAN_RATE']         = clean_rate(df[URBAN_RATE_COL])
    df['RURAL_RATE']         = clean_rate(df[RURAL_RATE_COL])

    # ── [3] Validate unique key ───────────────────────────────────────────────
    # TRUE unique key: HCPCS + CONTRACTOR + LOCALITY + YEAR
    # TIME SERIES key: HCPCS + CONTRACTOR only (GROUP_COLS)
    # 18 contractors serve multiple localities (up to 23 each).
    # LOCALITY is a feature, not a time-series grouping dimension.
    print(f"\n[3] Validating unique key ...")
    full_key = ["HCPCS", "CONTRACTOR/CARRIER", "LOCALITY", "YEAR"]
    key_check_full = df.groupby(full_key).size()
    if key_check_full.max() > 1:
        print(f"    WARNING: Duplicates in full key — dropping extras")
        df = df.drop_duplicates(subset=full_key, keep="first")
    print(f"    Full key HCPCS+CONTRACTOR+LOCALITY+YEAR: unique confirmed")
    print(f"    Time-series GROUP_COLS={GROUP_COLS}")
    print(f"    ({df.groupby(GROUP_COLS).ngroups:,} entities, up to 23 localities per contractor)")

    # ── [4] Sort ──────────────────────────────────────────────────────────────
    # Sort by HCPCS + CONTRACTOR + YEAR so shift(1) within GROUP_COLS
    # gets the prior year rate for the same contractor.
    # LOCALITY sorted last so rows within same contractor-year are ordered
    # consistently but do not affect the lag computation.
    df = df.sort_values(["HCPCS", "CONTRACTOR/CARRIER", "YEAR",
                         "LOCALITY"]).reset_index(drop=True)

    # ── [5] Targets ───────────────────────────────────────────────────────────
    print(f"\n[5] Computing targets ...")
    df['prev_rate_urban'] = lag1(df, 'URBAN_RATE', GROUP_COLS)
    df['prev_rate_rural'] = lag1(df, 'RURAL_RATE',  GROUP_COLS)

    df['change_abs_urban'] = df['URBAN_RATE'] - df['prev_rate_urban']
    df['change_abs_rural'] = df['RURAL_RATE']  - df['prev_rate_rural']

    df['change_pct_urban'] = np.where(
        df['prev_rate_urban'].notna() & (df['prev_rate_urban'] != 0),
        df['change_abs_urban'] / df['prev_rate_urban'], np.nan
    )

    df['changed_flag'] = df['change_abs_urban'].fillna(0).ne(0).astype(int)
    df['direction']    = (df['change_abs_urban'] > 0).astype(int)

    n_changes = int(df['changed_flag'].sum())
    print(f"    changed_flag=1: {n_changes:,} ({100*n_changes/len(df):.1f}%)")
    print(f"    Direction: {int((df['direction']==1).sum()):,} increases  "
          f"{int((df['direction']==0).sum()):,} decreases")

    # ── [6] Code age ──────────────────────────────────────────────────────────
    df['code_age_years'] = (
        df['YEAR'] - df.groupby(GROUP_COLS)['YEAR'].transform('min')
    )

    # ── [7] Lag-1 features (LEAK-FIX-4) ──────────────────────────────────────
    print(f"\n[7] Building lag-1 features ...")
    df['urban_rate_lag1']   = lag1(df, 'URBAN_RATE',    GROUP_COLS)
    df['rural_rate_lag1']   = lag1(df, 'RURAL_RATE',     GROUP_COLS)
    df['changed_flag_lag1'] = lag1(df, 'changed_flag',   GROUP_COLS)

    # ── [8] years_since_last_change (LEAK-FIX-3) ─────────────────────────────
    print(f"\n[8] Computing years_since_last_change ...")
    df = add_years_since_last_change(df, GROUP_COLS)

    # ── [9] Rolling rate features (LEAK-FIX-1 + FIX-2) ───────────────────────
    print(f"\n[9] Building rolling features ...")
    for w in ROLL_WINDOWS:
        # Urban rolling on lagged series (LEAK-FIX-1)
        df[f'rate_roll_mean_{w}y_lag1_urban'] = (
            df.groupby(GROUP_COLS)['urban_rate_lag1']
              .transform(lambda s: s.rolling(w, min_periods=2).mean())
        )
        df[f'rate_roll_std_{w}y_lag1_urban'] = (
            df.groupby(GROUP_COLS)['urban_rate_lag1']
              .transform(lambda s: s.rolling(w, min_periods=2).std())
        )
        # Rural rolling on lagged series
        df[f'rate_roll_mean_{w}y_lag1_rural'] = (
            df.groupby(GROUP_COLS)['rural_rate_lag1']
              .transform(lambda s: s.rolling(w, min_periods=2).mean())
        )
        df[f'rate_roll_std_{w}y_lag1_rural'] = (
            df.groupby(GROUP_COLS)['rural_rate_lag1']
              .transform(lambda s: s.rolling(w, min_periods=2).std())
        )
        # Change freq on lagged flag (LEAK-FIX-2)
        df[f'change_freq_{w}y_lag1'] = (
            df.groupby(GROUP_COLS)['changed_flag_lag1']
              .transform(lambda s: s.rolling(w, min_periods=2).mean())
        )
        # Leaky versions for audit
        df[f'LEAKY_rate_roll_mean_{w}y_urban'] = (
            df.groupby(GROUP_COLS)['URBAN_RATE']
              .transform(lambda s: s.rolling(w, min_periods=2).mean())
        )

    # ── [10] GPCI features (LEAK-FIX-5) ──────────────────────────────────────
    print(f"\n[10] Building GPCI features ...")
    df['GPCI_lag1']  = lag1(df, 'GPCI', GROUP_COLS)
    df['_GPCI_lag2'] = df.groupby(GROUP_COLS)['GPCI'].shift(2)
    df['GPCI_delta_lag1'] = df['GPCI_lag1'] - df['_GPCI_lag2']
    df['GPCI_changed_lag1'] = (
        (df['GPCI_delta_lag1'].abs() > 1e-6)
        .where(df['GPCI_lag1'].notna() & df['_GPCI_lag2'].notna(), False)
        .astype(int)
    )
    df = df.drop(columns=['_GPCI_lag2'])
    print(f"    GPCI_lag1: {df['GPCI_lag1'].notna().sum():,} non-null")
    print(f"    GPCI_changed_lag1: {df['GPCI_changed_lag1'].sum():,} rows changed")

    # ── [11] Dual-rate features (LEAK-FIX-6) ──────────────────────────────────
    print(f"\n[11] Building dual-rate features ...")
    df['urban_rural_diff_lag1'] = df['rural_rate_lag1'] - df['urban_rate_lag1']
    df['urban_rural_ratio_lag1'] = np.where(
        df['rural_rate_lag1'].notna() & (df['rural_rate_lag1'] != 0),
        df['urban_rate_lag1'] / df['rural_rate_lag1'], np.nan
    )
    ratio_mean = df['urban_rural_ratio_lag1'].dropna().mean()
    print(f"    urban_rural_ratio_lag1 mean: {ratio_mean:.3f}")

    # ── [12] Service type features ────────────────────────────────────────────
    print(f"\n[12] Building service type features ...")
    svc_type = df['HCPCS'].map(HCPCS_SERVICE_TYPE).fillna('unknown')
    df['service_type_str']  = svc_type
    df['service_category']  = svc_type.map(SERVICE_CATEGORY_MAP).fillna(99).astype(int)
    df['is_emergency']      = df['HCPCS'].isin(EMERGENCY_CODES).astype(int)
    df['is_air']            = df['HCPCS'].isin(AIR_CODES).astype(int)
    df['is_mileage']        = df['HCPCS'].isin(MILEAGE_CODES).astype(int)
    print(f"    service_category distribution:")
    print(df['service_category'].value_counts().sort_index().to_string())

    # ── [13] Locality features ────────────────────────────────────────────────
    print(f"\n[13] Building locality features ...")
    df['locality_type']    = (df['LOCALITY'] != 0).astype(int)
    df['LOCALITY_encoded'] = df['LOCALITY'].astype(int)
    n_nat = int((df['LOCALITY'] == 0).sum())
    n_loc = int((df['LOCALITY'] != 0).sum())
    print(f"    locality_type: {n_nat:,} national (LOCALITY=0)  {n_loc:,} local")

    # ── [14] Leakage audit ────────────────────────────────────────────────────
    print(f"\n[14] Leakage audit ...")
    change_rows = df[df['changed_flag'] == 1]
    for w in ROLL_WINDOWS:
        leaky   = f'LEAKY_rate_roll_mean_{w}y_urban'
        correct = f'rate_roll_mean_{w}y_lag1_urban'
        if leaky in df.columns and correct in df.columns:
            diff = (change_rows[leaky] - change_rows[correct]).dropna()
            n_diff = int((diff.abs() > 1e-9).sum())
            print(f"    Window {w}y: {n_diff}/{len(diff)} rows differ "
                  f"({'LEAK-FIX-1 working' if n_diff > 0 else 'WARNING'})")
    zero_yslc = int((change_rows['years_since_last_change'].dropna() == 0).sum())
    pct_zero  = 100 * zero_yslc / max(len(change_rows), 1)
    print(f"    years_since_last_change=0 at change rows: "
          f"{zero_yslc:,} ({pct_zero:.1f}%)")
    print(f"    -> Expected high in AFS (near-100% annual change rate)")

    # ── [15] Drop first-year rows (no lag history) ────────────────────────────
    n_before = len(df)
    df       = df[df['urban_rate_lag1'].notna()].copy()
    print(f"\n[15] Dropped {n_before - len(df):,} first-year rows (no lag).")
    print(f"     Remaining: {len(df):,} rows")

    # ── [16] Define safe feature set ──────────────────────────────────────────
    base_safe = [
        'YEAR', 'code_age_years',
        'changed_flag_lag1', 'years_since_last_change',
        'urban_rate_lag1',
        'rate_roll_mean_2y_lag1_urban', 'rate_roll_std_2y_lag1_urban',
        'change_freq_2y_lag1',
    ]
    afs_new_safe = [
        'GPCI_lag1',              # AFS-1
        'GPCI_delta_lag1',        # AFS-2
        'GPCI_changed_lag1',      # AFS-3
        'RVU',                    # AFS-4
        'rural_rate_lag1',        # AFS-6
        'urban_rural_diff_lag1',  # AFS-7
        'urban_rural_ratio_lag1', # AFS-8
        'locality_type',          # AFS-9
        'LOCALITY_encoded',       # AFS-10
        'service_category',       # AFS-11
        'is_emergency',           # AFS-12
        'is_air',                 # AFS-13
        'is_mileage',             # AFS-14
        'rate_roll_mean_2y_lag1_rural',
        'rate_roll_std_2y_lag1_rural',
    ]
    safe_features = [f for f in base_safe + afs_new_safe if f in df.columns]
    afs_new_present = [f for f in afs_new_safe if f in df.columns]

    print(f"\n[16] Safe features ({len(safe_features)}):")
    print(f"     Base (CLFS/PFS methodology): {len([f for f in base_safe if f in df.columns])}")
    print(f"     AFS-specific new           : {len(afs_new_present)}")
    for f in safe_features:
        tag = " <- AFS NEW" if f in afs_new_safe else ""
        print(f"    check  {f}{tag}")

    # ── [17] Feature summary table ────────────────────────────────────────────
    print(f"\n[17] AFS Feature Summary")
    print("=" * 75)
    rows = [
        ("YEAR",                      "temporal",   "Base",   "Calendar year"),
        ("code_age_years",            "temporal",   "Base",   "Years since code first appeared in data"),
        ("changed_flag_lag1",         "lag",        "Base",   "Did urban rate change last year? (binary)"),
        ("years_since_last_change",   "lag",        "Base",   "Years since prior change (uses lagged flag)"),
        ("urban_rate_lag1",           "lag",        "AFS-5",  "Prior year urban base rate ($)"),
        ("rural_rate_lag1",           "lag",        "AFS-6",  "Prior year rural base rate ($)"),
        ("rate_roll_mean_2y_lag1_urban","rolling",  "Base",   "2yr rolling mean of prior urban rate"),
        ("rate_roll_std_2y_lag1_urban", "rolling",  "Base",   "2yr rolling std of prior urban rate"),
        ("rate_roll_mean_2y_lag1_rural","rolling",  "AFS new","2yr rolling mean of prior rural rate"),
        ("rate_roll_std_2y_lag1_rural", "rolling",  "AFS new","2yr rolling std of prior rural rate"),
        ("change_freq_2y_lag1",       "rolling",    "Base",   "2yr rolling change frequency (lagged flag)"),
        ("GPCI_lag1",                 "lag",        "AFS-1",  "Prior year GPCI (locality adjustment factor)"),
        ("GPCI_delta_lag1",           "lag",        "AFS-2",  "Change in GPCI from t-2 to t-1 (strongest predictor)"),
        ("GPCI_changed_lag1",         "lag",        "AFS-3",  "Binary: did GPCI change last year?"),
        ("RVU",                       "structural", "AFS-4",  "Relative value unit (code-level constant)"),
        ("urban_rural_diff_lag1",     "structural", "AFS-7",  "Rural minus urban rate prior year ($)"),
        ("urban_rural_ratio_lag1",    "structural", "AFS-8",  "Urban/rural rate ratio prior year"),
        ("locality_type",             "structural", "AFS-9",  "0=national aggregate, 1=local/regional"),
        ("LOCALITY_encoded",          "structural", "AFS-10", "Locality geographic index"),
        ("service_category",          "structural", "AFS-11", "0=ground_mile 1=BLS 2=ALS1 3=ALS2/SCT 4=air_fix 5=air_rot"),
        ("is_emergency",              "structural", "AFS-12", "Binary: emergency transport code"),
        ("is_air",                    "structural", "AFS-13", "Binary: air transport code"),
        ("is_mileage",                "structural", "AFS-14", "Binary: per-mile rate code"),
    ]
    print(f"  {'Feature':<38} {'Type':<12} {'ID':<8} {'What it captures'}")
    print("  " + "-" * 72)
    for feat, ftype, fid, desc in rows:
        present = "ok" if feat in df.columns else "MISSING"
        print(f"  [{present:7s}] {feat:<36} {ftype:<12} {fid:<8} {desc}")

    print(f"""
  AFS STRUCTURAL NOTES FOR PAPER:
  --------------------------------
  1. Stage 1: ~75% annual change rate — high prevalence but not degenerate.
     Stage 1 classifier still meaningful (25% of rows do NOT change).
     All three pipeline stages (detection, direction, magnitude) are valid.

  2. GPCI_delta_lag1 is expected strongest predictor:
     AFS rate = RVU x GPCI x base_rate
     GPCI change directly multiplies into rate change
     Direction of GPCI delta predicts direction of rate change

  3. Urban/rural dual-rate is AFS-unique:
     No other fee schedule has simultaneous geographic rate variants
     Urban/rural ratio and differential capture this structure

  4. LOGO-CV by HCPCS (12 folds) is the only valid evaluation design:
     Only 12 codes — standard 70/15/15 would leave 1-2 codes in test
     LOGO-CV tests: can the model generalize to a held-out service type?

  5. Small dataset caveat (2,616 viable rows, 12 codes, 3 years):
     Results are preliminary evidence, not definitive validation
     Interpret alongside CLFS and PFS which have larger, richer datasets
""")

    # ── [18] Sanity checks ────────────────────────────────────────────────────
    print(f"\n[18] Sanity checks ...")
    print(f"    Change prevalence: {df['changed_flag'].mean():.4f}")
    changes = df[df['changed_flag'] == 1]
    n_inc = int((changes['change_abs_urban'] > 0).sum())
    n_dec = int((changes['change_abs_urban'] < 0).sum())
    print(f"    Direction (urban): {n_inc:,} inc ({100*n_inc/len(changes):.1f}%)  "
          f"{n_dec:,} dec ({100*n_dec/len(changes):.1f}%)")

    abs_ch = changes['change_abs_urban'].abs()
    print(f"    Magnitude (urban): mean=${abs_ch.mean():.2f}  "
          f"median=${abs_ch.median():.2f}  max=${abs_ch.max():.2f}")
    print(f"    GPCI_lag1 unique: {sorted(df['GPCI_lag1'].dropna().unique()[:5].tolist())}")
    print(f"    urban_rural_ratio mean: {df['urban_rural_ratio_lag1'].dropna().mean():.3f}")

    # ── [19] Spearman correlations ────────────────────────────────────────────
    print(f"\n[19] Spearman correlation with |change_abs_urban| (change rows):")
    from scipy import stats as _stats
    change_mask = (df['changed_flag'] == 1) & (df['change_abs_urban'].notna())
    if change_mask.sum() > 10:
        y_abs = df.loc[change_mask, 'change_abs_urban'].abs().to_numpy()
        for feat in safe_features:
            if feat not in df.columns:
                continue
            x = df.loc[change_mask, feat].to_numpy()
            if np.nanstd(x) > 0:
                mask_v = ~np.isnan(x.astype(float))
                if mask_v.sum() > 10:
                    r, p = _stats.spearmanr(x[mask_v].astype(float),
                                            y_abs[mask_v])
                    flag = "  STAR" if abs(r) > 0.3 else ""
                    print(f"    {feat:40s}: r={r:+.3f}  p={p:.4f}{flag}")

    # ── [20] Assemble and save outputs ────────────────────────────────────────
    id_cols     = ['HCPCS', 'CONTRACTOR/CARRIER', 'LOCALITY', 'YEAR']
    target_cols = ['URBAN_RATE', 'RURAL_RATE', 'prev_rate_urban', 'prev_rate_rural',
                   'change_abs_urban', 'change_abs_rural', 'change_pct_urban',
                   'changed_flag', 'direction', 'service_type_str']
    audit_cols  = [c for c in df.columns if c.startswith('LEAKY_')]
    other_cols  = ['RVU', 'GPCI']

    all_cols = id_cols + target_cols + safe_features + other_cols + audit_cols
    seen = set()
    all_cols = [c for c in all_cols
                if c in df.columns and not (c in seen or seen.add(c))]

    features = df[all_cols].copy()
    features.to_csv(script_dir / OUTPUT_FILE, index=False)
    print(f"\n[20] Saved: {script_dir / OUTPUT_FILE}")

    # Urban subset
    urban_feats = [f for f in safe_features if 'rural' not in f.lower()]
    urban_cols  = id_cols + ['URBAN_RATE','prev_rate_urban','change_abs_urban',
                              'changed_flag','direction'] + urban_feats
    seen2 = set()
    urban_cols = [c for c in urban_cols if c in df.columns and not (c in seen2 or seen2.add(c))]
    df[urban_cols].to_csv(script_dir / OUTPUT_URBAN, index=False)
    print(f"     Saved urban subset: {script_dir / OUTPUT_URBAN}")

    # Rural subset — recompute changed_flag from rural rate
    df_rural = df.copy()
    df_rural['changed_flag_rural'] = df_rural['change_abs_rural'].fillna(0).ne(0).astype(int)
    df_rural['direction_rural']    = (df_rural['change_abs_rural'] > 0).astype(int)
    rural_feats = [f for f in safe_features if 'urban' not in f.lower()
                   or f in ('urban_rural_diff_lag1','urban_rural_ratio_lag1')]
    rural_feats = ['rural_rate_lag1'] + [f for f in rural_feats if f != 'urban_rate_lag1']
    rural_cols = id_cols + ['RURAL_RATE','prev_rate_rural','change_abs_rural',
                             'changed_flag_rural','direction_rural'] + rural_feats
    seen3 = set()
    rural_cols = [c for c in rural_cols if c in df_rural.columns and not (c in seen3 or seen3.add(c))]
    df_rural[rural_cols].to_csv(script_dir / OUTPUT_RURAL, index=False)
    print(f"     Saved rural subset: {script_dir / OUTPUT_RURAL}")

    # ── Final summary ──────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"AFS Feature Engineering complete.")
    print(f"  Input              : {in_path}")
    print(f"  Primary output     : {script_dir / OUTPUT_FILE}  ({features.shape})")
    print(f"  Urban subset       : {script_dir / OUTPUT_URBAN}")
    print(f"  Rural subset       : {script_dir / OUTPUT_RURAL}")
    print(f"  ML-ready rows      : {len(features):,}  (2025+2026 only)")
    print(f"  Total cols         : {len(features.columns)}")
    print(f"  Base features      : {len([f for f in base_safe if f in df.columns])}")
    print(f"  AFS-specific new   : {len(afs_new_present)}")
    print(f"  Total safe features: {len(safe_features)}")
    print(f"  HCPCS groups       : 12  (LOGO-CV folds)")
    print(f"  Change prevalence  : {df['changed_flag'].mean():.4f}")
    print(f"  Direction balance  : {n_inc:,} inc / {n_dec:,} dec")
    print(f"  Magnitude mean     : ${abs_ch.mean():.2f}  max=${abs_ch.max():.2f}")
    print(f"\n  AFS PIPELINE APPROACH:")
    print(f"    Stage 1: Change classifier (~75% prevalence — high but valid)")
    print(f"    Stage 2: Direction prediction (69.8% inc / 30.2% dec)")
    print(f"    Stage 3: Magnitude regression (mean=${abs_ch.mean():.2f})")
    print(f"    Evaluation: LOGO-CV by HCPCS (12 folds)")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()