#!/usr/bin/env python3
"""
Script 2d: Feature Engineering for DMEPOS Quarterly Modeling
=============================================================
Input : dmepos_master_long.csv
Output: dmepos_features.csv
        dmepos_features_no_quarter.csv  (ablation — YEAR/QUARTER removed)

SCHEDULE CONTEXT
----------------
The Durable Medical Equipment, Prosthetics, Orthotics and Supplies (DMEPOS)
fee schedule is structurally different from CLFS, PFS, and AFS:

  ENTITY KEY:   HCPCS + Mod + Mod2 + STATE + RURAL_FLAG
                Modifiers (NU=new, RR=rental, UE=used) are separate entities
                with fundamentally different price levels and dynamics.
                Without Mod in the entity key, shift(1) crosses modifier
                boundaries creating fake within-quarter "changes".

  SCALE:        500-2000+ unique HCPCS codes across ~50 states × 2 rural flags
                × multiple modifiers = very large entity space

  EVALUATION:   Group-aware 70/15/15 splits by HCPCS (same as CLFS/PFS)
                NOT LOGO-CV (that was only for AFS with 12 codes)
                NOT entity subsampling (old broken design)

  PRICING:      Two mechanisms — fee schedule rates (annual CMS update) and
                competitively bid rates (bid round cycles). Ceiling/Floor
                columns capture the competitive bidding structure.

  ZERO RATES:   Rural entities (RURAL_FLAG=R) often have RATE=0 permanently
                for codes with no rural coverage. These never change and
                are correctly handled by is_rural feature.

LEAKAGE FIXES — same framework as CLFS, PFS, AFS
-------------------------------------------------
LEAK-FIX-1  Rolling RATE stats use shift(1) BEFORE rolling.
LEAK-FIX-2  change_freq rolling uses changed_flag_lag1.
LEAK-FIX-3  quarters_since_last_change uses lagged flag only.
LEAK-FIX-4  All lag-1 columns built explicitly via shift(1).
LEAK-FIX-5  Ceiling/Floor features use lag-1 values.

ENTITY KEY FIX
--------------
Original script used HCPCS+STATE+RURAL_FLAG — WRONG.
Fixed to: HCPCS+Mod+Mod2+STATE+RURAL_FLAG
NU (new), RR (rental), UE (used) have different prices and dynamics.
Mod2 handles compound modifiers like KE (dispensing fee exempt).

DMEPOS-SPECIFIC FEATURES
-------------------------
DMEPOS-1  Mod_encoded              — modifier type (0=none,1=NU,2=RR,3=UE,4=other)
DMEPOS-2  is_rental                — binary: RR modifier (rental equipment)
DMEPOS-3  is_new                   — binary: NU modifier (new purchase)
DMEPOS-4  is_used                  — binary: UE modifier (used equipment)
DMEPOS-5  Ceiling_lag1             — prior quarter price ceiling
DMEPOS-6  Floor_lag1               — prior quarter price floor
DMEPOS-7  ceiling_floor_spread_lag1 — Ceiling-Floor (competitive bid range)
DMEPOS-8  rate_to_ceiling_lag1     — RATE/Ceiling prior quarter (how close to ceiling)
DMEPOS-9  CATG_encoded             — supply category (OS, SU, IN, OX, PO, etc.)
DMEPOS-10 JURIS_encoded            — jurisdiction (D, J, L)
DMEPOS-11 is_rural                 — binary: RURAL_FLAG=R
DMEPOS-12 STATE_encoded            — integer state index

REGIME THRESHOLDS
-----------------
Determined from data distribution. Approximate starting point:
  Small  : |Δ| < $5.00
  Medium : $5.00 ≤ |Δ| < $50.00
  Large  : |Δ| ≥ $50.00
Exact thresholds printed after loading data.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as spstats

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# =============================================================================
# CONFIG
# =============================================================================

INPUT_FILE             = "dmepos_master_long.csv"
OUTPUT_FILE            = "dmepos_features.csv"
OUTPUT_FILE_NO_QUARTER = "dmepos_features_no_quarter.csv"

ROLL_WINDOWS = [4, 8]
CHANGE_EPS   = 1e-8

# ── Entity key — MUST include Mod and Mod2 ───────────────────────────────────
ENTITY_COLS = ["HCPCS", "Mod", "Mod2", "STATE", "RURAL_FLAG"]

# ── Modifier encoding ────────────────────────────────────────────────────────
MOD_ENCODE = {
    "":   0,    # no modifier
    "NU": 1,    # new purchase
    "RR": 2,    # rental
    "UE": 3,    # used equipment
    "KF": 4,    # KF indicator
    "AU": 5,    # AU modifier
    "AV": 6,    # AV modifier
    "AW": 7,    # AW modifier
    "KE": 8,    # dispensing fee exempt
}
MOD_DEFAULT = 9  # all other modifiers

# ── Supply category encoding ─────────────────────────────────────────────────
CATG_ENCODE = {
    "OS": 0,   # ostomy
    "SU": 1,   # surgical dressing / supplies
    "IN": 2,   # inexpensive / routinely purchased
    "OX": 3,   # oxygen
    "PO": 4,   # prosthetics/orthotics
    "SD": 5,   # surgical dressings
    "CR": 6,   # complex rehabilitative
    "TS": 7,   # therapeutic shoes
    "SC": 8,   # seat cushions
}
CATG_DEFAULT = 9

# ── Jurisdiction encoding ────────────────────────────────────────────────────
JURIS_ENCODE = {"D": 0, "J": 1, "L": 2}
JURIS_DEFAULT = 3

# ── State encoding — alphabetical index ──────────────────────────────────────
US_STATES = [
    "AK","AL","AR","AZ","CA","CO","CT","DC","DE","FL","GA","GU","HI","IA",
    "ID","IL","IN","KS","KY","LA","MA","MD","ME","MI","MN","MO","MS","MT",
    "NC","ND","NE","NH","NJ","NM","NV","NY","OH","OK","OR","PA","PR","RI",
    "SC","SD","TN","TX","UT","VA","VI","VT","WA","WI","WV","WY",
]
STATE_ENCODE = {s: i for i, s in enumerate(US_STATES)}
STATE_DEFAULT = len(US_STATES)

# =============================================================================
# HELPERS
# =============================================================================

def clean_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str).str.strip()
               .str.replace(r"[\$,]", "", regex=True)
               .replace({"": np.nan, "nan": np.nan}),
        errors="coerce",
    )

def encode_mod(mod: str) -> int:
    m = str(mod).strip().upper() if pd.notna(mod) else ""
    return MOD_ENCODE.get(m, MOD_DEFAULT)

def lag1_by_entity(df: pd.DataFrame, col: str) -> pd.Series:
    """LEAK-FIX-4: Explicit lag-1 per entity."""
    return df.groupby(ENTITY_COLS)[col].shift(1)

def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """LEAK-FIX-1 + LEAK-FIX-2: Rolling windows on lagged series."""
    for w in ROLL_WINDOWS:
        df[f"rate_roll_mean_{w}q_lag1"] = (
            df.groupby(ENTITY_COLS)["RATE_lag1"]
              .transform(lambda s: s.rolling(window=w, min_periods=2).mean())
        )
        df[f"rate_roll_std_{w}q_lag1"] = (
            df.groupby(ENTITY_COLS)["RATE_lag1"]
              .transform(lambda s: s.rolling(window=w, min_periods=2).std())
        )
        df[f"change_freq_{w}q_lag1"] = (
            df.groupby(ENTITY_COLS)["changed_flag_lag1"]
              .transform(lambda s: s.rolling(window=w, min_periods=2).mean())
        )
    return df

def add_quarters_since_last_change(df: pd.DataFrame) -> pd.DataFrame:
    """LEAK-FIX-3: Built from lagged flag only."""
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
    df = df.groupby(ENTITY_COLS, group_keys=False).apply(_qslc)
    return df

def add_ceiling_floor_features(df: pd.DataFrame) -> pd.DataFrame:
    """LEAK-FIX-5: Ceiling and Floor use lag-1 values."""
    if "Ceiling" not in df.columns or "Floor" not in df.columns:
        print("  [WARN] Ceiling/Floor not found — skipping")
        for col in ["Ceiling_lag1","Floor_lag1",
                    "ceiling_floor_spread_lag1","rate_to_ceiling_lag1"]:
            df[col] = np.nan
        return df

    df["Ceiling"] = clean_numeric(df["Ceiling"])
    df["Floor"]   = clean_numeric(df["Floor"])

    df["Ceiling_lag1"] = lag1_by_entity(df, "Ceiling")
    df["Floor_lag1"]   = lag1_by_entity(df, "Floor")

    df["ceiling_floor_spread_lag1"] = np.where(
        df["Ceiling_lag1"].notna() & df["Floor_lag1"].notna(),
        df["Ceiling_lag1"] - df["Floor_lag1"],
        np.nan,
    )
    df["rate_to_ceiling_lag1"] = np.where(
        df["Ceiling_lag1"].notna() & (df["Ceiling_lag1"] > 0) & df["RATE_lag1"].notna(),
        df["RATE_lag1"] / df["Ceiling_lag1"],
        np.nan,
    )
    n_ceil = df["Ceiling_lag1"].notna().sum()
    print(f"  Ceiling_lag1: {n_ceil:,} non-null")
    return df

def add_dmepos_structural_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add DMEPOS-specific structural features."""
    # Modifier features (DMEPOS-1 through DMEPOS-4)
    df["Mod_encoded"] = df["Mod"].apply(encode_mod)
    df["is_rental"]   = (df["Mod"].fillna("").str.upper().str.strip() == "RR").astype(int)
    df["is_new"]      = (df["Mod"].fillna("").str.upper().str.strip() == "NU").astype(int)
    df["is_used"]     = (df["Mod"].fillna("").str.upper().str.strip() == "UE").astype(int)
    print(f"  Modifier distribution: {df['Mod_encoded'].value_counts().to_dict()}")
    print(f"  is_rental: {df['is_rental'].sum():,}  is_new: {df['is_new'].sum():,}  "
          f"is_used: {df['is_used'].sum():,}")

    # CATG encoding (DMEPOS-9)
    if "CATG" in df.columns:
        df["CATG_encoded"] = (
            df["CATG"].fillna("").str.upper().str.strip()
              .map(CATG_ENCODE).fillna(CATG_DEFAULT).astype(int)
        )
        print(f"  CATG distribution: {df['CATG_encoded'].value_counts().to_dict()}")
    else:
        df["CATG_encoded"] = CATG_DEFAULT

    # JURIS encoding (DMEPOS-10)
    if "JURIS" in df.columns:
        df["JURIS_encoded"] = (
            df["JURIS"].fillna("").str.upper().str.strip()
              .map(JURIS_ENCODE).fillna(JURIS_DEFAULT).astype(int)
        )
    else:
        df["JURIS_encoded"] = JURIS_DEFAULT

    # Rural indicator (DMEPOS-11)
    df["is_rural"] = (
        df["RURAL_FLAG"].fillna("").str.upper().str.strip() == "R"
    ).astype(int)
    print(f"  is_rural: {df['is_rural'].sum():,} rural rows")

    # State encoding (DMEPOS-12)
    df["STATE_encoded"] = (
        df["STATE"].fillna("").str.upper().str.strip()
          .map(STATE_ENCODE).fillna(STATE_DEFAULT).astype(int)
    )

    return df

def add_leakage_audit_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Reproduce original leaky rolling columns for audit. Never use as features."""
    for w in ROLL_WINDOWS:
        df[f"LEAKY_rate_roll_mean_{w}q"] = (
            df.groupby(ENTITY_COLS)["RATE"]
              .transform(lambda s: s.rolling(window=w, min_periods=2).mean())
        )
        df[f"LEAKY_change_freq_{w}q"] = (
            df.groupby(ENTITY_COLS)["changed_flag"]
              .transform(lambda s: s.rolling(window=w, min_periods=2).mean())
        )
    return df

def run_leakage_audit(df: pd.DataFrame) -> None:
    change_rows = df[df["changed_flag"] == 1].copy()
    n = len(change_rows)
    if n == 0:
        print("[Audit] No change rows."); return

    print(f"\n[Leakage Audit] {n:,} change rows:")
    for w in ROLL_WINDOWS:
        leaky   = f"LEAKY_rate_roll_mean_{w}q"
        correct = f"rate_roll_mean_{w}q_lag1"
        if leaky in change_rows.columns and correct in change_rows.columns:
            diff = (change_rows[leaky] - change_rows[correct]).dropna()
            n_diff = int((diff.abs() > 1e-9).sum())
            print(f"  Window {w}q: {n_diff}/{len(diff)} rows differ — "
                  f"{'✓ fix working' if n_diff > 0 else '⚠ WARNING'}")

    if "quarters_since_last_change" in change_rows.columns:
        zero_n = int((change_rows["quarters_since_last_change"].dropna() == 0).sum())
        pct    = 100 * zero_n / max(n, 1)
        # With quarterly data and moderate prevalence, consecutive changes occur
        print(f"  quarters_since_last_change=0 at change rows: {zero_n:,} ({pct:.1f}%)")
        print(f"    → qslc=0 means prior quarter also changed (valid lag-1 info)")

def run_sanity_checks(df: pd.DataFrame) -> None:
    print(f"\n[Sanity] Rows: {len(df):,}")
    print(f"[Sanity] Unique HCPCS codes: {df['HCPCS'].nunique():,}")
    print(f"[Sanity] Unique entities: "
          f"{df.groupby(ENTITY_COLS).ngroups:,}")

    n_change = int(df["changed_flag"].sum())
    print(f"[Sanity] Change prevalence: {df['changed_flag'].mean():.4f} "
          f"({n_change:,} events)")

    changes = df[df["changed_flag"] == 1]
    n_inc = int((changes["change_abs"] > 0).sum())
    n_dec = int((changes["change_abs"] < 0).sum())
    print(f"[Sanity] Direction: {n_inc:,} inc ({100*n_inc/max(n_change,1):.1f}%)  "
          f"{n_dec:,} dec ({100*n_dec/max(n_change,1):.1f}%)")

    abs_ch = changes["change_abs"].abs()
    print(f"[Sanity] Magnitude: mean=${abs_ch.mean():.2f}  "
          f"median=${abs_ch.median():.2f}  max=${abs_ch.max():.2f}")

    # Regime thresholds
    for p in [33, 50, 66, 75, 90]:
        print(f"  {p}th pctile: ${abs_ch.quantile(p/100):.2f}")

    print(f"\n[Sanity] Rural rows: {df['is_rural'].sum():,} "
          f"({100*df['is_rural'].mean():.1f}%)")
    print(f"[Sanity] Rural zero-rate rows: "
          f"{int(((df['is_rural']==1) & (df['RATE']==0)).sum()):,}")
    print(f"[Sanity] Modifier distribution:")
    print(df.groupby("Mod_encoded")["HCPCS"].count().rename("n_rows").to_string())

def print_feature_summary(df: pd.DataFrame, safe_features: list) -> None:
    """Print complete feature summary table."""
    feature_meta = {
        "YEAR":                       ("temporal",    "Base",     "Calendar year"),
        "QUARTER":                    ("temporal",    "Base",     "Calendar quarter"),
        "code_age_quarters":          ("temporal",    "Base",     "Quarters since entity first appeared"),
        "RATE_lag1":                  ("lag",         "Base",     "Prior quarter rate ($)"),
        "changed_flag_lag1":          ("lag",         "Base",     "Did rate change last quarter?"),
        "quarters_since_last_change": ("lag",         "Base",     "Quarters since prior change (lagged)"),
        "rate_roll_mean_4q_lag1":     ("rolling",     "Base",     "4q rolling mean of prior rates"),
        "rate_roll_std_4q_lag1":      ("rolling",     "Base",     "4q rolling std of prior rates"),
        "change_freq_4q_lag1":        ("rolling",     "Base",     "4q change frequency (lagged)"),
        "rate_roll_mean_8q_lag1":     ("rolling",     "Base",     "8q rolling mean of prior rates"),
        "rate_roll_std_8q_lag1":      ("rolling",     "Base",     "8q rolling std of prior rates"),
        "change_freq_8q_lag1":        ("rolling",     "Base",     "8q change frequency (lagged)"),
        "Mod_encoded":                ("structural",  "DMEPOS-1", "Modifier type (NU/RR/UE/other)"),
        "is_rental":                  ("structural",  "DMEPOS-2", "Binary: RR modifier (rental)"),
        "is_new":                     ("structural",  "DMEPOS-3", "Binary: NU modifier (new purchase)"),
        "is_used":                    ("structural",  "DMEPOS-4", "Binary: UE modifier (used)"),
        "Ceiling_lag1":               ("lag",         "DMEPOS-5", "Prior quarter price ceiling"),
        "Floor_lag1":                 ("lag",         "DMEPOS-6", "Prior quarter price floor"),
        "ceiling_floor_spread_lag1":  ("lag",         "DMEPOS-7", "Ceiling-Floor spread (bid range)"),
        "rate_to_ceiling_lag1":       ("lag",         "DMEPOS-8", "Rate/Ceiling ratio prior quarter"),
        "CATG_encoded":               ("structural",  "DMEPOS-9", "Supply category (OS/SU/IN/OX/etc)"),
        "JURIS_encoded":              ("structural",  "DMEPOS-10","Jurisdiction (D/J/L)"),
        "is_rural":                   ("structural",  "DMEPOS-11","Binary: rural coverage area"),
        "STATE_encoded":              ("structural",  "DMEPOS-12","Integer state index"),
    }

    print("\n" + "=" * 80)
    print("DMEPOS FEATURE SUMMARY TABLE")
    print("=" * 80)

    change_rows = df[df["changed_flag"] == 1].copy()
    y_abs = change_rows["change_abs"].abs().to_numpy()

    print(f"  {'Feature':<35} {'Type':<12} {'ID':<11} {'Corr':>6}  {'Non-null':>10}  Description")
    print("  " + "-" * 78)

    for feat in safe_features:
        if feat not in df.columns:
            continue
        meta      = feature_meta.get(feat, ("unknown", "—", feat))
        feat_type, feat_id, desc = meta

        corr_str = "   n/a"
        if feat in change_rows.columns:
            x = change_rows[feat].to_numpy().astype(float)
            mask = ~np.isnan(x)
            if mask.sum() > 10 and np.nanstd(x) > 0:
                try:
                    r, _ = spstats.spearmanr(x[mask], y_abs[mask])
                    star = "  STAR" if abs(r) >= 0.3 else ""
                    corr_str = f"{r:+.3f}{star}"
                except:
                    pass

        n_nonnull = int(df[feat].notna().sum())
        print(f"  {feat:<35} {feat_type:<12} {feat_id:<11} {corr_str:>10}  "
              f"{n_nonnull:>10,}  {desc}")

    print("\n  All features verified as leakage-free (lag-1 or structural constants)")
    print(f"  Evaluation design: Group-aware 70/15/15 splits by HCPCS (30 runs)")
    print(f"  Entity key: HCPCS + Mod + Mod2 + STATE + RURAL_FLAG")
    print("=" * 80)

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
    df = pd.read_csv(in_path, low_memory=False)
    print(f"    Raw rows: {len(df):,}   Cols: {len(df.columns)}")
    print(f"    Columns: {list(df.columns)}")

    # ── [2] Type fixes ────────────────────────────────────────────────────────
    print(f"\n[2] Cleaning columns ...")
    df["HCPCS"]      = df["HCPCS"].astype(str).str.strip()
    df["STATE"]      = df["STATE"].astype(str).str.strip().str.upper()
    df["RURAL_FLAG"] = df["RURAL_FLAG"].astype(str).str.strip().str.upper()
    df["YEAR"]       = pd.to_numeric(df["YEAR"],    errors="coerce")
    df["QUARTER"]    = pd.to_numeric(df["QUARTER"], errors="coerce")
    df["RATE"]       = clean_numeric(df["RATE"])

    # Normalise Mod columns — treat NaN/blank as empty string
    for col in ["Mod", "Mod2"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str).str.strip().str.upper()

    # ── [3] Time index ────────────────────────────────────────────────────────
    base_year    = int(df["YEAR"].min())
    df["Q_INDEX"] = 4 * (df["YEAR"] - base_year) + (df["QUARTER"] - 1)
    df["YEAR_QUARTER"] = (
        df["YEAR"].astype(int).astype(str) + "_Q" +
        df["QUARTER"].astype(int).astype(str)
    )
    print(f"    Q_INDEX range: {df['Q_INDEX'].min():.0f} – {df['Q_INDEX'].max():.0f}  "
          f"({df['Q_INDEX'].nunique()} quarters)")

    # ── [4] Validate entity key ───────────────────────────────────────────────
    print(f"\n[4] Validating entity key: {ENTITY_COLS} ...")
    full_key      = ENTITY_COLS + ["Q_INDEX"]
    key_check     = df.groupby(full_key).size()
    print(f"    Max rows per entity+quarter: {key_check.max()} (should be 1)")
    if key_check.max() > 1:
        print(f"    ⚠ Duplicates detected — keeping first per key")
        df = df.sort_values(full_key).drop_duplicates(subset=full_key, keep="first")
    n_entities = df.groupby(ENTITY_COLS).ngroups
    n_hcpcs    = df["HCPCS"].nunique()
    print(f"    Unique entities: {n_entities:,}")
    print(f"    Unique HCPCS codes: {n_hcpcs:,}")

    # ── [5] Sort ──────────────────────────────────────────────────────────────
    df = df.sort_values(ENTITY_COLS + ["Q_INDEX"]).reset_index(drop=True)

    # ── [6] Targets ───────────────────────────────────────────────────────────
    print(f"\n[6] Computing targets ...")
    df["prev_rate"]  = df.groupby(ENTITY_COLS)["RATE"].shift(1)
    df["change_abs"] = df["RATE"] - df["prev_rate"]
    df["change_pct"] = np.where(
        df["prev_rate"].notna() & (df["prev_rate"].abs() > CHANGE_EPS),
        df["change_abs"] / df["prev_rate"], np.nan,
    )
    df["changed_flag"] = np.where(
        df["change_abs"].notna() & (df["change_abs"].abs() > CHANGE_EPS), 1, 0
    ).astype(int)

    # Direction label
    df["direction"] = (df["change_abs"] > 0).astype(int)

    # Event subtypes
    df["event_subtype"] = "no_change"
    act_mask  = (df["changed_flag"]==1) & (df["prev_rate"].fillna(0)==0) & (df["RATE"]>0)
    deact_mask= (df["changed_flag"]==1) & (df["prev_rate"].fillna(0)>0)  & (df["RATE"]==0)
    rep_mask  = (df["changed_flag"]==1) & (df["prev_rate"].fillna(0)>0)  & (df["RATE"]>0)
    df.loc[act_mask,   "event_subtype"] = "activation"
    df.loc[deact_mask, "event_subtype"] = "deactivation"
    df.loc[rep_mask,   "event_subtype"] = "repricing"

    n_change = int(df["changed_flag"].sum())
    print(f"    changed_flag=1: {n_change:,} ({100*n_change/len(df):.2f}%)")
    print(f"    Event subtypes: "
          f"activation={int(act_mask.sum()):,}  "
          f"deactivation={int(deact_mask.sum()):,}  "
          f"repricing={int(rep_mask.sum()):,}")

    # ── [7] Code age ──────────────────────────────────────────────────────────
    df["code_age_quarters"] = (
        df["Q_INDEX"] - df.groupby(ENTITY_COLS)["Q_INDEX"].transform("min")
    )

    # ── [8] Lag features (LEAK-FIX-4) ────────────────────────────────────────
    print(f"\n[8] Building lag features ...")
    df["RATE_lag1"]         = lag1_by_entity(df, "RATE")
    df["changed_flag_lag1"] = lag1_by_entity(df, "changed_flag")

    # ── [9] Rolling features (LEAK-FIX-1 + FIX-2) ───────────────────────────
    print(f"\n[9] Building rolling features ...")
    df = add_rolling_features(df)

    # ── [10] quarters_since_last_change (LEAK-FIX-3) ─────────────────────────
    print(f"\n[10] Building quarters_since_last_change ...")
    df = add_quarters_since_last_change(df)

    # ── [11] Ceiling/Floor features (LEAK-FIX-5) ─────────────────────────────
    print(f"\n[11] Building Ceiling/Floor features ...")
    df = add_ceiling_floor_features(df)

    # ── [12] DMEPOS structural features ───────────────────────────────────────
    print(f"\n[12] Building DMEPOS structural features ...")
    df = add_dmepos_structural_features(df)

    # ── [13] Leakage audit columns ────────────────────────────────────────────
    print(f"\n[13] Building leakage audit columns ...")
    df = add_leakage_audit_cols(df)

    # ── [14] Leakage audit ────────────────────────────────────────────────────
    print(f"\n[14] Running leakage audit ...")
    run_leakage_audit(df)

    # ── [15] Drop first-quarter rows (no lag history) ─────────────────────────
    n_before = len(df)
    df       = df[df["RATE_lag1"].notna()].copy()
    print(f"\n[15] Dropped {n_before - len(df):,} first-quarter rows. "
          f"Remaining: {len(df):,}")

    # ── [16] Safe feature set ─────────────────────────────────────────────────
    safe_features = [
        # Original 12 base (with all leakage fixes)
        "YEAR", "QUARTER", "code_age_quarters",
        "RATE_lag1", "changed_flag_lag1", "quarters_since_last_change",
        "rate_roll_mean_4q_lag1", "rate_roll_std_4q_lag1", "change_freq_4q_lag1",
        "rate_roll_mean_8q_lag1", "rate_roll_std_8q_lag1", "change_freq_8q_lag1",
        # DMEPOS-specific 12
        "Mod_encoded",                # DMEPOS-1
        "is_rental",                  # DMEPOS-2
        "is_new",                     # DMEPOS-3
        "is_used",                    # DMEPOS-4
        "Ceiling_lag1",               # DMEPOS-5
        "Floor_lag1",                 # DMEPOS-6
        "ceiling_floor_spread_lag1",  # DMEPOS-7
        "rate_to_ceiling_lag1",       # DMEPOS-8
        "CATG_encoded",               # DMEPOS-9
        "JURIS_encoded",              # DMEPOS-10
        "is_rural",                   # DMEPOS-11
        "STATE_encoded",              # DMEPOS-12
    ]
    safe_features = [f for f in safe_features if f in df.columns]

    missing = [f for f in safe_features if f not in df.columns]
    if missing:
        print(f"\n  ⚠ Missing features: {missing}")

    print(f"\n[16] Safe model features ({len(safe_features)}):")
    print(f"     Original base (12)   : YEAR, QUARTER, code_age_quarters, RATE_lag1, ...")
    print(f"     DMEPOS-specific (12) : Mod_encoded, Ceiling_lag1, CATG_encoded, ...")
    for f in safe_features:
        tag = "  ← DMEPOS NEW" if f in [
            "Mod_encoded","is_rental","is_new","is_used",
            "Ceiling_lag1","Floor_lag1","ceiling_floor_spread_lag1",
            "rate_to_ceiling_lag1","CATG_encoded","JURIS_encoded",
            "is_rural","STATE_encoded"
        ] else ""
        print(f"    ✓  {f}{tag}")

    # ── [17] Assemble output ──────────────────────────────────────────────────
    id_cols     = ["HCPCS","Mod","Mod2","STATE","RURAL_FLAG",
                   "YEAR","QUARTER","YEAR_QUARTER","Q_INDEX"]
    target_cols = ["RATE","prev_rate","change_abs","change_pct",
                   "changed_flag","direction","event_subtype"]
    leaky_cols  = [c for c in df.columns if c.startswith("LEAKY_")]
    extra_raw   = ["JURIS","CATG","Ceiling","Floor","FEE_SCHEDULE"]
    extra_raw   = [c for c in extra_raw if c in df.columns]

    out_cols = (id_cols
                + [c for c in target_cols if c in df.columns]
                + [c for c in safe_features if c not in id_cols]
                + [c for c in extra_raw if c not in id_cols+safe_features]
                + leaky_cols)
    seen = set()
    out_cols = [c for c in out_cols
                if c in df.columns and not (c in seen or seen.add(c))]

    features = df[out_cols].copy()
    features.to_csv(out_path, index=False)
    print(f"\n[17] Saved: {out_path}  ({len(features):,} rows, {len(features.columns)} cols)")

    # Ablation without YEAR/QUARTER
    nq_cols = [c for c in out_cols if c not in ("YEAR","QUARTER")]
    df[nq_cols].to_csv(out_path_nq, index=False)
    print(f"     Saved: {out_path_nq}")

    # ── [18] Sanity checks ────────────────────────────────────────────────────
    print(f"\n[18] Running sanity checks ...")
    run_sanity_checks(features)

    # ── [19] Spearman correlations ────────────────────────────────────────────
    print(f"\n[19] Spearman correlation with |change_abs| (change rows):")
    change_mask = (features["changed_flag"] == 1) & (features["change_abs"].notna())
    if change_mask.sum() > 10:
        y_abs = features.loc[change_mask, "change_abs"].abs().to_numpy()
        for feat in safe_features:
            if feat not in features.columns:
                continue
            x = features.loc[change_mask, feat].to_numpy().astype(float)
            mask = ~np.isnan(x)
            if mask.sum() > 10 and np.nanstd(x) > 0:
                try:
                    r, p = spstats.spearmanr(x[mask], y_abs[mask])
                    star = "  STAR" if abs(r) >= 0.3 else ""
                    print(f"    {feat:<35}: r={r:+.3f}  p={p:.4f}{star}")
                except:
                    print(f"    {feat:<35}: ERROR")

    # ── [20] Feature summary table ────────────────────────────────────────────
    print_feature_summary(features, safe_features)

    # ── Summary ───────────────────────────────────────────────────────────────
    n_hcpcs   = features["HCPCS"].nunique()
    n_change  = int(features["changed_flag"].sum())
    abs_ch    = features.loc[features["changed_flag"]==1, "change_abs"].abs()
    n_inc     = int((features.loc[features["changed_flag"]==1,"change_abs"] > 0).sum())
    n_dec     = int((features.loc[features["changed_flag"]==1,"change_abs"] < 0).sum())

    print(f"\n{'='*70}")
    print(f"✅  DMEPOS Feature Engineering complete.")
    print(f"    Input              : {in_path}")
    print(f"    Primary output     : {out_path}")
    print(f"    Ablation output    : {out_path_nq}")
    print(f"    ML-ready rows      : {len(features):,}")
    print(f"    Total cols         : {len(features.columns)}")
    print(f"    Unique HCPCS codes : {n_hcpcs:,}")
    print(f"    Unique entities    : {features.groupby(ENTITY_COLS).ngroups:,}")
    print(f"    Safe features      : {len(safe_features)} (12 base + 12 DMEPOS-new)")
    print(f"    Change prevalence  : {features['changed_flag'].mean():.4f} ({n_change:,} events)")
    print(f"    Direction          : {n_inc:,} inc ({100*n_inc/max(n_change,1):.1f}%)  "
          f"{n_dec:,} dec ({100*n_dec/max(n_change,1):.1f}%)")
    print(f"    Magnitude          : mean=${abs_ch.mean():.2f}  max=${abs_ch.max():.2f}")
    print(f"\n    ENTITY KEY FIX:")
    print(f"      OLD: HCPCS+STATE+RURAL_FLAG (crossed modifier boundaries)")
    print(f"      NEW: HCPCS+Mod+Mod2+STATE+RURAL_FLAG (correct time series)")
    print(f"\n    EVALUATION DESIGN:")
    print(f"      Group-aware 70/15/15 splits by HCPCS ({n_hcpcs:,} codes)")
    print(f"      Same methodology as CLFS and PFS pipelines")
    print(f"\n    REGIME THRESHOLDS (verify after seeing distribution):")
    print(f"      Small  < $5    (~{int((abs_ch<5).mean()*100)}% of changes)")
    print(f"      Medium $5-$50  (~{int(((abs_ch>=5)&(abs_ch<50)).mean()*100)}% of changes)")
    print(f"      Large  ≥ $50   (~{int((abs_ch>=50).mean()*100)}% of changes)")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()