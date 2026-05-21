#!/usr/bin/env python3
"""
Script 1a: Feature Engineering for CLFS Quarterly Modeling
===========================================================
Input : clfs_master_long.csv
Output: clfs_features.csv
        clfs_features_no_quarter.csv  (ablation — YEAR/QUARTER removed)
        clfs_features_with_embeddings.csv  (NLP sensitivity — if enabled)

LEAKAGE FIXES  (all original fixes preserved)
---------------------------------------------
LEAK-FIX-1  Rolling RATE stats use .shift(1) BEFORE .rolling() so the
            window at time t covers [t-w .. t-1], never including RATE_t.

LEAK-FIX-2  change_freq rolling windows are built from changed_flag_lag1
            (the lagged flag), so the current-quarter event is excluded.

LEAK-FIX-3  quarters_since_last_change counts time since the most recent
            change STRICTLY BEFORE the current row (ends at t-1).

LEAK-FIX-4  All lag-1 columns are built explicitly here.

OPTION A ADDITIONS  (original, preserved)
------------------------------------------
  event_subtype  : "activation" | "repricing" | "no_change"
  repricing_flag : 1 only for repricing events

AUDIT COLUMNS  (original, preserved)
--------------------------------------
  LEAKY_* columns reproduce original leaky rolling computations for audit.

NEW ADDITIONS FOR STAGE 3 MAGNITUDE PREDICTION
-----------------------------------------------
NEW-1  is_activation
       Binary flag — 1 if RATE_lag1 == 0 (code going from $0 to real rate).
       This is the single most important new feature. The model currently
       cannot distinguish activation events from repricings without this
       explicit signal. Derivable from RATE_lag1 — no new data needed.

NEW-2  code_category_encoded
       Integer encoding of test category from SHORTDESC keyword matching.
       Genomic/molecular codes have mean |Δ| = $1,756 vs $285 for other.
       Spearman correlation with magnitude: 0.468 (strongest signal available).
       Categories: 0=genomic, 1=oncology, 2=drug_monitoring, 3=hematology,
                   4=protein_assay, 5=infectious, 6=other
       Source: SHORTDESC column (already in clfs_master_long.csv).

NEW-3  gene_count_log
       log1p(N) where N = number of genes/analytes/loci/markers extracted
       from EXTENDED_LONGDESC via regex.
       More genes analyzed = higher CMS pricing = higher activation magnitude.
       Examples: "30,000 DNA loci" -> $2,500; "523 genes" -> $3,289.
       NaN (no count found) is filled with 0 after log transform.
       Source: EXTENDED_LONGDESC (already in clfs_master_long.csv).

NEW-4  hcpcs_prefix_encoded
       Ordinal encoding of HCPCS code family (first 2 chars).
       '0' prefix = new molecular/genomic codes with high activation magnitudes.
       Provides code family information without using full HCPCS identifier.

NEW-5  specimen_type_encoded
       Integer encoding of biological specimen from EXTENDED_LONGDESC.
       0=blood/serum/plasma, 1=urine, 2=tissue/biopsy, 3=saliva/buccal,
       4=csf, 5=other/unknown.
       Different specimen types have different processing costs.

NEW-6  reports_algorithm  (binary)
       1 if the test reports results as an algorithm, score, or classifier.
       Algorithm-based tests tend to have higher reimbursement rates.
       Extracted from EXTENDED_LONGDESC.

NLP SENSITIVITY ANALYSIS (optional, disabled by default)
----------------------------------------------------------
NEW-7  embed_pc1 .. embed_pc{N_EMBED_COMPONENTS}
       PCA-reduced SentenceTransformer embeddings of EXTENDED_LONGDESC.
       Captures semantic similarity beyond keyword matching.
       Requires: pip install sentence-transformers
       Output: clfs_features_with_embeddings.csv (separate file)
       Primary analysis uses clfs_features.csv (structured features only).
       Sensitivity analysis uses clfs_features_with_embeddings.csv.
       Enable: set ENABLE_NLP_EMBEDDINGS = True in CONFIG.

Column naming convention
------------------------
  *_lag1        value from the immediately preceding quarter (t-1)
  rate_roll_*   rolling windows computed from LAGGED RATE (ends at t-1)
  change_freq_* rolling fraction of changes from LAGGED flag
  is_*          binary indicator features
  *_encoded     integer-encoded categorical features
  *_log         log1p-transformed numeric features
  embed_pc*     PCA components of NLP embeddings (sensitivity only)
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)

# =============================================================================
# CONFIG
# =============================================================================

INPUT_FILE             = "clfs_master_long.csv"
OUTPUT_FILE            = "clfs_features.csv"
OUTPUT_FILE_NO_QUARTER = "clfs_features_no_quarter.csv"
OUTPUT_FILE_EMBED      = "clfs_features_with_embeddings.csv"

ROLL_WINDOWS      = [4, 8]
DROP_MISSING_RATE = True
MIN_QUARTERS      = 2

# ── NLP embedding config ──────────────────────────────────────────────────────
# Set True to generate embedding features (requires sentence-transformers).
# Primary analysis always uses clfs_features.csv (structured only).
# Sensitivity analysis uses clfs_features_with_embeddings.csv.
ENABLE_NLP_EMBEDDINGS = True     # flip to True when sentence-transformers installed
EMBED_MODEL_NAME      = "all-MiniLM-L6-v2"   # fast, good quality, 384-dim
N_EMBED_COMPONENTS    = 10         # PCA components to retain

# ── Code category mapping ─────────────────────────────────────────────────────
# Integer codes for code_category_encoded
CATEGORY_MAP = {
    "genomic":        0,
    "oncology":       1,
    "drug_monitoring": 2,
    "hematology":     3,
    "protein_assay":  4,
    "infectious":     5,
    "other":          6,
}

# ── Specimen type mapping ─────────────────────────────────────────────────────
SPECIMEN_MAP = {
    "blood":   0,   # blood, serum, plasma
    "urine":   1,
    "tissue":  2,   # tissue, biopsy, tumor
    "saliva":  3,   # saliva, buccal, swab
    "csf":     4,   # cerebrospinal fluid
    "other":   5,
}

# =============================================================================
# ORIGINAL HELPERS  (all preserved from prior version)
# =============================================================================

def quarter_index(year: pd.Series, quarter: pd.Series) -> pd.Series:
    """(YEAR, QUARTER) → integer index so time differences are trivial."""
    return year.astype(int) * 4 + (quarter.astype(int) - 1)


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """LEAK-FIX-4: Build lag-1 versions of RATE and changed_flag."""
    for col in ["RATE", "changed_flag"]:
        if col in df.columns:
            df[f"{col}_lag1"] = df.groupby("HCPCS")[col].shift(1)
    return df


def add_rolling_features(df: pd.DataFrame, windows: list) -> pd.DataFrame:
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


def add_option_a_subtypes(df: pd.DataFrame) -> pd.DataFrame:
    """OPTION A: event_subtype and repricing_flag — NEVER model features."""
    df["event_subtype"] = "no_change"
    activation_mask = (df["prev_rate"] == 0) & (df["changed_flag"] == 1)
    repricing_mask  = (df["prev_rate"] >  0) & (df["changed_flag"] == 1)
    df.loc[activation_mask, "event_subtype"] = "activation"
    df.loc[repricing_mask,  "event_subtype"] = "repricing"
    df["repricing_flag"] = repricing_mask.astype(int)
    n_pos = int(df["changed_flag"].sum())
    n_act = int(activation_mask.sum())
    n_rep = int(repricing_mask.sum())
    print(f"\n[Option A] Event subtype breakdown:")
    print(f"  Activations (prev_rate=0 → real rate) : "
          f"{n_act}  ({100*n_act/n_pos:.1f}% of positives)")
    print(f"  Repricings  (real rate → different)   : "
          f"{n_rep}   ({100*n_rep/n_pos:.1f}% of positives)")
    print(f"  Total positives                        : {n_pos}")
    return df


def add_leakage_diagnostic_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Reproduce ORIGINAL leaky rolling columns for audit — NEVER model features."""
    for w in [4, 8]:
        df[f"LEAKY_rate_roll_mean_{w}q"] = (
            df.groupby("HCPCS")["RATE"]
              .transform(lambda s: s.rolling(window=w, min_periods=2).mean())
        )
        df[f"LEAKY_rate_roll_std_{w}q"] = (
            df.groupby("HCPCS")["RATE"]
              .transform(lambda s: s.rolling(window=w, min_periods=2).std())
        )
        df[f"LEAKY_change_freq_{w}q"] = (
            df.groupby("HCPCS")["changed_flag"]
              .transform(lambda s: s.rolling(window=w, min_periods=2).mean())
        )

    def _old_qsc(group: pd.DataFrame) -> pd.DataFrame:
        idx        = np.arange(len(group))
        change_pos = np.where(group["changed_flag"].to_numpy() == 1)[0]
        last_cp    = np.full(len(group), np.nan, dtype=float)
        if len(change_pos) > 0:
            ip    = np.searchsorted(change_pos, idx, side="right") - 1
            valid = ip >= 0
            last_cp[valid] = change_pos[ip[valid]]
        group["LEAKY_quarters_since_change_OLD"] = idx - last_cp
        return group

    df = df.groupby("HCPCS", group_keys=False).apply(_old_qsc)
    return df


def run_leakage_audit(df: pd.DataFrame) -> None:
    """Confirm leakage fix is working by comparing corrected vs leaky at change rows."""
    change_rows = df[df["changed_flag"] == 1].copy()
    n_change    = len(change_rows)
    if n_change == 0:
        print("[Audit] No change rows — cannot run leakage audit.")
        return
    print(f"\n[Leakage Audit] Comparing leaky vs corrected at "
          f"{n_change} change rows (changed_flag==1)")
    for w in [4, 8]:
        leaky_col   = f"LEAKY_rate_roll_mean_{w}q"
        correct_col = f"rate_roll_mean_{w}q_lag1"
        if leaky_col not in change_rows or correct_col not in change_rows:
            continue
        diff      = (change_rows[leaky_col] - change_rows[correct_col]).dropna()
        n_nonzero = int((diff.abs() > 1e-9).sum())
        mean_diff = float(diff.abs().mean())
        print(f"\n  Window {w}q:")
        print(f"    Rows where leaky ≠ corrected : {n_nonzero}/{len(diff)}")
        print(f"    Mean |leaky − corrected|      : {mean_diff:.4f}")
        if n_nonzero == 0:
            print(f"    ⚠ WARNING: No difference — fix may not be working.")
        else:
            print(f"    ✓ Difference confirmed — fix is working correctly.")
    if ("LEAKY_quarters_since_change_OLD" in change_rows.columns
            and "quarters_since_last_change" in change_rows.columns):
        old_zero = int((change_rows["LEAKY_quarters_since_change_OLD"].dropna() == 0).sum())
        new_zero = int((change_rows["quarters_since_last_change"].dropna()      == 0).sum())
        print(f"\n  quarters_since_change at change rows:")
        print(f"    OLD leaky — rows with value 0 : {old_zero}  (these leak the event)")
        print(f"    NEW fixed — rows with value 0 : {new_zero}  (should be 0)")
        if old_zero > 0 and new_zero == 0:
            print(f"    ✓ Fix verified.")
        elif new_zero > 0:
            print(f"    ⚠ WARNING: New version still has zeros — check logic.")


def run_sanity_checks(features: pd.DataFrame) -> None:
    """Quick sanity checks printed to console."""
    tmp = features.dropna(subset=["quarters_since_last_change"]).copy()
    if len(tmp) > 0:
        frac = float(np.mean(
            (tmp["changed_flag"] == 1) & (tmp["quarters_since_last_change"] == 0)
        ))
        print(f"\n[Sanity] P(qslc==0 AND changed_flag==1) = {frac:.6f}  (target: ~0)")
    print(f"\n[Sanity] event_subtype value counts:")
    print(features["event_subtype"].value_counts().to_string())
    n_rep = int(features["repricing_flag"].sum())
    print(f"\n[Sanity] repricing_flag=1 : {n_rep} rows")
    print(f"         Overall prevalence   : {features['changed_flag'].mean():.4f}")
    prev_pos = features.loc[features["prev_rate"] > 0, "changed_flag"]
    print(f"         Repricing prevalence : {prev_pos.mean():.4f}  (RATE_lag1>0 subpop)")
    tp = int(((features["RATE_lag1"] == 0) & (features["changed_flag"] == 1)).sum())
    fp = int(((features["RATE_lag1"] == 0) & (features["changed_flag"] == 0)).sum())
    fn = int(((features["RATE_lag1"] >  0) & (features["changed_flag"] == 1)).sum())
    if (tp + fp) > 0 and (tp + fn) > 0:
        prec = tp / (tp + fp)
        rec  = tp / (tp + fn)
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        print(f"\n[Sanity] Trivial rule (predict change if RATE_lag1==0):")
        print(f"         Precision={prec:.3f}  Recall={rec:.3f}  F1={f1:.3f}")
        print(f"         (Full RF F1≈0.845 — gap is the ML contribution)")


# =============================================================================
# NEW ADDITIONS — STRUCTURED FEATURE EXTRACTION
# =============================================================================

def _classify_code_category(desc: str) -> str:
    """
    NEW-2: Classify HCPCS code into category from SHORTDESC keywords.
    Returns string category name.
    Priority order matters — oncology check after genomic to avoid
    misclassifying "Onc ... dna" as oncology when it is genomic.
    """
    if pd.isna(desc):
        return "other"
    d = desc.lower()
    # Genomic first — most specific and highest-magnitude category
    if re.search(r"\bdna\b|genom|sequenc|\bsnp\b|\brna\b|\bngs\b|loci\b", d):
        return "genomic"
    if re.search(r"onc[o]?|cancer|tumor|malig|neoplasm", d):
        return "oncology"
    if re.search(r"\bdrug\b|\brx\b|toxic|monitor|lc-ms|chromatog", d):
        return "drug_monitoring"
    if re.search(r"\bblood\b|\brbc\b|hema|platelet|erythro", d):
        return "hematology"
    if re.search(r"protein|assay|biochem|enzyme", d):
        return "protein_assay"
    if re.search(r"infect|virus|bacter|covid|sars|flu\b", d):
        return "infectious"
    return "other"


def _extract_gene_count(text: str) -> float:
    """
    NEW-3: Extract number of genes/analytes/loci/markers from EXTENDED_LONGDESC.
    Returns count as float, or NaN if not found.

    Examples matched:
      "35 antigens from 11 blood groups"  → 35
      "523 single nucleotide polymorphisms" → 523
      "30,000 dna loci"                    → 30000
      "five proteins"                      → 5  (word-to-number)
      "ten biochemical assays"             → 10
    """
    if pd.isna(text):
        return np.nan
    t = str(text).lower()

    # Remove commas from numbers like 30,000
    t = re.sub(r'(\d),(\d)', r'\1\2', t)

    # Direct numeric patterns: "523 genes", "35 antigens", "30000 loci"
    m = re.search(
        r'(\d+)\s*(?:gene|snp|loci|locus|marker|analyte|antigen|'
        r'protein|variant|allele|mutation|target|assay|biomarker)',
        t
    )
    if m:
        return float(m.group(1))

    # Word numbers for small counts
    word_nums = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
        "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
        "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
        "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
        "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
        "ninety": 90, "hundred": 100,
    }
    for word, num in word_nums.items():
        if re.search(
            rf'\b{word}\b\s*(?:gene|snp|loci|marker|analyte|antigen|'
            rf'protein|variant|assay|biochem)',
            t
        ):
            return float(num)

    return np.nan


def _classify_specimen(text: str) -> str:
    """
    NEW-5: Extract biological specimen type from EXTENDED_LONGDESC.
    Returns string category.
    """
    if pd.isna(text):
        return "other"
    t = str(text).lower()
    if re.search(r'\bserum\b|\bblood\b|\bplasma\b|\bwhole blood\b', t):
        return "blood"
    if re.search(r'\burine\b|\burinary\b', t):
        return "urine"
    if re.search(r'\btissue\b|\bbiopsy\b|\btumor\b|\bformalin\b|\bffpe\b', t):
        return "tissue"
    if re.search(r'\bsaliva\b|\bbuccal\b|\bswab\b|\boral\b', t):
        return "saliva"
    if re.search(r'\bcerebrospinal\b|\bcsf\b', t):
        return "csf"
    return "other"


def _has_algorithm(text: str) -> int:
    """
    NEW-6: Returns 1 if test reports results as algorithm/score/classifier.
    Algorithm-based tests tend to have higher CMS reimbursement.
    """
    if pd.isna(text):
        return 0
    t = str(text).lower()
    return int(bool(re.search(
        r'algorithm|score\b|classifier|nomogram|likelihood|risk score|'
        r'prognostic|reported as a', t
    )))


def _encode_hcpcs_prefix(hcpcs: str) -> int:
    """
    NEW-4: Encode HCPCS code family from first 2 characters.
    Groups: 0x (new molecular) = 0, 8x (pathology/lab) = 1,
            G0 (Medicare benefit) = 2, Px (blood products) = 3,
            Qx (Medicare temp) = 4, other numeric = 5, other = 6
    """
    if pd.isna(hcpcs) or len(str(hcpcs)) < 1:
        return 6
    h = str(hcpcs).upper()
    if h.startswith("0"):
        return 0   # new molecular/genomic/proprietary lab tests
    if h[0].isdigit() and h[0] in "89":
        return 1   # pathology, lab (8xxxx)
    if h[0].isdigit() and h[0] in "1234567":
        return 2   # established lab/clinical tests
    if h.startswith("G"):
        return 3   # Medicare benefit policy codes
    if h.startswith("P"):
        return 4   # blood products
    if h.startswith("Q"):
        return 5   # temporary Medicare codes
    return 6       # other (U-codes, etc.)


def add_structured_text_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add all structured text-derived features (NEW-1 through NEW-6).

    These are computed once per HCPCS code (not per quarter) because
    the description and code structure do not change over time.
    The features are then merged back to all rows for that code.

    This approach ensures:
    - No quarterly variation in these features (correct — code category
      doesn't change between quarters)
    - Efficient computation (categorize once per unique code)
    - Correct application to all rows including non-change rows

    Leakage note: These features describe WHAT the test is, not WHAT
    the rate is. They are safe to use at prediction time because code
    descriptions are published before the rate is set.
    """
    print("\n[NEW] Building structured text features ...")

    # ── Work at the HCPCS level — descriptions don't change by quarter ────────
    # Use the most recent description for each code
    desc_source_col = None
    for col in ["EXTENDED_LONGDESC", "EXTENDEDLONGDESC", "extended_longdesc"]:
        if col in df.columns:
            desc_source_col = col
            break

    short_source_col = None
    for col in ["SHORTDESC", "shortdesc"]:
        if col in df.columns:
            short_source_col = col
            break

    if short_source_col is None and desc_source_col is None:
        print("  [WARN] No description columns found — skipping text features.")
        print("         Ensure clfs_master_long.csv includes SHORTDESC and EXTENDED_LONGDESC.")
        # Add zero-filled placeholders so downstream pipeline still works
        df["is_activation"]       = (df["prev_rate"] == 0).astype(int)
        df["code_category_encoded"] = CATEGORY_MAP["other"]
        df["gene_count_log"]      = 0.0
        df["hcpcs_prefix_encoded"]= df["HCPCS"].apply(_encode_hcpcs_prefix)
        df["specimen_type_encoded"]= SPECIMEN_MAP["other"]
        df["reports_algorithm"]   = 0
        return df

    # Deduplicate to one row per HCPCS for efficient processing
    hcpcs_col = "HCPCS"
    dedup_cols = [hcpcs_col]
    if short_source_col:
        dedup_cols.append(short_source_col)
    if desc_source_col:
        dedup_cols.append(desc_source_col)

    code_df = df[dedup_cols].drop_duplicates(subset=[hcpcs_col]).copy()

    # ── NEW-2: Code category from SHORTDESC ───────────────────────────────────
    if short_source_col:
        code_df["_cat_str"] = code_df[short_source_col].apply(_classify_code_category)
        n_by_cat = code_df["_cat_str"].value_counts()
        print(f"  code_category distribution across {len(code_df)} unique codes:")
        for cat, n in n_by_cat.items():
            print(f"    {cat:20s}: {n}")
    else:
        code_df["_cat_str"] = "other"

    code_df["code_category_encoded"] = code_df["_cat_str"].map(CATEGORY_MAP).fillna(
        CATEGORY_MAP["other"]
    ).astype(int)

    # ── NEW-3: Gene count from EXTENDED_LONGDESC ──────────────────────────────
    if desc_source_col:
        code_df["_raw_gene_count"] = code_df[desc_source_col].apply(_extract_gene_count)
        n_found = code_df["_raw_gene_count"].notna().sum()
        print(f"  gene_count extracted for {n_found}/{len(code_df)} codes")
        if n_found > 0:
            sample = code_df[code_df["_raw_gene_count"].notna()][
                [hcpcs_col, "_raw_gene_count", short_source_col if short_source_col else hcpcs_col]
            ].head(5)
            print(f"  Sample gene counts:")
            print(f"  {sample.to_string(index=False)}")
    else:
        code_df["_raw_gene_count"] = np.nan

    # log1p transform; NaN → 0 (no gene count info = treat as unknown/small)
    code_df["gene_count_log"] = np.log1p(
        code_df["_raw_gene_count"].fillna(0)
    )

    # ── NEW-5: Specimen type from EXTENDED_LONGDESC ───────────────────────────
    if desc_source_col:
        code_df["_spec_str"] = code_df[desc_source_col].apply(_classify_specimen)
        spec_dist = code_df["_spec_str"].value_counts()
        print(f"  specimen_type distribution:")
        for spec, n in spec_dist.items():
            print(f"    {spec:10s}: {n}")
    else:
        code_df["_spec_str"] = "other"

    code_df["specimen_type_encoded"] = code_df["_spec_str"].map(SPECIMEN_MAP).fillna(
        SPECIMEN_MAP["other"]
    ).astype(int)

    # ── NEW-6: Reports algorithm ──────────────────────────────────────────────
    if desc_source_col:
        code_df["reports_algorithm"] = code_df[desc_source_col].apply(
            _has_algorithm
        )
        n_algo = code_df["reports_algorithm"].sum()
        print(f"  reports_algorithm = 1 for {n_algo}/{len(code_df)} codes")
    else:
        code_df["reports_algorithm"] = 0

    # ── NEW-4: HCPCS prefix ───────────────────────────────────────────────────
    code_df["hcpcs_prefix_encoded"] = code_df[hcpcs_col].apply(_encode_hcpcs_prefix)
    prefix_dist = code_df["hcpcs_prefix_encoded"].value_counts().sort_index()
    print(f"  hcpcs_prefix_encoded distribution: {prefix_dist.to_dict()}")

    # ── Merge back to full df ─────────────────────────────────────────────────
    merge_cols = [
        hcpcs_col, "code_category_encoded", "gene_count_log",
        "hcpcs_prefix_encoded", "specimen_type_encoded", "reports_algorithm",
    ]
    df = df.merge(
        code_df[merge_cols],
        on=hcpcs_col, how="left"
    )

    # ── NEW-1: is_activation (row-level, not code-level) ─────────────────────
    # Must be computed per-row using RATE_lag1 (which varies by quarter)
    # This must be done AFTER lag features are added
    if "RATE_lag1" in df.columns:
        df["is_activation"] = (df["RATE_lag1"] == 0).astype(int)
        n_act = df["is_activation"].sum()
        print(f"  is_activation = 1 for {n_act:,} rows ({100*n_act/len(df):.1f}%)")
    else:
        print("  [WARN] RATE_lag1 not found — is_activation set to 0. "
              "Run add_lag_features() before add_structured_text_features().")
        df["is_activation"] = 0

    print("\n  [NEW features] Spearman correlation with |change_abs| on change rows:")
    change_mask = (df["changed_flag"] == 1) & (df["change_abs"].notna())
    if change_mask.sum() > 5:
        from scipy import stats as _stats
        y_abs = df.loc[change_mask, "change_abs"].abs().to_numpy()
        new_feats = ["is_activation", "code_category_encoded", "gene_count_log",
                     "hcpcs_prefix_encoded", "specimen_type_encoded", "reports_algorithm"]
        for feat in new_feats:
            if feat in df.columns:
                x = df.loc[change_mask, feat].to_numpy()
                if np.std(x) > 0:
                    r, p = _stats.spearmanr(x, y_abs)
                    print(f"    {feat:30s}: r={r:+.3f}  p={p:.4f}")

    return df


# =============================================================================
# NLP EMBEDDING FEATURES  (optional — sensitivity analysis only)
# =============================================================================

def add_nlp_embedding_features(
    df: pd.DataFrame,
    desc_col: str,
) -> pd.DataFrame:
    """
    NEW-7: Add PCA-reduced SentenceTransformer embeddings of EXTENDED_LONGDESC.

    This is a SENSITIVITY ANALYSIS feature — it produces a separate output file
    clfs_features_with_embeddings.csv. The primary analysis uses clfs_features.csv
    which contains only structured features.

    Design:
    - One embedding per unique HCPCS code (descriptions don't change quarterly)
    - Embeddings reduced via PCA to N_EMBED_COMPONENTS dimensions
    - PCA fit on the full code set (not per split) — this is acceptable because
      we are encoding the DESCRIPTION of what the test is, not any outcome or rate
    - Components saved as embed_pc1 .. embed_pc{N_EMBED_COMPONENTS}

    Requires: pip install sentence-transformers
    """
    try:
        from sentence_transformers import SentenceTransformer
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        print("\n[NLP] sentence-transformers not installed.")
        print("      Run: pip install sentence-transformers")
        print("      Skipping embedding features.")
        return df

    print(f"\n[NLP] Building SentenceTransformer embeddings ...")
    print(f"      Model  : {EMBED_MODEL_NAME}")
    print(f"      PCA    : {N_EMBED_COMPONENTS} components")
    print(f"      Column : {desc_col}")

    # Deduplicate — encode once per unique HCPCS
    code_df = df[["HCPCS", desc_col]].drop_duplicates(subset=["HCPCS"]).copy()

    # Fill NaN descriptions with empty string (model handles it gracefully)
    texts = code_df[desc_col].fillna("").tolist()

    print(f"      Encoding {len(texts)} unique descriptions ...")
    model = SentenceTransformer(EMBED_MODEL_NAME)
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    print(f"      Raw embedding shape: {embeddings.shape}")

    # Scale before PCA
    scaler = StandardScaler()
    embeddings_scaled = scaler.fit_transform(embeddings)

    # PCA reduction
    n_components = min(N_EMBED_COMPONENTS, embeddings_scaled.shape[1],
                       embeddings_scaled.shape[0] - 1)
    pca = PCA(n_components=n_components, random_state=42)
    pca_components = pca.fit_transform(embeddings_scaled)

    explained = pca.explained_variance_ratio_.cumsum()[-1]
    print(f"      PCA {n_components} components explain "
          f"{100*explained:.1f}% of embedding variance")

    # Attach to code_df
    embed_cols = [f"embed_pc{i+1}" for i in range(n_components)]
    embed_df = pd.DataFrame(pca_components, columns=embed_cols)
    code_df = pd.concat(
        [code_df[["HCPCS"]].reset_index(drop=True),
         embed_df.reset_index(drop=True)],
        axis=1,
    )

    # Merge back to full df
    df = df.merge(code_df, on="HCPCS", how="left")
    print(f"      Added {n_components} embedding PCA columns to dataframe.")
    return df


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    script_dir  = Path(__file__).resolve().parent
    in_path     = script_dir / INPUT_FILE
    out_path    = script_dir / OUTPUT_FILE
    out_path_nq = script_dir / OUTPUT_FILE_NO_QUARTER
    out_path_em = script_dir / OUTPUT_FILE_EMBED

    if not in_path.exists():
        raise FileNotFoundError(f"Input file not found: {in_path}")

    # ── [1] Load ──────────────────────────────────────────────────────────────
    print(f"[1] Loading {in_path} ...")
    df = pd.read_csv(in_path)
    print(f"    Raw rows: {len(df):,}   Cols: {len(df.columns)}")

    # ── Validate required columns ─────────────────────────────────────────────
    required = ["HCPCS", "YEAR", "QUARTER", "RATE"]
    missing  = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["YEAR"]    = pd.to_numeric(df["YEAR"],    errors="coerce")
    df["QUARTER"] = pd.to_numeric(df["QUARTER"], errors="coerce")
    df["RATE"]    = pd.to_numeric(df["RATE"],    errors="coerce")

    df = df[df["HCPCS"].notna()].copy()
    df = df[df["YEAR"].notna() & df["QUARTER"].notna()].copy()

    if DROP_MISSING_RATE:
        n_before = len(df)
        df       = df[df["RATE"].notna()].copy()
        print(f"    Dropped {n_before - len(df):,} rows with missing RATE.")

    # ── [2] Time index ────────────────────────────────────────────────────────
    df["Q_INDEX"] = quarter_index(df["YEAR"], df["QUARTER"])
    if "YEAR_QUARTER" not in df.columns:
        df["YEAR_QUARTER"] = (
            df["YEAR"].astype(int).astype(str)
            + "_Q"
            + df["QUARTER"].astype(int).astype(str)
        )
    for col in ["MOD", "INDICATOR"]:
        if col not in df.columns:
            df[col] = pd.NA

    # ── [3] Sort ──────────────────────────────────────────────────────────────
    df = df.sort_values(["HCPCS", "Q_INDEX"]).reset_index(drop=True)

    # ── [4] Target derivation ─────────────────────────────────────────────────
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

    # ── [5] Code age ──────────────────────────────────────────────────────────
    df["code_age_quarters"] = (
        df["Q_INDEX"] - df.groupby("HCPCS")["Q_INDEX"].transform("min")
    )

    # ── [6] Option A subtype labels ───────────────────────────────────────────
    print("[6] Adding Option A event subtype labels ...")
    df = add_option_a_subtypes(df)

    # ── [7] Lag features (LEAK-FIX-4) ────────────────────────────────────────
    print("[7] Building lag features ...")
    df = add_lag_features(df)

    # ── [8] Rolling features on lagged series (LEAK-FIX-1 / FIX-2) ──────────
    print("[8] Building rolling features (lagged — no leakage) ...")
    df = add_rolling_features(df, ROLL_WINDOWS)

    # ── [9] Quarters since last change (LEAK-FIX-3) ──────────────────────────
    print("[9] Building quarters_since_last_change ...")
    df = add_quarters_since_change(df)

    # ── [10] NEW: Structured text features ───────────────────────────────────
    # Must come AFTER add_lag_features so RATE_lag1 exists for is_activation
    print("[10] Building structured text features (NEW-1 through NEW-6) ...")
    df = add_structured_text_features(df)

    # ── [11] Leaky audit columns ──────────────────────────────────────────────
    print("[11] Building leaky diagnostic columns (audit only) ...")
    df = add_leakage_diagnostic_cols(df)

    # ── [12] Leakage audit ────────────────────────────────────────────────────
    print("[12] Running leakage audit ...")
    run_leakage_audit(df)

    # ── [13] Drop codes with too few quarters ─────────────────────────────────
    code_counts  = df.groupby("HCPCS")["Q_INDEX"].count()
    valid_codes  = code_counts[code_counts >= MIN_QUARTERS].index
    n_dropped    = df["HCPCS"].nunique() - len(valid_codes)
    if n_dropped > 0:
        print(f"\n[13] Dropping {n_dropped} HCPCS code(s) with < {MIN_QUARTERS} quarters.")
    df = df[df["HCPCS"].isin(valid_codes)].copy()

    # ── [14] Drop first-quarter rows (no lag history) ─────────────────────────
    n_before = len(df)
    df       = df[df["RATE_lag1"].notna()].copy()
    print(f"\n[14] Dropped {n_before - len(df):,} rows with no lag history "
          f"(first quarter per HCPCS).")

    # ── [15] Define output column sets ───────────────────────────────────────
    id_cols = ["HCPCS", "YEAR", "QUARTER", "YEAR_QUARTER", "Q_INDEX"]

    target_cols = [
        "RATE", "prev_rate", "change_abs", "change_pct", "changed_flag",
        "event_subtype", "repricing_flag",
    ]

    leaky_cols = [c for c in df.columns if c.startswith("LEAKY_")]

    # Original 12 safe features
    original_safe_feature_cols = [
        "YEAR",
        "QUARTER",
        "code_age_quarters",
        "RATE_lag1",
        "changed_flag_lag1",
        "quarters_since_last_change",
    ]
    for w in ROLL_WINDOWS:
        original_safe_feature_cols += [
            f"rate_roll_mean_{w}q_lag1",
            f"rate_roll_std_{w}q_lag1",
            f"change_freq_{w}q_lag1",
        ]

    # New structured text features (NEW-1 through NEW-6)
    new_structured_cols = [
        "is_activation",           # NEW-1
        "code_category_encoded",   # NEW-2
        "gene_count_log",          # NEW-3
        "hcpcs_prefix_encoded",    # NEW-4
        "specimen_type_encoded",   # NEW-5
        "reports_algorithm",       # NEW-6
    ]
    new_structured_cols = [c for c in new_structured_cols if c in df.columns]

    safe_feature_cols = original_safe_feature_cols + new_structured_cols

    missing_safe = [c for c in safe_feature_cols if c not in df.columns]
    if missing_safe:
        print(f"[WARN] Missing expected safe features: {missing_safe}")
        safe_feature_cols = [c for c in safe_feature_cols if c in df.columns]

    print(f"\n[15] Safe model features ({len(safe_feature_cols)}):")
    print(f"     Original : {len(original_safe_feature_cols)}")
    print(f"     New      : {len(new_structured_cols)}")
    for c in safe_feature_cols:
        tag = " ← NEW" if c in new_structured_cols else ""
        print(f"    ✓  {c}{tag}")
    print(f"\n    Target/audit cols  : {target_cols}")
    print(f"    Leaky audit cols   : {leaky_cols}")

    # ── [16] Assemble and save primary output ─────────────────────────────────
    all_output_cols = (
        id_cols
        + [c for c in target_cols       if c in df.columns]
        + [c for c in safe_feature_cols if c not in id_cols and c in df.columns]
        + [c for c in ["MOD", "INDICATOR"] if c in df.columns]
        + [c for c in leaky_cols        if c in df.columns]
    )
    seen = set()
    all_output_cols = [
        c for c in all_output_cols
        if c in df.columns and not (c in seen or seen.add(c))
    ]

    features = df[all_output_cols].copy()
    features.to_csv(out_path, index=False)
    print(f"\n[16] Saved primary features: {out_path}")

    # Ablation file — YEAR and QUARTER removed
    ablation_cols = [c for c in all_output_cols if c not in ("YEAR", "QUARTER")]
    df[ablation_cols].to_csv(out_path_nq, index=False)
    print(f"     Saved ablation features: {out_path_nq}")

    # ── [17] Optional NLP embedding output ────────────────────────────────────
    if ENABLE_NLP_EMBEDDINGS:
        desc_col = None
        for col in ["EXTENDED_LONGDESC", "EXTENDEDLONGDESC"]:
            if col in df.columns:
                desc_col = col
                break
        if desc_col:
            print(f"\n[17] Building NLP embedding features ...")
            df_embed = add_nlp_embedding_features(df.copy(), desc_col)
            embed_cols = [c for c in df_embed.columns if c.startswith("embed_pc")]
            if embed_cols:
                embed_output_cols = all_output_cols + embed_cols
                df_embed[embed_output_cols].to_csv(out_path_em, index=False)
                print(f"     Saved embedding features: {out_path_em}")
                print(f"     ({len(embed_cols)} PCA components added)")
            else:
                print("     [WARN] No embedding columns generated — check install.")
        else:
            print("\n[17] Skipping NLP embeddings — EXTENDED_LONGDESC not in data.")
    else:
        print(f"\n[17] NLP embeddings disabled (ENABLE_NLP_EMBEDDINGS=False).")
        print(f"     To enable: set ENABLE_NLP_EMBEDDINGS = True")
        print(f"     Requires : pip install sentence-transformers")

    # ── [18] Sanity checks ────────────────────────────────────────────────────
    print("\n[18] Running sanity checks ...")
    run_sanity_checks(features)

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print("✅  Script 1a complete.")
    print(f"    Input              : {in_path}")
    print(f"    Primary output     : {out_path}")
    print(f"    Ablation output    : {out_path_nq}  (YEAR + QUARTER removed)")
    if ENABLE_NLP_EMBEDDINGS:
        print(f"    Embedding output   : {out_path_em}  (NLP sensitivity)")
    print(f"    Rows               : {len(features):,}")
    print(f"    Total cols         : {len(features.columns)}")
    print(f"    Original features  : {len(original_safe_feature_cols)}")
    print(f"    New features       : {len(new_structured_cols)}")
    print(f"    Total safe features: {len(safe_feature_cols)}")
    print(f"    Prevalence         : {features['changed_flag'].mean():.4f} "
          f"({int(features['changed_flag'].sum())} positives)")
    print(f"\n    Preview (first 5 rows):")
    preview = id_cols[:3] + ["changed_flag", "event_subtype"] + safe_feature_cols[:4]
    preview = [c for c in preview if c in features.columns]
    print(features[preview].head(5).to_string(index=False))
    print(f"{'='*65}")


if __name__ == "__main__":
    main()