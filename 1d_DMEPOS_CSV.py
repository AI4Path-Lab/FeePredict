"""
Build DMEPOS master-long file from multiple DMEPOS* CSVs.

Expected input examples (any folder under the project):
    DMEPOS24_JAN.csv
    DMEPOS24_APR.csv
    DMEPOS24_JUL.csv
    DMEPOS24_OCT.csv
    DMEPOS25_JAN.csv
    DMEPOS25_APR.csv
    DMEPOS25_JUL.csv
    DMEPOS25_OCT.csv
    DMEPOS26_JAN.csv

For each file we:
  - Parse YEAR and QUARTER from the filename
  - Read the header row at line 7 (0-based index 6)
  - Keep HCPCS, Mod, Mod2, JURIS, CATG, Ceiling, Floor, Description
  - Melt all columns like 'AZ (NR)' and 'AZ (R)' into:
        STATE, RURAL_FLAG, RATE
  - Add YEAR, QUARTER, YEAR_QUARTER, FEE_SCHEDULE = 'DMEPOS'

Output:
    dmepos_master_long.csv
"""

import os
import re
import glob
import pandas as pd

# 1) Config
# =========

# Project root (where this script lives)
BASE_DIR = os.path.dirname(__file__)

# We will search *recursively* for DMEPOS*.csv under BASE_DIR
SEARCH_PATTERN = os.path.join(BASE_DIR, "**", "DMEPOS*.csv")

OUT_CSV = os.path.join(BASE_DIR, "dmepos_master_long.csv")

# month -> quarter map
MONTH_TO_Q = {"JAN": 1, "APR": 2, "JUL": 3, "OCT": 4}


# 2) Helpers
# ==========

def parse_year_quarter_dmepos(fname: str):
    """
    Infer YEAR and QUARTER from a filename like 'DMEPOS24_JAN.csv'.
    Returns (year, quarter).
    """
    base = os.path.basename(fname)

    m = re.search(r"DMEPOS(\d{2,4})_(JAN|APR|JUL|OCT)", base, re.IGNORECASE)
    if not m:
        raise ValueError(f"Could not parse YEAR/QUARTER from filename: {base}")

    y_str, month_token = m.groups()
    # 2-digit or 4-digit year support
    year = 2000 + int(y_str) if len(y_str) == 2 else int(y_str)
    month_token = month_token.upper()
    quarter = MONTH_TO_Q.get(month_token)

    if quarter is None:
        raise ValueError(f"Unknown month token in filename: {base}")

    return year, quarter


def load_dmepos_file(path: str) -> pd.DataFrame:
    """
    Load a single DMEPOS file, extract header from row 7, and melt
    state columns into long format.

    Returns a DataFrame with columns (superset):
        FEE_SCHEDULE, YEAR, QUARTER, YEAR_QUARTER,
        HCPCS, Mod, Mod2, JURIS, CATG, Ceiling, Floor, Description,
        STATE, RURAL_FLAG, RATE
    """
    # Read using header at line 7 (0-index 6)
    df = pd.read_csv(
        path,
        header=6,
        dtype=str,
        low_memory=False
    )

    # Trim whitespace in column names
    df.columns = [c.strip() for c in df.columns]

    # Basic ID columns present in your file
    id_candidates = [
        "HCPCS",
        "Mod",
        "Mod2",
        "JURIS",
        "CATG",
        "Ceiling",
        "Floor",
        "Description",
    ]
    id_cols = [c for c in id_candidates if c in df.columns]

    # Detect state columns of form "AZ (NR)" / "AZ (R)" etc.
    state_cols = [
        c for c in df.columns
        if re.match(r"^[A-Z]{2} \((NR|R)\)$", c)
    ]

    if len(state_cols) == 0:
        raise ValueError(
            f"No state columns of the form 'AZ (NR)'/'AZ (R)' found in {os.path.basename(path)}"
        )

    # Melt wide → long over states
    long_df = df.melt(
        id_vars=id_cols,
        value_vars=state_cols,
        var_name="STATE_RFLAG",
        value_name="RATE"
    )

    # Drop rows with missing or empty RATE
    long_df["RATE"] = long_df["RATE"].astype(str).str.strip()
    long_df = long_df[long_df["RATE"].notna() & (long_df["RATE"] != "")].copy()

    # Parse STATE and RURAL_FLAG from "STATE_RFLAG" like "AZ (NR)"
    long_df["STATE"] = long_df["STATE_RFLAG"].str.slice(0, 2)
    long_df["RURAL_FLAG"] = long_df["STATE_RFLAG"].str.extract(r"\((NR|R)\)", expand=False)

    # Add YEAR / QUARTER / YEAR_QUARTER / FEE_SCHEDULE
    year, quarter = parse_year_quarter_dmepos(path)
    long_df["YEAR"] = year
    long_df["QUARTER"] = quarter
    long_df["YEAR_QUARTER"] = (
        long_df["YEAR"].astype(str)
        + "Q"
        + long_df["QUARTER"].astype(str)
    )
    long_df["FEE_SCHEDULE"] = "DMEPOS"

    # Clean up and reorder columns a bit
    cols_order = [
        "FEE_SCHEDULE",
        "YEAR",
        "QUARTER",
        "YEAR_QUARTER",
        "HCPCS",
        "Mod",
        "Mod2",
        "JURIS",
        "CATG",
        "STATE",
        "RURAL_FLAG",
        "Ceiling",
        "Floor",
        "RATE",
        "Description",
    ]
    # Keep only those that actually exist
    cols_order = [c for c in cols_order if c in long_df.columns]
    other_cols = [c for c in long_df.columns if c not in cols_order and c != "STATE_RFLAG"]

    # Drop helper col
    long_df = long_df.drop(columns=["STATE_RFLAG"])

    long_df = long_df[cols_order + other_cols]

    return long_df


# 3) Main merge logic
# ===================

if __name__ == "__main__":
    print("Building DMEPOS master-long CSV")
    print(f"Base dir: {BASE_DIR}")
    print(f"Output  : {OUT_CSV}")

    all_paths = sorted(glob.glob(SEARCH_PATTERN, recursive=True))

    if not all_paths:
        raise FileNotFoundError(
            f"No DMEPOS*.csv files found under {BASE_DIR}. "
            "Make sure your quarter files (DMEPOS24_JAN.csv, etc.) "
            "are somewhere in this project folder."
        )

    print("Found input files:")
    for p in all_paths:
        print("  -", os.path.relpath(p, BASE_DIR))

    frames = []
    for path in all_paths:
        print(f"\nProcessing {os.path.basename(path)} ...")
        df_long = load_dmepos_file(path)
        print(f"  Rows after melt: {len(df_long):,}")
        frames.append(df_long)

    dmepos_master = pd.concat(frames, ignore_index=True)

    # Coerce some numeric fields
    for col in ["RATE", "Ceiling", "Floor"]:
        if col in dmepos_master.columns:
            dmepos_master[col] = pd.to_numeric(dmepos_master[col], errors="coerce")

    dmepos_master.to_csv(OUT_CSV, index=False)
    print(f"\nWrote {len(dmepos_master):,} rows to {os.path.basename(OUT_CSV)}")
