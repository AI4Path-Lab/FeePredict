"""
Build PFS master file from multiple PPRRVU* CSVs.

Expected input examples:
    PPRRVU24_JAN.csv
    PPRRVU24_APR.csv
    PPRRVU24_JUL.csv
    PPRRVU24_OCT.csv
    PPRRVU25_JAN.csv
    PPRRVU25_APR.csv
    PPRRVU2025_Jul.csv
    PPRRVU2025_Oct.csv
    PPRRVU2026_Jan_nonQPP.csv
"""

import os
import re
import glob
import pandas as pd

# 1) config
# =========

# folder where all PPRRVU*.csv live
# (this is the folder you showed in the screenshot)
BASE_DIR = os.path.dirname(__file__)
RAW_DIR = os.path.join(BASE_DIR, "PFS 2024-2026")  # <-- important

OUT_CSV = "pfs_master_long.csv"

# month -> quarter map
MONTH_TO_Q = {"JAN": 1, "APR": 2, "JUL": 3, "OCT": 4}


# 2) helpers
# ==========

def parse_year_quarter(fname: str):
    """Infer YEAR and QUARTER from filename."""
    base = os.path.basename(fname)

    # grab digits after 'PPRRVU'
    m = re.search(r"PPRRVU(\d{2,4})", base)
    year = None
    if m:
        y = m.group(1)
        year = 2000 + int(y) if len(y) == 2 else int(y)

    # grab month token
    month_token = None
    for token in ["JAN", "Jan", "APR", "Apr", "JUL", "Jul", "OCT", "Oct"]:
        if token in base:
            month_token = token.upper()[:3]
            break

    q = MONTH_TO_Q.get(month_token)

    if year is None or q is None:
        raise ValueError(f"Could not parse YEAR/QUARTER from filename: {base}")

    return year, q


def load_pfs_file(path: str) -> pd.DataFrame:
    """Load a single PPRRVU file, fix header, keep useful cols, add YEAR/QUARTER."""
    # read raw with no header
    raw = pd.read_csv(
    path,
    header=None,
    dtype=str,
    low_memory=False,
    encoding="latin1",      # or "iso-8859-1"
)

    # row 8 = subheader, row 9 = main header
    sub = raw.iloc[8].fillna("")
    main = raw.iloc[9].fillna("")

    # build combined column names (e.g. 'WORK RVU', 'STATUS CODE', etc.)
    cols = [(a + " " + b).strip() for a, b in zip(sub, main)]

    # data starts at row 10
    df = raw.iloc[10:].copy()
    df.columns = cols
    df = df.loc[:, ~df.columns.duplicated()]

    # drop empty rows
    df = df[df["HCPCS"].notna()]

    # rename the three generic 'PAYMENT AMOUNT' cols
    payment_cols = [c for c in df.columns if c == "PAYMENT AMOUNT"]
    if len(payment_cols) == 3:
        df = df.rename(
            columns={
                payment_cols[0]: "NONFAC_PAYMENT",
                payment_cols[1]: "FACILITY_PAYMENT",
                payment_cols[2]: "OPPS_PAYMENT",
            }
        )

    # parse year / quarter from filename
    year, quarter = parse_year_quarter(path)
    df["YEAR"] = year
    df["QUARTER"] = quarter
    df["YEAR_QUARTER"] = df["YEAR"].astype(str) + "Q" + df["QUARTER"].astype(str)
    df["FEE_SCHEDULE"] = "PFS"

    # columns we actually want to keep
    keep_cols = [
        "FEE_SCHEDULE",
        "YEAR",
        "QUARTER",
        "YEAR_QUARTER",
        "HCPCS",
        "MOD",
        "DESCRIPTION",
        "STATUS CODE",
        "WORK RVU",
        "NON-FAC PE RVU",
        "FACILITY PE RVU",
        "MP RVU",
        "NON-FACILITY TOTAL",
        "FACILITY TOTAL",
        "PCTC IND",
        "GLOB DAYS",
        "MULT PROC",
        "BILAT SURG",
        "ASST SURG",
        "CO- SURG",
        "TEAM SURG",
        "PRIC IND",
        "CONV FACTOR",
        "DIAGNOSTIC PROCEDURES",
        "CALCULATION FLAG",
        "FAMILY INDICATOR",
        "NONFAC_PAYMENT",
        "FACILITY_PAYMENT",
        "OPPS_PAYMENT",
    ]

    # keep intersection (in case some cols are missing)
    keep_cols = [c for c in keep_cols if c in df.columns]

    df = df[keep_cols].reset_index(drop=True)
    return df


# 3) loop over all PPRRVU files and merge
# =======================================

all_paths = sorted(glob.glob(os.path.join(RAW_DIR, "PPRRVU*.csv")))
frames = []

for path in all_paths:
    print(f"Processing: {os.path.basename(path)}")
    frames.append(load_pfs_file(path))

# concat into one master table
pfs_master = pd.concat(frames, ignore_index=True)

# optional: coerce some numeric fields
for col in [
    "WORK RVU",
    "NON-FAC PE RVU",
    "FACILITY PE RVU",
    "MP RVU",
    "NON-FACILITY TOTAL",
    "FACILITY TOTAL",
    "NONFAC_PAYMENT",
    "FACILITY_PAYMENT",
    "OPPS_PAYMENT",
]:
    if col in pfs_master.columns:
        pfs_master[col] = pd.to_numeric(pfs_master[col], errors="coerce")

# save
pfs_master.to_csv(OUT_CSV, index=False)
print(f"\nWrote {len(pfs_master):,} rows to {OUT_CSV}")
