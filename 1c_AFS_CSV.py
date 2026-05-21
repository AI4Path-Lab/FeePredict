"""
Build AFS master file from AFS 2024–2026 CSVs.

Folder structure expected:

AI4PATH_Project_Data_CSV/
├── AFS_2024_2026/
│   ├── AFS2024_PUF.csv       (name can vary, must contain '2024')
│   ├── AFS2025_PUF_ext.csv   (name can vary, must contain '2025')
│   └── AFS2026_PUF.csv       (name can vary, must contain '2026')
├── AFS_CSV.py
├── pfs_master_long.csv
├── clfs_master_long.csv
└── ...

Output:
    afs_master_long.csv  (saved in AI4PATH_Project_Data_CSV)
"""

import os
import re
import pandas as pd

# ============================
# 1) config
# ============================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "AFS_2024_2026")   # <--- your folder
OUT_CSV = "afs_master_long.csv"
OUT_PATH = os.path.join(BASE_DIR, OUT_CSV)


# ============================
# 2) helpers
# ============================

def infer_year_from_filename(fname: str) -> int:
    """
    Infer a 4-digit year (20xx) from the filename.
    """
    m = re.search(r"20\d{2}", fname)
    if not m:
        raise ValueError(f"Could not infer YEAR from filename: {fname}")
    return int(m.group(0))


def load_afs_file(path: str) -> pd.DataFrame:
    """
    Load a single AFS CSV and standardize columns.
    """
    df = pd.read_csv(path, low_memory=False)

    # Standardize column names: UPPER + underscores
    df.columns = (
        df.columns
        .str.upper()
        .str.strip()
        .str.replace(" ", "_")
    )

    # Add YEAR from filename
    fname = os.path.basename(path)
    year = infer_year_from_filename(fname)
    df["YEAR"] = year

    # Tag fee schedule
    df["FEE_SCHEDULE"] = "AFS"

    return df


# ============================
# 3) check folder & list files
# ============================

if not os.path.isdir(RAW_DIR):
    raise FileNotFoundError(
        f"AFS folder not found: {RAW_DIR}\n"
        f"Make sure the folder is named exactly 'AFS_2024_2026' "
        f"and lives in {BASE_DIR}."
    )

all_files = os.listdir(RAW_DIR)
afs_files = [
    f for f in all_files
    if f.lower().endswith(".csv") and f.upper().startswith("AFS")
]

if not afs_files:
    raise FileNotFoundError(
        f"No AFS*.csv files found in {RAW_DIR}.\n"
        f"Current files: {all_files}"
    )

print("AFS files found in 'AFS_2024_2026':")
for f in sorted(afs_files):
    print("  -", f)

# ============================
# 4) load and merge
# ============================

frames = []
for fname in sorted(afs_files):
    path = os.path.join(RAW_DIR, fname)
    print(f"Processing: {fname}")
    frames.append(load_afs_file(path))

afs_master = pd.concat(frames, ignore_index=True, sort=False)

# ============================
# 5) optional numeric coercion
# ============================

for col in [
    "PAYMENT_AMOUNT",
    "BASE_RATE",
    "MILEAGE_RATE",
    "URBAN_RATE",
    "RURAL_RATE",
]:
    if col in afs_master.columns:
        afs_master[col] = pd.to_numeric(afs_master[col], errors="coerce")

# ============================
# 6) sort for panel structure
# ============================

sort_cols = [c for c in ["HCPCS_CODE", "ZIP_CODE", "YEAR"] if c in afs_master.columns]
if sort_cols:
    afs_master = afs_master.sort_values(sort_cols)

# ============================
# 7) save
# ============================

afs_master.to_csv(OUT_PATH, index=False)

print(f"\n✅ Wrote {len(afs_master):,} rows to {OUT_PATH}")
