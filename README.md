# FeePredict

FeePredict uses historical Medicare fee schedules to estimate **whether a published rate will change, which way it will move, and by how much**. It supports four schedules and evaluates predictions against observed changes in held-out billing codes or later periods.

Researchers and reimbursement analysts can use FeePredict to study which changes are predictable from prior rates and code characteristics. Separating the three decisions makes it possible to tell whether a model missed a change entirely, predicted the wrong direction, or misjudged its size.

The repository contains Python scripts for data preparation, training, and retrospective evaluation. Supply the fee schedule files separately. The scripts produce metrics, figures, and analysis tables. They do not ship pretrained models or a command for forecasting an unpublished release.

## Choose a schedule

HCPCS stands for Healthcare Common Procedure Coding System. Each schedule uses a different definition of a rate history.

| Schedule | Frequency | Value modeled | Fields used to group observations over time |
| --- | --- | --- | --- |
| Clinical Laboratory Fee Schedule (CLFS) | Quarterly | Laboratory rate (`RATE`) | HCPCS |
| Physician Fee Schedule (PFS) | Quarterly | Non-facility total (`NON-FACILITY TOTAL`) | HCPCS |
| Ambulance Fee Schedule (AFS) | Annual | Urban base rate or urban mileage rate | HCPCS and contractor/carrier |
| Durable Medical Equipment, Prosthetics, Orthotics and Supplies (DMEPOS) | Quarterly | State reimbursement rate | HCPCS, both modifiers, state, and rural status |

**Check the unit before interpreting an error as dollars.** PFS uses the source column `NON-FACILITY TOTAL` directly. When that column contains relative value units, the predicted change and absolute error are also in relative value units. The script does not multiply the target by the conversion factor.

## Installation

Run the commands from the repository root. The core models use scikit-learn and run on a CPU. A GPU or computing cluster is unnecessary. The DMEPOS import expands state columns into rows, so allow extra memory and disk space for that schedule.

```bash
git clone https://github.com/AI4Path-Lab/FeePredict.git
cd FeePredict
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy "pandas>=2.2,<3" scipy scikit-learn matplotlib
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. Python 3.12 and pandas 2.2 are a starting point for the examples. Several scripts rely on pandas 2.x behavior when applying functions to grouped rows.

For optional CLFS text embeddings, install `sentence-transformers` and allow the first run to download `all-MiniLM-L6-v2`. To skip this step, set `ENABLE_NLP_EMBEDDINGS = False` in [2a_CLFS_features.py](2a_CLFS_features.py). The standard CLFS model reads the regular feature table.

## Quick start with CLFS

Place `clfs_master_long.csv` beside the scripts. Use one row per code per quarter, numeric rates without currency symbols, four-digit years, and quarter numbers from 1 through 4.

```csv
HCPCS,YEAR,QUARTER,RATE
A0001,2024,1,25.00
A0001,2024,2,25.00
A0001,2024,3,27.50
A0001,2024,4,26.00
```

These illustrative rows show the format. Training requires many distinct codes, multiple periods, and examples of both stable and changing rates. Include `SHORTDESC` and `EXTENDED_LONGDESC` for description-based features when available.

```bash
python 2a_CLFS_features.py
python 4a_CLFS_Predictive_Model.py
```

Open [the CLFS model script](4a_CLFS_Predictive_Model.py) to adjust the run settings. After training, start with `clfs_full_pipeline/full_pipeline_summary.csv` for the mean and standard deviation across runs.

**Skip [1a_CLFS_CSV.py](1a_CLFS_CSV.py) for this workflow.** It is an earlier feature builder. It reads an existing master table and writes the same `clfs_features.csv` filename as `2a_CLFS_features.py`. Running it last overwrites the expanded features. The repository has no raw CLFS merger.

<details>
<summary>Try the CLFS workflow without downloading fee schedules</summary>

Save the following as `make_demo.py` in the repository root and run `python make_demo.py` before the two CLFS commands above. It creates 100 fictional codes over 16 quarters and refuses to overwrite an existing master file. Use a fresh checkout to protect existing results.

```python
import csv

with open("clfs_master_long.csv", "x", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["HCPCS", "YEAR", "QUARTER", "RATE"])
    for code in range(100):
        for period in range(16):
            adjustment = period // 3 if code % 2 else -(period // 4)
            writer.writerow([
                f"A{code:04d}", 2022 + period // 4, period % 4 + 1,
                10 + code + adjustment,
            ])
```

The synthetic patterns are deliberately simple. Use the outputs to check installation and file handling only.

</details>

## Run another schedule

Each schedule runs independently. If you already have the corresponding master CSV in the repository root, start with the feature script. The numbered scripts use settings near the top of each file. Run them from the root so that relative input and output paths resolve consistently.

### Physician Fee Schedule

Place quarterly files in `PFS 2024-2026/`. Use names such as `PPRRVU24_JAN.csv` or `PPRRVU2025_Jul.csv`. The importer combines the ninth and tenth CSV rows into column names and reads records from the eleventh row. Preserve both header rows.

```bash
python 1b_PFS_CSV.py
python 2b_PFS_features.py
python 4b_PFS_Predictive_Model.py
```

The first two scripts write `pfs_master_long.csv` and `pfs_features.csv`. The master needs `HCPCS`, `YEAR`, `QUARTER`, and `NON-FACILITY TOTAL`. Retain `WORK RVU`, `NON-FAC PE RVU`, and `MP RVU` together. Keep `CONV FACTOR`, `STATUS CODE`, `GLOB DAYS`, `PCTC IND`, and `DESCRIPTION` for the additional features.

### Ambulance Fee Schedule

Place annual files in `AFS_2024_2026/`. Names must begin with `AFS` and contain a four-digit year, as in `AFS2025_PUF.csv`. The importer converts headers to uppercase and replaces spaces with underscores.

```bash
python 1c_AFS_CSV.py
python 2c_AFS_features.py
python 4c_AFS_Predictive_Model.py
```

Check that `afs_master_long.csv` contains `HCPCS`, `YEAR`, `CONTRACTOR/CARRIER`, `LOCALITY`, `RVU`, `GPCI`, `URBAN_BASE_RATE_/_URBAN_MILEAGE`, and `RURAL_BASE_RATE_/_RURAL_MILEAGE`. The model reads `afs_features.csv`. The feature script also exports separate urban and rural tables.

### Durable Medical Equipment, Prosthetics, Orthotics and Supplies

Place files such as `DMEPOS24_JAN.csv` under the repository root or a subdirectory. The importer searches recursively. Keep duplicate releases and backups outside that search path. Use `JAN`, `APR`, `JUL`, or `OCT` for quarterly files.

```bash
python 1d_DMEPOS_CSV.py
python 2d_DMEPOS_features.py
python 4d_DMEPOS_Predictive_Model.py
```

The importer reads the seventh row as the header. Retain `HCPCS`, `Mod`, `Mod2`, `JURIS`, `CATG`, `Ceiling`, `Floor`, and state columns such as `AZ (NR)` and `AZ (R)`. Each state column becomes a set of rows with `STATE`, `RURAL_FLAG`, and `RATE` in `dmepos_master_long.csv`. The model reads `dmepos_features.csv`.

## How the prediction works

The feature scripts sort each history and calculate the current value minus the preceding observed value. Despite its name, **`change_abs` is signed**. AFS uses `change_abs_urban`. In the CLFS example, the final two changes are +2.50 and −1.50.

| Stage | Training target | Role during evaluation |
| --- | --- | --- |
| 1. Change | `changed_flag` on all eligible rows | A random forest estimates the probability of a change. Rows below the decision threshold receive a predicted change of zero. |
| 2. Direction | Increase or decrease among observed changes | For rows flagged by stage 1, the classifier assigns a positive or negative sign. |
| 3. Magnitude | Natural logarithm of one plus the absolute change among observed changes | A random forest regressor estimates the size. The script reverses the logarithmic transformation and applies the predicted sign. |

The feature tables include historical rates, rolling statistics, change frequency, and schedule-specific attributes. They also contain targets and diagnostic columns. Use the feature lists saved by the model scripts when reproducing an analysis. Passing every numeric column to a new estimator can expose the outcome.

**Check what “previous” means in your data.** A lag uses the preceding row within the grouping fields above. Missing quarters can extend the interval. Multiple PFS modifiers for one code in a quarter or multiple AFS localities for one contractor in a year can produce within-period comparisons. For strictly longitudinal estimates, resolve duplicate periods or include the relevant modifier or locality in the grouping before generating features.

## Validation and interpretation

| Analysis | What is held out | What the result measures |
| --- | --- | --- |
| CLFS, PFS, and DMEPOS grouped evaluation | 30 repeated splits by HCPCS, with 15% of codes reserved for testing and 15% of the remaining codes for validation | Performance on codes excluded from model fitting |
| AFS grouped evaluation | One HCPCS code per fold, with the change threshold selected on training data | Performance on each excluded ambulance service code |
| Quarterly out-of-time evaluation | Earlier periods for training, followed by validation and later test periods | Performance in later releases, where codes may recur |

The CLFS and DMEPOS out-of-time routines assign a positive sign to predicted changes. PFS estimates direction in its temporal evaluation. Interpret the former two temporal results separately from the grouped three-stage results.

### Where to find results

| Output directory | Summary | Individual runs or folds |
| --- | --- | --- |
| `clfs_full_pipeline/` | `full_pipeline_summary.csv` | `full_pipeline_runs_metrics.csv` |
| `pfs_full_pipeline/` | `pfs_pipeline_summary.csv` | `pfs_pipeline_runs_metrics.csv` |
| `afs_full_pipeline/` | `afs_pipeline_summary.csv` | `afs_pipeline_fold_metrics.csv` |
| `dmepos_full_pipeline/` | `dmepos_pipeline_summary.csv` | `dmepos_pipeline_runs_metrics.csv` |

Each directory also contains feature lists and run metadata. Look in `PAPER/` for results tables and figures and `SUPPLEMENTARY/` for additional diagnostics. Archive the directory before rerunning with different settings.

Start with **mean absolute error across all rows** and compare it with the baseline that always predicts zero change. Then check **mean absolute error on observed changes**. When most rates stay fixed, a low overall error can coexist with large errors on the updates that matter. The stage 3 error isolates magnitude estimation, while the full pipeline also counts missed changes and direction mistakes.

The reported `cindex` rescales Kendall’s rank correlation by adding one and dividing by two. It describes ordering agreement. Use absolute error to assess the size of the mistakes in the original units.

## Optional CLFS analyses

These scripts independently read `clfs_features.csv`. The full models train their own estimators, so these analyses can be skipped when running the four schedule pipelines.

| Command | Purpose | Output directory |
| --- | --- | --- |
| `python 3b_Change_Classifier.py` | Compare change classifiers, calibration, and feature ablations | `change_ablation_outputs/` |
| `python 3c_Direction_Classifer.py` | Evaluate increases versus decreases among observed changes | `direction_outputs/` |
| `python 3d_Magnitude_Regression.py` | Compare regressors and errors across change sizes | `magnitude_outputs/` |

The direction command uses the repository’s exact filename, `Classifer`.
