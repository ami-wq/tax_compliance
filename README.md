# Tax Compliance Risk & Revenue Forecasting

A project exploring two predictive tasks using tax-compliance data:

1. **Payment-risk classification** — identify taxpayer-period records associated with late or incomplete tax payments.
2. **Next-year tax forecasting** — estimate the tax amount for the following year from current and historical characteristics.

The project combines data-quality assessment, feature engineering and baseline modelling across two related but distinct datasets.

> **Scope note:** this is an exploratory baseline project, not a tax-administration decision system. Predictions should not be treated as legal findings, individual tax-liability estimates or the sole basis for actions affecting taxpayers.

## Project structure

```text
tax_compliance_ml_project/
├── README.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
│
├── data/
│   ├── raw/                 # source CSV files (not committed)
│   ├── interim/             # optional intermediate data (not committed)
│   └── processed/           # optional prepared data (not committed)
│
├── notebooks/
│   ├── 01_data_audit_and_preparation.ipynb
│   └── 02_baseline_models.ipynb
│
├── src/
│   └── tax_compliance/
│       ├── __init__.py
│       ├── config.py
│       ├── data.py
│       ├── schema.py
│       ├── features.py
│       ├── preprocessing.py
│       └── evaluation.py
│
├── tests/
│   └── test_features.py
│
└── reports/
    ├── methodology_notes.md
    └── figures/
```

### Module responsibilities

| Module | Responsibility |
|---|---|
| `config.py` | Project paths, target names and shared random seeds |
| `schema.py` | Core and extended dataset column definitions |
| `data.py` | CSV loading and required-column validation |
| `features.py` | Reusable feature-engineering functions |
| `preprocessing.py` | Scikit-learn preprocessing and model pipelines |
| `evaluation.py` | Cross-validation and held-out metric calculation |

## Data

The source CSV files are not included in this repository. Add them locally to `data/raw/`:

| File | Role | Dataset profile |
|---|---|---|
| `tax_compliance_core.csv` | Data-quality assessment, missing-value analysis and feature preparation | 30,000 rows × 32 columns |
| `tax_compliance_extended.csv` | Classification and regression baselines with additional historical features | 3,000 rows × 44 columns |

These are **two distinct source datasets**. The project keeps the workflows separate and does not present their sample sizes or evaluation results as though they came from one merged table. The accompanying dataset documentation describes taxpayer names as generated/artificial; identifiers and names are excluded from model features regardless.

Do not commit private, restricted or otherwise sensitive source data to GitHub. The `.gitignore` file excludes files placed in the data directories while keeping the directory structure.

## Setup

Python 3.10 or newer is recommended.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

# 2. Install the project and development dependencies
python -m pip install --upgrade pip
pip install -e ".[dev]"

# 3. Add the source CSV files to data/raw/
#    - data/raw/tax_compliance_core.csv
#    - data/raw/tax_compliance_extended.csv

# 4. Launch JupyterLab
jupyter lab
```

Run the notebooks from the repository root. They resolve the package from `src/` and use the paths defined in `src/tax_compliance/config.py`.

## Workflow

### 1. Data audit and preparation

`notebooks/01_data_audit_and_preparation.ipynb` covers:

- dataset structure and date parsing;
- duplicate and missing-value analysis;
- structural missingness by tax regime;
- validation of the accounting identity `TAX_BASE_RUB = DECLARED_INCOME_RUB - DEDUCTION_AMOUNT_RUB`;
- target consistency checks;
- distribution analysis for skewed monetary variables;
- feature engineering and selection;
- leakage-aware feature exclusion;
- stratified train / validation / test split;
- fitting preprocessing on the training partition only.

The main engineered candidates are `days_before_due`, `income_growth` and `tax_burden`. `tax_change` was excluded because it was highly correlated with `income_growth`; `income_regularity` was excluded because it was redundant with its parent feature and had a weak standalone relationship with the target.

### 2. Baseline modelling

`notebooks/02_baseline_models.ipynb` covers:

- reconstruction of the core feature table from the extended source;
- a check that extended-only fields do not enter the classification baseline;
- Logistic Regression for payment-risk classification;
- stratified five-fold cross-validation;
- held-out test evaluation and error analysis;
- analysis of the extended features and their missingness;
- Linear Regression for next-year tax-amount forecasting;
- regression cross-validation and residual inspection.

The preprocessing steps are included inside scikit-learn `Pipeline` objects. Imputers, scalers and encoders are fitted separately within each cross-validation training fold, rather than being fitted once on the full cross-validation input.

## Baseline reference metrics

The values below summarize the initial baseline evaluation and are retained for transparency. They were **not recalculated during repository preparation**, because the source CSV files were unavailable. The updated pipeline structure changes how preprocessing is fitted within cross-validation, so fresh runs may produce different results.

| Task | Model | Cross-validation | Test set |
|---|---|---|---|
| Payment-risk classification | Logistic Regression | Accuracy **0.8535 ± 0.0053**; Precision **0.7433 ± 0.0230**; Recall **0.5110 ± 0.0114**; F1 **0.6056 ± 0.0125**; ROC-AUC **0.8674 ± 0.0031** | Accuracy **0.8507**; Precision **0.7423**; Recall **0.4924**; F1 **0.5920**; ROC-AUC **0.8682** |
| Next-year tax amount | Linear Regression | MAE **68,305 ± 2,416 RUB**; RMSE **260,225 ± 12,903 RUB**; R² **0.95 ± 0.01** | MAE **62,593 RUB**; RMSE **229,523 RUB**; R² **0.95** |

### Interpretation

The classification baseline had higher precision than recall at the default threshold. It identified a relatively selective set of risky records but missed a substantial share of actual late or incomplete payments. Threshold tuning should reflect the relative operational costs of false negatives and false positives.

The regression baseline reported a high R², but RMSE was substantially larger than MAE. This indicates that some records may have much larger prediction errors than the typical case. The model should be considered an exploratory forecasting baseline rather than a source of precise individual estimates.

## Methodological considerations

- Preprocessing is encapsulated in model pipelines so each cross-validation fold learns its own imputation and scaling parameters.
- Binary fields are handled as categorical predictors by the preprocessing pipeline.
- The ordinal order for `PREVIOUS_COMPLIANCE_BAND` is explicitly low → medium → high.
- The prior-year company-client share in the extended regression task is imputed by tax regime: structural missing values for НДФЛ become zero, while missing НПД values use a median learned from the current training fold. A missingness flag is retained.
- Notebook-level installation commands and unused dependencies (`numba`, `llvmlite`) are excluded. Dependencies are declared once in the project configuration.
- The extended dataset's regression target is never included among its predictors.

The source CSVs were unavailable during this preparation, so end-to-end execution against the actual data, output-by-output comparison and verification of the recorded metric values remain outstanding. The code structure and feature helpers can be checked without those files; full notebook runs require both CSVs.

## Tests

The included unit tests cover reusable feature-engineering functions and can be run without the source datasets:

```bash
pytest
```

## Next improvements

- tune the classification decision threshold using a documented cost function;
- compare Logistic Regression with tree-based baselines;
- evaluate subgroup performance with uncertainty intervals;
- inspect the largest regression residuals and performance by tax-amount range;
- add a serialized model and a minimal inference interface only after the modelling workflow is validated.
