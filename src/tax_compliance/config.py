"""Project paths and shared experiment settings."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

CORE_DATA_PATH = RAW_DATA_DIR / "tax_compliance_core.csv"
EXTENDED_DATA_PATH = RAW_DATA_DIR / "tax_compliance_extended.csv"

RANDOM_STATE = 42
CV_RANDOM_STATE = 16
N_SPLITS = 5

CLASSIFICATION_TARGET = "LATE_OR_INCOMPLETE_PAYMENT"
REGRESSION_TARGET = "NEXT_YEAR_TAX_AMOUNT_RUB"
