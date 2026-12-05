"""Feature engineering helpers shared by the notebooks."""

from __future__ import annotations

import numpy as np
import pandas as pd


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide two Series, returning NaN where the denominator is zero."""
    denominator = denominator.replace(0, np.nan)
    return numerator / denominator


def add_core_candidate_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create candidate features for the core tax-compliance dataset."""
    result = frame.copy()
    date_columns = ["DECLARATION_DATE", "DUE_DATE"]
    for column in date_columns:
        if column in result:
            result[column] = pd.to_datetime(result[column], errors="coerce")

    if {"DECLARATION_DATE", "DUE_DATE"}.issubset(result.columns):
        result["days_before_due"] = (
            result["DUE_DATE"] - result["DECLARATION_DATE"]
        ).dt.days

    if {"DECLARED_INCOME_RUB", "PREVIOUS_YEAR_INCOME_RUB"}.issubset(result.columns):
        result["income_growth"] = safe_divide(
            result["DECLARED_INCOME_RUB"], result["PREVIOUS_YEAR_INCOME_RUB"]
        ) - 1

    if {"TAX_AMOUNT_DUE_RUB", "DECLARED_INCOME_RUB"}.issubset(result.columns):
        result["tax_burden"] = safe_divide(
            result["TAX_AMOUNT_DUE_RUB"], result["DECLARED_INCOME_RUB"]
        )

    if {"TAX_AMOUNT_DUE_RUB", "PREVIOUS_YEAR_TAX_RUB"}.issubset(result.columns):
        result["tax_change"] = safe_divide(
            result["TAX_AMOUNT_DUE_RUB"], result["PREVIOUS_YEAR_TAX_RUB"]
        ) - 1

    if "MONTHS_WITH_INCOME" in result:
        result["income_regularity"] = result["MONTHS_WITH_INCOME"] / 12

    return result.replace([np.inf, -np.inf], np.nan)


def add_baseline_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create the engineered features used by the classification baseline."""
    result = frame.copy()
    for column in ["DECLARATION_DATE", "DUE_DATE"]:
        if column in result:
            result[column] = pd.to_datetime(result[column], errors="coerce")

    if {"DECLARATION_DATE", "DUE_DATE"}.issubset(result.columns):
        result["DAYS_DECLARATION_TO_DUE"] = (
            result["DUE_DATE"] - result["DECLARATION_DATE"]
        ).dt.days

    if {"DECLARED_INCOME_RUB", "PREVIOUS_YEAR_INCOME_RUB"}.issubset(result.columns):
        previous_income = result["PREVIOUS_YEAR_INCOME_RUB"]
        result["INCOME_CHANGE_RATIO"] = np.where(
            previous_income > 0,
            (result["DECLARED_INCOME_RUB"] - previous_income) / previous_income,
            np.nan,
        )

    if "NUM_PREVIOUS_LATE_PAYMENTS" in result:
        result["HAS_PREVIOUS_LATE_PAYMENT"] = (
            result["NUM_PREVIOUS_LATE_PAYMENTS"].fillna(0).gt(0).astype("int8")
        )

    return result.replace([np.inf, -np.inf], np.nan)
