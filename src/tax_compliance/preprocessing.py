"""Leakage-conscious preprocessing pipelines for both prediction tasks."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

CORE_ORDINAL_CATEGORIES = {
    "INCOME_BAND": ["Низкий", "Средний", "Высокий", "Очень высокий"],
    "PREVIOUS_COMPLIANCE_BAND": ["Низкая", "Средняя", "Высокая"],
    "DECLARATION_COMPLEXITY_BAND": ["Простая", "Средняя", "Сложная"],
}

EXTENDED_ORDINAL_CATEGORIES = {
    **CORE_ORDINAL_CATEGORIES,
    "TAX_AMOUNT_TREND_BAND": ["Снижается", "Стабильный", "Растёт"],
}

LOG_MONEY_COLUMNS = [
    "AVG_MONTHLY_INCOME_RUB",
    "INCOME_FIRST_QUARTER_RUB",
    "INCOME_LAST_QUARTER_RUB",
    "AVG_TAX_AMOUNT_LAST_3_YEARS_RUB",
    "DEDUCTION_AMOUNT_PREVIOUS_YEAR_RUB",
]

RECEIPT_COLUMNS = ["NUM_RECEIPTS_PREVIOUS_YEAR", "AVG_RECEIPT_AMOUNT_RUB"]
SHARE_COLUMN = "CLIENTS_FROM_COMPANIES_SHARE_PREVIOUS_YEAR"


class RegimeAwareShareImputer(BaseEstimator, TransformerMixin):
    """Impute the prior-year company-share feature by tax regime.

    Missing values for personal-income-tax records (НДФЛ) are treated as
    structural zeros. Missing values for self-employed records (НПД) are
    filled with the НПД median learned from the current training fold.
    A missingness indicator is returned as a second output column.
    """

    def fit(self, X: pd.DataFrame, y=None):
        if not isinstance(X, pd.DataFrame) or X.shape[1] < 2:
            raise TypeError("RegimeAwareShareImputer expects a DataFrame with share and regime columns.")

        share = pd.to_numeric(X.iloc[:, 0], errors="coerce")
        regime = X.iloc[:, 1].astype("string")
        npd_values = share.loc[regime.eq("НПД") & share.notna()]
        self.npd_median_ = float(npd_values.median()) if not npd_values.empty else 0.0
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if not isinstance(X, pd.DataFrame) or X.shape[1] < 2:
            raise TypeError("RegimeAwareShareImputer expects a DataFrame with share and regime columns.")

        share = pd.to_numeric(X.iloc[:, 0], errors="coerce").to_numpy(dtype=float)
        regime = X.iloc[:, 1].astype("string").to_numpy()
        missing = np.isnan(share)
        ndfl_mask = regime == "НДФЛ"
        share[missing & ndfl_mask] = 0.0
        share[missing & ~ndfl_mask] = self.npd_median_
        return np.column_stack([share, missing.astype(float)])


def build_core_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    available_ordinal = [
        column for column in CORE_ORDINAL_CATEGORIES if column in X.columns
    ]
    ordinal_categories = [
        ["Missing", *CORE_ORDINAL_CATEGORIES[column]]
        for column in available_ordinal
    ]
    numeric_columns = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = X.select_dtypes(
        include=["object", "category", "string", "bool"]
    ).columns.tolist()
    nominal_columns = [
        column for column in categorical_columns if column not in available_ordinal
    ]

    transformers = []
    if numeric_columns:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_columns))

    if nominal_columns:
        nominal_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("nominal", nominal_pipeline, nominal_columns))

    if available_ordinal:
        ordinal_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
                (
                    "encoder",
                    OrdinalEncoder(
                        categories=ordinal_categories,
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    ),
                ),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("ordinal", ordinal_pipeline, available_ordinal))

    if not transformers:
        raise ValueError("No supported feature columns were found in X.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_classification_pipeline(
    X: pd.DataFrame,
    classifier: LogisticRegression | None = None,
) -> Pipeline:
    """Build a complete preprocessing + Logistic Regression pipeline."""
    model = classifier or LogisticRegression(max_iter=1000, random_state=42)
    return Pipeline(
        steps=[("preprocessor", build_core_preprocessor(X)), ("model", model)]
    )


def build_regression_pipeline(
    X: pd.DataFrame,
    regressor: LinearRegression | None = None,
) -> Pipeline:
    """Build a preprocessing + Linear Regression pipeline for extended data."""
    ordinal_columns = [
        column for column in EXTENDED_ORDINAL_CATEGORIES if column in X.columns
    ]
    ordinal_categories = [
        ["Missing", *EXTENDED_ORDINAL_CATEGORIES[column]]
        for column in ordinal_columns
    ]

    categorical_columns = X.select_dtypes(
        include=["object", "category", "string", "bool"]
    ).columns.tolist()
    nominal_columns = [
        column for column in categorical_columns if column not in ordinal_columns
    ]
    numeric_columns = X.select_dtypes(include=["number"]).columns.tolist()

    share_columns = (
        [SHARE_COLUMN, "TAX_REGIME"]
        if SHARE_COLUMN in numeric_columns and "TAX_REGIME" in X.columns
        else []
    )
    log_columns = [column for column in LOG_MONEY_COLUMNS if column in numeric_columns]
    receipt_columns = [column for column in RECEIPT_COLUMNS if column in numeric_columns]
    excluded_numeric = set(share_columns[:1] + log_columns + receipt_columns)
    ordinary_numeric = [
        column for column in numeric_columns if column not in excluded_numeric
    ]

    transformers = []
    if ordinary_numeric:
        ordinary_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", ordinary_pipeline, ordinary_numeric))

    if log_columns:
        log_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("log_money", log_pipeline, log_columns))
        transformers.append(("log_money_missing", MissingIndicator(features="all"), log_columns))

    if receipt_columns:
        receipt_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
                ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("receipts", receipt_pipeline, receipt_columns))
        transformers.append(("receipt_missing", MissingIndicator(features="all"), receipt_columns))

    if share_columns:
        share_pipeline = Pipeline(
            steps=[("imputer", RegimeAwareShareImputer()), ("scaler", StandardScaler())]
        )
        transformers.append(("regime_share", share_pipeline, share_columns))

    if nominal_columns:
        nominal_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("nominal", nominal_pipeline, nominal_columns))

    if ordinal_columns:
        ordinal_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
                (
                    "encoder",
                    OrdinalEncoder(
                        categories=ordinal_categories,
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    ),
                ),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("ordinal", ordinal_pipeline, ordinal_columns))
        transformers.append(("ordinal_missing", MissingIndicator(features="all"), ordinal_columns))

    if not transformers:
        raise ValueError("No supported feature columns were found in X.")

    return Pipeline(
        steps=[
            ("preprocessor", ColumnTransformer(transformers=transformers, remainder="drop")),
            ("model", regressor or LinearRegression()),
        ]
    )
