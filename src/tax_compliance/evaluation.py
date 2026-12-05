"""Cross-validation and held-out evaluation helpers."""

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate

from .config import CV_RANDOM_STATE, N_SPLITS


CLASSIFICATION_SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}

REGRESSION_SCORING = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}


def classification_cross_validation(
    estimator, X: pd.DataFrame, y: pd.Series, n_splits: int = N_SPLITS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate the complete estimator on stratified folds."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=CV_RANDOM_STATE)
    result = cross_validate(
        estimator, X, y, cv=cv, scoring=CLASSIFICATION_SCORING, n_jobs=None
    )
    folds = pd.DataFrame(
        {key.removeprefix("test_"): result[key] for key in result if key.startswith("test_")}
    )
    return folds, folds.agg(["mean", "std"]).T.rename(
        columns={"mean": "mean", "std": "std"}
    )


def regression_cross_validation(
    estimator, X: pd.DataFrame, y: pd.Series, n_splits: int = N_SPLITS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate the complete estimator on shuffled K-fold splits."""
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=CV_RANDOM_STATE)
    result = cross_validate(estimator, X, y, cv=cv, scoring=REGRESSION_SCORING, n_jobs=None)
    folds = pd.DataFrame(
        {key.removeprefix("test_"): result[key] for key in result if key.startswith("test_")}
    )
    folds["mae"] = -folds["mae"]
    folds["rmse"] = -folds["rmse"]
    return folds, folds.agg(["mean", "std"]).T


def classification_metrics(y_true, y_pred, y_probability) -> dict[str, float]:
    """Return threshold-based metrics and ROC-AUC for positive-class probabilities."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_probability)),
    }


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """Return MAE, RMSE and R-squared."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }
