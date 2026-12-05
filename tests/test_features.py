import numpy as np
import pandas as pd

from tax_compliance.features import add_baseline_features, add_core_candidate_features, safe_divide


def test_safe_divide_returns_nan_for_zero_denominator():
    numerator = pd.Series([10.0, 5.0])
    denominator = pd.Series([2.0, 0.0])

    result = safe_divide(numerator, denominator)

    assert result.iloc[0] == 5.0
    assert np.isnan(result.iloc[1])


def test_add_core_candidate_features_creates_expected_columns():
    frame = pd.DataFrame(
        {
            "DECLARATION_DATE": ["2025-03-01"],
            "DUE_DATE": ["2025-03-10"],
            "DECLARED_INCOME_RUB": [120.0],
            "PREVIOUS_YEAR_INCOME_RUB": [100.0],
            "TAX_AMOUNT_DUE_RUB": [12.0],
            "PREVIOUS_YEAR_TAX_RUB": [10.0],
            "MONTHS_WITH_INCOME": [6],
        }
    )

    result = add_core_candidate_features(frame)

    assert result.loc[0, "days_before_due"] == 9
    assert np.isclose(result.loc[0, "income_growth"], 0.2)
    assert np.isclose(result.loc[0, "tax_burden"], 0.1)
    assert np.isclose(result.loc[0, "tax_change"], 0.2)
    assert np.isclose(result.loc[0, "income_regularity"], 0.5)


def test_add_baseline_features_creates_history_flag():
    frame = pd.DataFrame(
        {
            "DECLARATION_DATE": ["2025-03-01", "2025-03-01"],
            "DUE_DATE": ["2025-03-10", "2025-03-05"],
            "DECLARED_INCOME_RUB": [120.0, 80.0],
            "PREVIOUS_YEAR_INCOME_RUB": [100.0, 100.0],
            "NUM_PREVIOUS_LATE_PAYMENTS": [0, 2],
        }
    )

    result = add_baseline_features(frame)

    assert result["DAYS_DECLARATION_TO_DUE"].tolist() == [9, 4]
    assert np.allclose(result["INCOME_CHANGE_RATIO"], [0.2, -0.2])
    assert result["HAS_PREVIOUS_LATE_PAYMENT"].tolist() == [0, 1]
