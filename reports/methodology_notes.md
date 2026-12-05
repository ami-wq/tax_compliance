# Methodology Notes

This document records the main analytical choices and evaluation constraints for the project.

## Dataset distinction

- `tax_compliance_core.csv` contains 30,000 rows and 32 columns and is used for data-quality assessment and core feature preparation.
- `tax_compliance_extended.csv` contains 3,000 rows and 44 columns and is used for baseline modelling with additional historical and behavioural attributes.
- The classification baseline uses the core-field subset of the extended dataset. The regression experiment uses the additional extended fields.

The workflows are kept distinct; no synthetic merge of the two source files is performed.

## Feature engineering

### Core dataset

- `days_before_due`: `DUE_DATE - DECLARATION_DATE` in days.
- `income_growth`: current declared income / previous-year income − 1.
- `tax_burden`: tax due / declared income.
- `tax_change`: current tax / previous-year tax − 1; excluded because it is highly correlated with `income_growth`.
- `income_regularity`: months with income / 12; excluded because it is redundant with its parent feature and has a weak standalone signal.

### Classification baseline

- `DAYS_DECLARATION_TO_DUE`: days between declaration and due date.
- `INCOME_CHANGE_RATIO`: relative income change from the previous year.
- `HAS_PREVIOUS_LATE_PAYMENT`: indicator derived from `NUM_PREVIOUS_LATE_PAYMENTS`.

The two feature groups belong to different dataset workflows and are not presented as an identical feature set.

## Evaluation design

Preprocessing is included in the scikit-learn estimator pipeline. This ensures that imputers, scalers and encoders are fitted separately within each cross-validation training fold, preventing validation-fold information from influencing preprocessing statistics.

Previously recorded baseline metrics are retained in the modelling notebook for transparency. They are not represented as the output of the updated pipeline.

## Data availability

The CSV files are not included in the repository. End-to-end execution, regeneration of data-dependent figures and reproduction of the recorded metrics require the source datasets to be placed in `data/raw/`.
