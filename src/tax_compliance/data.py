"""Dataset loading and schema validation."""

from pathlib import Path
from typing import Iterable

import pandas as pd


def load_csv(path: str | Path, required_columns: Iterable[str] | None = None) -> pd.DataFrame:
    """Load a CSV file and optionally validate its required columns."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Place the source CSV in data/raw/ "
            "or update the corresponding path in the notebook."
        )

    frame = pd.read_csv(path)
    if required_columns is not None:
        validate_columns(frame, required_columns, dataset_name=path.name)
    return frame


def validate_columns(
    frame: pd.DataFrame,
    required_columns: Iterable[str],
    dataset_name: str = "dataset",
) -> None:
    """Raise a clear error if required columns are absent."""
    missing = sorted(set(required_columns).difference(frame.columns))
    if missing:
        raise ValueError(f"{dataset_name} is missing required columns: {missing}")
