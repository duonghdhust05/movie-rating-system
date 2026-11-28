"""Giam sat Data Drift giua tap Train va tap Test/Prospective (Owner: TV4)."""

from typing import Any

import pandas as pd


def compute_feature_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    numeric_cols: list[str],
) -> dict[str, Any]:
    """Chay kiem dinh KS-test phat hien thay doi phan bo cac feature quan trong."""
    raise NotImplementedError("TODO(TV4): Cai dat compute_feature_drift")
