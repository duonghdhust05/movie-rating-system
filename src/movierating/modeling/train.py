"""Temporal split va huan luyen/so sanh cac mo hinh hoi quy (Owner: TV3)."""

from pathlib import Path
from typing import Any

import pandas as pd


def split_by_year(
    df: pd.DataFrame,
    year_col: str = "release_year",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chia du lieu theo thoi gian: <=2023 train, 2024 val, 2025 test."""
    raise NotImplementedError("TODO(TV3): Cai dat split_by_year")


def train_lgbm_baseline(X_train: pd.DataFrame, y_train: pd.Series) -> Any:
    """Huan luyen LGBMRegressor co ban va tra ve model da fit."""
    raise NotImplementedError("TODO(TV3): Cai dat train_lgbm_baseline")


def train_and_compare_models(feature_path: Path, report_path: Path) -> pd.DataFrame:
    """So sanh GenreMean, RandomForest, LightGBM, XGBoost, CatBoost tren Val 2024."""
    raise NotImplementedError("TODO(TV3): Cai dat train_and_compare_models")
