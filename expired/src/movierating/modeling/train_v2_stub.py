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


def train_lgbm_baseline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    sample_weight: pd.Series | None = None,
) -> Any:
    """Huan luyen LGBMRegressor co ban (ho tro sample_weight tuy chon tren Val) va tra model."""
    raise NotImplementedError("TODO(TV3): Cai dat train_lgbm_baseline")


def train_and_compare_models(
    feature_path: Path,
    report_path: Path,
    use_vote_weights: bool = False,
) -> pd.DataFrame:
    """So sanh GenreMean, RandomForest, LightGBM, XGBoost, CatBoost tren Val 2024.

    Khi use_vote_weights=True, dung log1p(eval_num_votes) lam sample_weight (ngoai X)
    de kiem thu do nhay cua nguong MIN_NUM_VOTES=100 ma khong gay Data Leakage.
    """
    raise NotImplementedError("TODO(TV3): Cai dat train_and_compare_models")
