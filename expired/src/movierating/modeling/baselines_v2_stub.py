"""Cac mo hinh Baseline chuan de do muc san hieu nang (Owner: TV3)."""

from typing import Any

import numpy as np
import pandas as pd


class GenreMeanBaseline:
    """Du doan diem IMDb bang trung binh the loai chinh tren tap train."""

    def fit(self, df: pd.DataFrame, target_col: str = "target_rating") -> "GenreMeanBaseline":
        raise NotImplementedError("TODO(TV3): Cai dat GenreMeanBaseline.fit")

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError("TODO(TV3): Cai dat GenreMeanBaseline.predict")


def train_random_forest_baseline(X_train: pd.DataFrame, y_train: pd.Series) -> Any:
    """Huan luyen RandomForestRegressor baseline de so sanh voi Gradient Boosting."""
    raise NotImplementedError("TODO(TV3): Cai dat train_random_forest_baseline")
