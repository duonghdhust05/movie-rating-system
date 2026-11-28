"""Conformal Prediction (MAPIE) sinh khoang tin cay co bao chung coverage (Owner: TV4)."""

from typing import Any

import pandas as pd


def fit_conformal_regressor(
    prefit_model: Any,
    X_calib: pd.DataFrame,
    y_calib: pd.Series,
) -> Any:
    """Hieu chinh MapieRegressor tren tap Validation 2024."""
    raise NotImplementedError("TODO(TV4): Cai dat fit_conformal_regressor")


def predict_with_interval(
    conformal_model: Any,
    X_single: pd.DataFrame,
    alpha: float = 0.20,
) -> tuple[float, float, float]:
    """Tra ve (y_hat, ci_lower, ci_upper) ung voi muc tin cay 1 - alpha (mac dinh 80%)."""
    raise NotImplementedError("TODO(TV4): Cai dat predict_with_interval")
