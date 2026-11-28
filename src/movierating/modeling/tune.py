"""Tinh chinh tham so Optuna chi tren tap Validation 2024 (Owner: TV3)."""

from typing import Any

import pandas as pd


def tune_lgbm_optuna(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_trials: int = 30,
) -> dict[str, Any]:
    """Tim hyperparameters toi uu tren Val 2024 (khoa chat Test 2025)."""
    raise NotImplementedError("TODO(TV3): Cai dat tune_lgbm_optuna")
