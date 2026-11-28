"""Tinh metrics hoi quy, danh gia theo nhom va Model Gate (Owner: TV4)."""

import numpy as np
import pandas as pd


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Tinh mae, rmse, r2, within_0_5_pct va within_1_0_pct."""
    raise NotImplementedError("TODO(TV4): Cai dat compute_regression_metrics")


def should_promote_model(
    val_mae: float,
    baseline_mae: float,
    min_improvement: float = 0.05,
) -> bool:
    """Tra ve True neu val_mae cai thien it nhat min_improvement so voi baseline_mae."""
    raise NotImplementedError("TODO(TV4): Cai dat should_promote_model")


def evaluate_by_slices(
    df: pd.DataFrame,
    pred_col: str = "y_hat",
    votes_col: str = "num_votes",
) -> pd.DataFrame:
    """Phan ra MAE theo genre, release_year, is_budget_missing va tang vote (100-999 vs >=1000)."""
    raise NotImplementedError("TODO(TV4): Cai dat evaluate_by_slices")
