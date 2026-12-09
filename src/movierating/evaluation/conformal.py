"""Split Conformal Prediction sinh khoang tin cay 80% co bao chung coverage (Owner: TV4).

Model-agnostic: chi can `predict_matrix(X)` (TV3 `IMDbRatingPredictor`, input da tien xu ly)
hoac `predict(X)` (sklearn/LightGBM). Hieu chinh tren phan du |y - y_hat| cua Val 2024:
q_hat = phan vi finite-sample bac ceil((n + 1)(1 - alpha)) / n.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_ALPHA = 0.20
RATING_MIN = 1.0
RATING_MAX = 10.0
CALIBRATION_FILENAME = "conformal_calibration.json"


@dataclass(frozen=True)
class SplitConformalRegressor:
    """Mo hinh da prefit + ban kinh khoang q_hat da hieu chinh."""

    model: Any
    q_hat: float
    alpha: float
    n_calibration: int

    @property
    def coverage(self) -> float:
        return 1.0 - self.alpha


def predict_point(model: Any, X: Any) -> np.ndarray:
    """Goi predict_matrix (TV3, input ndarray) neu co, nguoc lai predict()."""
    if isinstance(X, np.ndarray) and hasattr(model, "predict_matrix"):
        preds = model.predict_matrix(X)
    else:
        preds = model.predict(X)
    arr = np.asarray(preds, dtype=np.float64).reshape(-1)
    if not np.isfinite(arr).all():
        raise ValueError("Model tra ve du doan NaN/Inf.")
    return arr


def conformal_quantile(residuals: np.ndarray, alpha: float = DEFAULT_ALPHA) -> float:
    """Phan vi finite-sample cua phan du tuyet doi (Split Conformal)."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha phai nam trong (0, 1), nhan {alpha!r}")
    res = np.asarray(residuals, dtype=np.float64).reshape(-1)
    if res.size == 0 or not np.isfinite(res).all():
        raise ValueError("residuals rong hoac chua NaN/Inf.")
    if (res < 0).any():
        raise ValueError("residuals phai la gia tri tuyet doi (>= 0).")
    n = res.size
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        raise ValueError(f"Tap hieu chinh qua nho (n={n}) cho alpha={alpha}: can k={k} <= n.")
    return float(np.sort(res)[k - 1])


def fit_conformal_regressor(
    prefit_model: Any,
    X_calib: Any,
    y_calib: Any,
    alpha: float = DEFAULT_ALPHA,
) -> SplitConformalRegressor:
    """Hieu chinh Split Conformal tren tap Validation 2024 (model KHONG duoc fit lai)."""
    y = np.asarray(y_calib, dtype=np.float64).reshape(-1)
    y_hat = predict_point(prefit_model, X_calib)
    if y.shape != y_hat.shape:
        raise ValueError(f"Lech do dai: y_calib={y.shape}, y_hat={y_hat.shape}")
    q_hat = conformal_quantile(np.abs(y - y_hat), alpha)
    return SplitConformalRegressor(
        model=prefit_model, q_hat=q_hat, alpha=float(alpha), n_calibration=int(y.size)
    )


def _check_alpha(conformal_model: SplitConformalRegressor, alpha: float) -> None:
    if not math.isclose(alpha, conformal_model.alpha):
        raise ValueError(
            f"alpha={alpha} khac alpha da hieu chinh ({conformal_model.alpha}); "
            "hay hieu chinh lai thay vi doi alpha luc du doan."
        )


def predict_intervals(
    conformal_model: SplitConformalRegressor,
    X: Any,
    alpha: float = DEFAULT_ALPHA,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batch: tra ve (y_hat, ci_lower, ci_upper), tat ca kep trong [1.0, 10.0]."""
    _check_alpha(conformal_model, alpha)
    y_hat = np.clip(predict_point(conformal_model.model, X), RATING_MIN, RATING_MAX)
    lower = np.clip(y_hat - conformal_model.q_hat, RATING_MIN, RATING_MAX)
    upper = np.clip(y_hat + conformal_model.q_hat, RATING_MIN, RATING_MAX)
    return y_hat, lower, upper


def predict_with_interval(
    conformal_model: SplitConformalRegressor,
    X_single: Any,
    alpha: float = DEFAULT_ALPHA,
) -> tuple[float, float, float]:
    """Tra ve (y_hat, ci_lower, ci_upper) ung voi muc tin cay 1 - alpha (mac dinh 80%)."""
    if len(X_single) != 1:
        raise ValueError("X_single phai co dung 1 dong.")
    y_hat, lower, upper = predict_intervals(conformal_model, X_single, alpha)
    return float(y_hat[0]), float(lower[0]), float(upper[0])


def empirical_coverage(y_true: Any, lower: Any, upper: Any) -> float:
    """Ty le (0-1) gia tri thuc nam trong [lower, upper]."""
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    lo = np.asarray(lower, dtype=np.float64).reshape(-1)
    hi = np.asarray(upper, dtype=np.float64).reshape(-1)
    if not (y.shape == lo.shape == hi.shape) or y.size == 0:
        raise ValueError("y_true/lower/upper phai cung do dai va khong rong.")
    return float(np.mean((y >= lo) & (y <= hi)))


def save_calibration_json(
    conformal_model: SplitConformalRegressor,
    output_path: Path,
    experiment: str,
    calibration_split: str = "val_2024",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ghi conformal_calibration.json theo schema IMDbRatingPredictorAdapter tu doc."""
    payload: dict[str, Any] = {
        "q_hat": conformal_model.q_hat,
        "coverage": round(conformal_model.coverage, 6),
        "alpha": conformal_model.alpha,
        "experiment": experiment,
        "calibration_split": calibration_split,
        "n_calibration": conformal_model.n_calibration,
        "method": "split_conformal_abs_residual",
    }
    if extra:
        payload.update(extra)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
