"""Tier 1 Unit Tests: Split Conformal 80% (TV4-1)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from movierating.evaluation.conformal import (
    conformal_quantile,
    empirical_coverage,
    fit_conformal_regressor,
    predict_intervals,
    predict_with_interval,
    save_calibration_json,
)

pytestmark = [pytest.mark.unit, pytest.mark.tv4]


class _MatrixModel:
    """Gia lap TV3 IMDbRatingPredictor: chi co predict_matrix (cot dau la du doan)."""

    def predict_matrix(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=np.float32)[:, 0]


def test_conformal_quantile_hand_computed() -> None:
    residuals = np.arange(1, 11) / 10.0  # 0.1 ... 1.0, n=10
    # k = ceil(11 * 0.8) = 9 -> phan tu thu 9 = 0.9
    assert conformal_quantile(residuals, alpha=0.20) == pytest.approx(0.9)


def test_conformal_quantile_rejects_too_small_calibration_set() -> None:
    with pytest.raises(ValueError, match="qua nho"):
        conformal_quantile(np.array([0.1, 0.2]), alpha=0.05)


def test_intervals_are_ordered_and_clipped_to_rating_range() -> None:
    X = np.array([[1.2], [5.0], [9.9], [6.0], [7.0]], dtype=np.float32)
    y = np.array([2.0, 5.5, 9.0, 6.2, 7.4])  # n=5 -> k=ceil(6*0.8)=5 -> q_hat=0.9
    conf = fit_conformal_regressor(_MatrixModel(), X, y, alpha=0.20)
    y_hat, lo, hi = predict_intervals(conf, X)
    assert np.all((lo >= 1.0) & (lo <= y_hat) & (y_hat <= hi) & (hi <= 10.0))
    assert lo[0] == pytest.approx(1.0) and hi[2] == pytest.approx(10.0)


def test_predict_with_interval_single_row_and_alpha_guard() -> None:
    X = np.array([[6.0], [7.0], [5.0], [8.0], [6.5]], dtype=np.float32)
    y = np.array([6.3, 6.6, 5.4, 8.1, 6.0])
    conf = fit_conformal_regressor(_MatrixModel(), X, y)
    y_hat, lo, hi = predict_with_interval(conf, X[:1])
    assert lo <= y_hat <= hi
    with pytest.raises(ValueError, match="alpha"):
        predict_with_interval(conf, X[:1], alpha=0.10)
    with pytest.raises(ValueError, match="1 dong"):
        predict_with_interval(conf, X[:2])


def test_empirical_coverage_close_to_nominal_on_synthetic_data() -> None:
    rng = np.random.default_rng(11)
    X = pd.DataFrame({"x": rng.uniform(0, 1, 6000)})
    y = 5.0 + 2.0 * X["x"].to_numpy() + rng.normal(0, 0.5, 6000)
    model = LinearRegression().fit(X.iloc[:2000], y[:2000])
    conf = fit_conformal_regressor(model, X.iloc[2000:4000], y[2000:4000], alpha=0.20)
    _, lo, hi = predict_intervals(conf, X.iloc[4000:])
    assert 0.75 <= empirical_coverage(y[4000:], lo, hi) <= 0.85


def test_save_calibration_json_matches_adapter_schema(tmp_path: Path) -> None:
    X = np.array([[6.0], [7.0], [5.0], [8.0], [6.5]], dtype=np.float32)
    conf = fit_conformal_regressor(_MatrixModel(), X, np.array([6.3, 6.6, 5.4, 8.1, 6.0]))
    out = tmp_path / "conformal_calibration.json"
    save_calibration_json(conf, out, experiment="E02_Jina_TabM")
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["q_hat"] > 0
    assert payload["coverage"] == pytest.approx(0.80)
    assert payload["experiment"] == "E02_Jina_TabM"
    assert payload["calibration_split"] == "val_2024"
