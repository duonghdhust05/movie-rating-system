"""Tier 1 Unit Tests: Regression evaluation metrics, Slice Audit and Model Promotion Gate (TV4)."""

import numpy as np
import pandas as pd
import pytest

from movierating.evaluation.metrics import (
    METRIC_KEYS,
    compute_regression_metrics,
    evaluate_by_slices,
    should_promote_model,
)

pytestmark = [pytest.mark.unit, pytest.mark.tv4]


def test_metrics_and_model_gate() -> None:
    metrics = compute_regression_metrics(np.array([5.0, 7.0]), np.array([5.5, 6.5]))
    assert np.isclose(metrics["mae"], 0.5)
    assert np.isclose(metrics["rmse"], 0.5)
    assert should_promote_model(val_mae=0.60, baseline_mae=0.80) is True
    assert should_promote_model(val_mae=0.82, baseline_mae=0.80) is False


def test_metrics_hand_computed_values() -> None:
    y_true = np.array([6.0, 7.0, 8.0, 5.0])
    y_pred = np.array([6.4, 7.0, 6.5, 5.9])  # abs err: 0.4, 0.0, 1.5, 0.9
    m = compute_regression_metrics(y_true, y_pred)
    assert set(m) == set(METRIC_KEYS)
    assert np.isclose(m["mae"], 0.7)
    assert np.isclose(m["rmse"], np.sqrt((0.16 + 0 + 2.25 + 0.81) / 4))
    assert np.isclose(m["within_0_5_pct"], 50.0)
    assert np.isclose(m["within_1_0_pct"], 75.0)
    assert np.isclose(m["r2"], 1 - 3.22 / 5.0)


@pytest.mark.parametrize(
    ("y_true", "y_pred"),
    [([], []), ([1.0, 2.0], [1.0]), ([1.0, np.nan], [1.0, 2.0])],
)
def test_metrics_fail_closed_on_bad_input(y_true: list, y_pred: list) -> None:
    with pytest.raises(ValueError):
        compute_regression_metrics(np.array(y_true), np.array(y_pred))


def test_gate_boundary_exactly_five_percent_promotes() -> None:
    assert should_promote_model(val_mae=0.76, baseline_mae=0.80) is True
    assert should_promote_model(val_mae=0.7601, baseline_mae=0.80) is False


def test_gate_rejects_invalid_baseline() -> None:
    with pytest.raises(ValueError):
        should_promote_model(val_mae=0.5, baseline_mae=0.0)


def _slice_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "target_rating": [6.0, 7.0, 8.0, 5.0],
            "y_hat": [6.5, 7.0, 7.0, 5.0],
            "eval_num_votes": [150, 5000, 999, 1000],
            "is_debut_director": [1, 0, 1, 0],
            "is_debut_cast": [0, 0, 0, 1],
            "release_year": [2025, 2025, 2025, 2025],
            "genre_Drama": [1, 1, 0, 0],
            "genre_Horror": [0, 0, 0, 1],
        }
    )


def test_evaluate_by_slices_votes_band_and_debut() -> None:
    out = evaluate_by_slices(_slice_df(), min_slice_size=1)
    by_key = out.set_index(["slice_family", "slice_value"])
    assert by_key.loc[("overall", "all"), "n"] == 4
    assert by_key.loc[("votes_band", "100-999"), "n"] == 2  # 150, 999
    assert np.isclose(by_key.loc[("votes_band", "100-999"), "mae"], 0.75)
    assert np.isclose(by_key.loc[("votes_band", ">=1000"), "mae"], 0.0)
    assert np.isclose(by_key.loc[("is_debut_director", "1"), "mae"], 0.75)
    assert np.isclose(by_key.loc[("genre", "genre_Drama"), "bias"], 0.25)


def test_evaluate_by_slices_drops_small_genres_and_requires_cols() -> None:
    out = evaluate_by_slices(_slice_df(), min_slice_size=2)
    assert "genre_Horror" not in set(out["slice_value"])
    with pytest.raises(KeyError):
        evaluate_by_slices(_slice_df().drop(columns="y_hat"))
