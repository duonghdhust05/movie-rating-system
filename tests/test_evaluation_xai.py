"""TDD suite cho TV4 - Evaluation, Model Gate, SHAP & Conformal Prediction."""

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor

from movierating.evaluation.metrics import compute_regression_metrics, should_promote_model
from movierating.evaluation.xai import build_explainer, explain_single


@pytest.mark.skip(reason="TODO(TV4): go dong skip nay de bat dau chu trinh TDD Red->Green")
def test_metrics_and_model_gate():
    metrics = compute_regression_metrics(np.array([5.0, 7.0]), np.array([5.5, 6.5]))
    assert np.isclose(metrics["mae"], 0.5)
    assert np.isclose(metrics["rmse"], 0.5)
    assert should_promote_model(val_mae=0.60, baseline_mae=0.80) is True
    assert should_promote_model(val_mae=0.82, baseline_mae=0.80) is False


@pytest.mark.skip(reason="TODO(TV4): go dong skip nay de bat dau chu trinh TDD Red->Green")
def test_shap_explain_single_matches_prediction():
    rng = np.random.default_rng(7)
    X = pd.DataFrame(
        {
            "runtime_minutes": rng.uniform(80, 160, 60),
            "budget_usd": rng.uniform(1e6, 1e8, 60),
            "director_prev_avg_rating": rng.uniform(5.0, 8.5, 60),
        }
    )
    y = 4.0 + 0.01 * X["runtime_minutes"] + 0.3 * X["director_prev_avg_rating"]

    model = LGBMRegressor(n_estimators=20, random_state=7, verbose=-1)
    model.fit(X, y)

    explainer = build_explainer(model)
    row = X.iloc[[0]]
    top_factors = explain_single(explainer, row, top_k=3)

    assert len(top_factors) == 3
    assert set(top_factors[0].keys()) == {"feature", "value", "shap_impact"}
    total_shap = sum(item["shap_impact"] for item in top_factors)
    base_val = float(np.atleast_1d(explainer.expected_value)[0])
    assert np.isclose(base_val + total_shap, float(model.predict(row)[0]), atol=1e-3)
