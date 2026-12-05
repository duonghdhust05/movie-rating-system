"""Tier 1 Unit Tests: Regression evaluation metrics and Model Promotion Gate (TV4)."""

import numpy as np
import pytest

from movierating.evaluation.metrics import compute_regression_metrics, should_promote_model

pytestmark = [pytest.mark.unit, pytest.mark.tv4]


@pytest.mark.xfail(
    strict=True,
    raises=NotImplementedError,
    reason="TODO(TV4): implement compute_regression_metrics & should_promote_model",
)
def test_metrics_and_model_gate() -> None:
    metrics = compute_regression_metrics(np.array([5.0, 7.0]), np.array([5.5, 6.5]))
    assert np.isclose(metrics["mae"], 0.5)
    assert np.isclose(metrics["rmse"], 0.5)
    assert should_promote_model(val_mae=0.60, baseline_mae=0.80) is True
    assert should_promote_model(val_mae=0.82, baseline_mae=0.80) is False
