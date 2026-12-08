"""Tier 1 Unit Tests: MLflow Tracking, Registry va Model Promotion Gate (TV4)."""

from pathlib import Path

import numpy as np
import pytest
from lightgbm import LGBMRegressor
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LinearRegression

from movierating.evaluation.registry import (
    PRODUCTION_ALIAS,
    find_leakage_columns,
    load_production_model,
    log_model_run,
    promote_to_production,
    setup_mlflow,
)

pytestmark = [pytest.mark.unit, pytest.mark.tv4]
MODEL_NAME = "tv4_unit_test_model"


@pytest.fixture()
def fitted_run(tmp_path: Path) -> str:
    setup_mlflow("tv4-unit", tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    X = np.arange(20, dtype=float).reshape(-1, 1)
    model = LinearRegression().fit(X, 2 * X.ravel() + 1)
    return log_model_run(model, {"fit_intercept": True}, {"val_mae": 0.7}, MODEL_NAME)


def test_find_leakage_columns_detects_forbidden() -> None:
    assert find_leakage_columns(["runtime_minutes", "numVotes", "eval_num_votes"]) == [
        "numVotes",
        "eval_num_votes",
    ]


def test_log_model_run_refuses_leaky_features(tmp_path: Path) -> None:
    setup_mlflow("tv4-unit", tracking_uri=f"sqlite:///{(tmp_path / 'm.db').as_posix()}")
    with pytest.raises(ValueError, match="leakage"):
        log_model_run(LinearRegression(), {}, {}, MODEL_NAME, feature_names=["average_rating"])


def test_gate_rejects_below_five_percent(fitted_run: str) -> None:
    assert promote_to_production(fitted_run, 0.79, 0.80, MODEL_NAME) is False
    with pytest.raises(Exception):  # noqa: B017 - alias chua ton tai
        MlflowClient().get_model_version_by_alias(MODEL_NAME, PRODUCTION_ALIAS)


def test_gate_rejects_when_leakage_detected(fitted_run: str) -> None:
    assert promote_to_production(fitted_run, 0.50, 0.80, MODEL_NAME, leakage_ok=False) is False


def test_gate_promotes_and_tv5_can_load(fitted_run: str) -> None:
    assert promote_to_production(fitted_run, 0.70, 0.80, MODEL_NAME) is True
    model, version = load_production_model(MODEL_NAME)
    assert version == f"{MODEL_NAME}/v1"
    assert np.isclose(model.predict(np.array([[3.0]]))[0], 7.0)


def test_lightgbm_model_logs_promotes_and_loads(tmp_path: Path) -> None:
    """MLflow 3 + skops: model LightGBM phai log, promote va nap lai duoc cho TV5."""
    setup_mlflow("tv4-unit", tracking_uri=f"sqlite:///{(tmp_path / 'lgbm.db').as_posix()}")
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, size=(80, 3))
    y = 5 + 2 * X[:, 0]
    model = LGBMRegressor(n_estimators=20, random_state=42, verbose=-1).fit(X, y)
    run_id = log_model_run(model, {"n_estimators": 20}, {"val_mae": 0.5}, "tv4_lgbm_test")
    assert promote_to_production(run_id, 0.5, 0.8, "tv4_lgbm_test") is True
    loaded, _ = load_production_model("tv4_lgbm_test")
    assert np.allclose(loaded.predict(X), model.predict(X), atol=1e-12)
