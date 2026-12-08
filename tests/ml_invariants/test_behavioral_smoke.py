"""Tier 3 Behavioral Eval & Downstream Smoke Checks on 33-Feature IMDb Pipeline."""

from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from movierating.evaluation.xai import build_explainer, explain_single
from movierating.modeling.baselines import ConstantMedianBaseline
from movierating.modeling.inference import IMDbRatingPredictor
from movierating.modeling.preprocessing import TabularPreprocessor
from movierating.modeling.train import train_tabm
from movierating.preparation.cohort import extract_feature_matrix
from movierating.preparation.transformer import FeatureTransformer
from tests.conftest import make_single_val_movie, seed_synthetic_signal_db

pytestmark = [pytest.mark.ml_invariant, pytest.mark.smoke]


def test_smoke_feature_pipeline_overfits_tiny_batch_with_lgbm(tmp_path: Path) -> None:
    """[SMOKE-01][TinyBatch-Overfit-LGBM] Real 33-feature X overfits 48-row signal batch."""
    conn = seed_synthetic_signal_db(n_train=48, seed=42)
    try:
        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
        )
        feature_table = transformer.fit_transform_batch(conn)
    finally:
        conn.close()

    X_train = extract_feature_matrix(feature_table)
    y_train = feature_table["target_rating"].to_numpy(dtype=np.float64)

    model = LGBMRegressor(
        n_estimators=120,
        learning_rate=0.08,
        num_leaves=15,
        min_child_samples=5,
        random_state=42,
        verbose=-1,
    )
    model.fit(X_train, y_train)
    preds = np.asarray(model.predict(X_train), dtype=np.float64)

    assert np.isfinite(preds).all(), "Downstream LGBM produced NaN/Inf predictions"
    mean_baseline_mae = float(np.mean(np.abs(y_train - np.mean(y_train))))
    train_mae = float(np.mean(np.abs(y_train - preds)))
    assert train_mae < 0.30, f"Expected tiny-batch overfit MAE < 0.30, got {train_mae:.4f}"
    assert train_mae < 0.5 * mean_baseline_mae

    artifact_path = tmp_path / "smoke_lgbm.joblib"
    joblib.dump(model, artifact_path)
    loaded = joblib.load(artifact_path)
    assert np.allclose(preds, loaded.predict(X_train), atol=1e-12)


def test_smoke_feature_pipeline_finite_linear_gradient_and_signal_health(tmp_path: Path) -> None:
    """[SMOKE-02][Gradient-Signal-Direction] Linear/SGD fit has finite weights & right direction."""
    conn = seed_synthetic_signal_db(n_train=48, seed=7)
    try:
        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
        )
        feature_table = transformer.fit_transform_batch(conn)
    finally:
        conn.close()

    X = extract_feature_matrix(feature_table)
    y = feature_table["target_rating"].to_numpy(dtype=np.float64)

    for active_col in ("runtime_minutes", "genre_Drama"):
        assert float(X[active_col].dropna().std()) > 0.0, f"Feature '{active_col}' is constant"

    sgd_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("sgd", SGDRegressor(max_iter=500, tol=1e-4, random_state=7)),
        ]
    )
    sgd_pipe.fit(X, y)
    sgd_coef = sgd_pipe.named_steps["sgd"].coef_
    sgd_preds = sgd_pipe.predict(X)
    assert np.isfinite(sgd_coef).all(), "SGD produced NaN/Inf weights (gradient instability)"
    assert np.isfinite(sgd_preds).all(), "SGD produced NaN/Inf predictions"

    ridge_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("ridge", Ridge(alpha=1.0)),
        ]
    )
    ridge_pipe.fit(X, y)
    ridge_preds = ridge_pipe.predict(X)
    mean_mae = float(np.mean(np.abs(y - np.mean(y))))
    ridge_mae = float(np.mean(np.abs(y - ridge_preds)))
    assert ridge_mae < 0.55 * mean_mae

    base_row = X.iloc[[0]].copy()
    longer_row = base_row.copy()
    longer_row["runtime_minutes"] = float(base_row["runtime_minutes"].iloc[0]) + 60.0
    assert float(ridge_pipe.predict(longer_row)[0]) > float(ridge_pipe.predict(base_row)[0])


def test_smoke_latency_budget_batch_and_single_inference(tmp_path: Path) -> None:
    """[SMOKE-03][Latency-Budget] 500-row batch < 3.0s and single inference < 200ms."""
    conn = seed_synthetic_signal_db(n_train=500, seed=11)
    try:
        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
        )
        t0 = perf_counter()
        feature_table = transformer.fit_transform_batch(conn)
        batch_elapsed = perf_counter() - t0

        s0 = perf_counter()
        single_x = transformer.transform_single_movie(make_single_val_movie(), conn)
        single_elapsed_ms = (perf_counter() - s0) * 1000.0
    finally:
        conn.close()

    assert len(feature_table) == 500
    assert len(single_x) == 1
    assert len(single_x.columns) == 40
    assert batch_elapsed < 3.0, f"500-row batch took {batch_elapsed:.2f}s (budget: < 3.0s)"
    assert single_elapsed_ms < 200.0, (
        f"Single inference took {single_elapsed_ms:.1f}ms (budget: < 200ms)"
    )


@pytest.mark.tv3
def test_tabm_beats_median_baseline_and_roundtrips_checkpoint(tmp_path: Path) -> None:
    """[SMOKE-TV3][Real-TabM] Real TabM beats ConstantMedianBaseline & reloads bit-for-bit."""
    conn = seed_synthetic_signal_db(n_train=64, seed=42)
    try:
        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
        )
        feature_table = transformer.fit_transform_batch(conn)
    finally:
        conn.close()

    train_df = feature_table.iloc[:48].reset_index(drop=True)
    val_df = feature_table.iloc[48:].reset_index(drop=True)

    prep = TabularPreprocessor().fit(train_df)
    prep.save_npz(tmp_path / "tabular_preprocessing.npz")
    x_train = prep.transform(train_df)
    x_val = prep.transform(val_df)
    y_train = train_df["target_rating"].to_numpy(dtype=np.float32)
    y_val = val_df["target_rating"].to_numpy(dtype=np.float32)

    median_base = ConstantMedianBaseline().fit(train_df)
    median_mae = float(np.mean(np.abs(y_val - median_base.predict(val_df))))

    result, _ = train_tabm(
        x_train,
        y_train,
        x_val,
        y_val,
        experiment_name="E01_TabM",
        model_dir=tmp_path,
        model_config={
            "d_out": 1,
            "arch_type": "tabm",
            "n_blocks": 2,
            "d_block": 64,
            "dropout": 0.0,
            "k": 4,
        },
        train_config={
            "seed": 42,
            "batch_size": 16,
            "max_epochs": 40,
            "patience": 15,
            "time_budget_seconds": 60,
            "learning_rate": 1e-2,
            "weight_decay": 1e-4,
            "min_delta": 1e-4,
            "loss": "Huber",
            "huber_delta": 1.0,
        },
        device="cpu",
    )

    assert np.isfinite(result["MAE"])
    assert result["MAE"] < median_mae, f"Expected TabM MAE < median MAE ({median_mae:.4f})"

    predictor = IMDbRatingPredictor(tmp_path, experiment="E01_TabM", device="cpu")
    reloaded_preds = predictor.predict(val_df)
    assert np.isfinite(reloaded_preds).all()
    reloaded_mae = float(np.mean(np.abs(y_val - reloaded_preds)))
    assert reloaded_mae == pytest.approx(result["MAE"], abs=1e-5)


@pytest.mark.tv4
@pytest.mark.xfail(
    strict=True,
    raises=NotImplementedError,
    reason="TODO(TV4): implement build_explainer & explain_single in movierating.evaluation.xai",
)
def test_shap_explain_single_matches_prediction() -> None:
    rng = np.random.default_rng(7)
    X = pd.DataFrame(
        {
            "runtime_minutes": rng.uniform(80, 160, 60),
            "genre_Drama": rng.integers(0, 2, 60),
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
