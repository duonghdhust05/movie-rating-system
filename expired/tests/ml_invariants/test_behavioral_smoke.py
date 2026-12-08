"""Tier 3 Behavioral Eval & Downstream Smoke Checks (Tiny-Batch Overfit, Signal, XAI)."""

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
from movierating.modeling.train import train_lgbm_baseline
from movierating.preparation.cohort import extract_feature_matrix
from movierating.preparation.transformer import FeatureTransformer
from tests.conftest import FakePlotEncoder, make_single_val_movie, seed_synthetic_signal_db

pytestmark = [pytest.mark.ml_invariant, pytest.mark.smoke]


def test_smoke_feature_pipeline_overfits_tiny_batch_with_lgbm(tmp_path: Path) -> None:
    """[SMOKE-01][TinyBatch-Overfit-LGBM] Real FeatureTransformer X overfits 48-row signal batch."""
    conn = seed_synthetic_signal_db(n_train=48, seed=42)
    try:
        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
            n_pca_components=4,
            encoder=FakePlotEncoder(),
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
    assert train_mae < 0.25, f"Expected tiny-batch overfit MAE < 0.25, got {train_mae:.4f}"
    assert train_mae < 0.4 * mean_baseline_mae

    # Serialization round-trip parity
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
            n_pca_components=4,
            encoder=FakePlotEncoder(),
        )
        feature_table = transformer.fit_transform_batch(conn)
    finally:
        conn.close()

    X = extract_feature_matrix(feature_table)
    y = feature_table["target_rating"].to_numpy(dtype=np.float64)

    # Core active features must carry real variance (not collapsed to constants)
    for active_col in ("runtime_minutes", "log_budget_usd", "genre_Drama", "plot_emb_0"):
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
    assert ridge_mae < 0.35 * mean_mae

    # Directional behavioral check: increasing runtime_minutes must increase predicted rating
    base_row = X.iloc[[0]].copy()
    longer_row = base_row.copy()
    longer_row["runtime_minutes"] = float(base_row["runtime_minutes"].iloc[0]) + 60.0
    assert float(ridge_pipe.predict(longer_row)[0]) > float(ridge_pipe.predict(base_row)[0])


def test_smoke_latency_budget_batch_and_single_inference(tmp_path: Path) -> None:
    """[SMOKE-03][Latency-Budget] 500-row batch < 3.0s and single inference < 200ms (excl HTTP)."""
    conn = seed_synthetic_signal_db(n_train=500, seed=11)
    try:
        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
            n_pca_components=8,
            encoder=FakePlotEncoder(),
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
    assert batch_elapsed < 3.0, f"500-row batch took {batch_elapsed:.2f}s (budget: < 3.0s)"
    assert single_elapsed_ms < 200.0, (
        f"Single inference took {single_elapsed_ms:.1f}ms (budget: < 200ms)"
    )


@pytest.mark.tv3
@pytest.mark.xfail(
    strict=True,
    raises=NotImplementedError,
    reason="TODO(TV3): implement train_lgbm_baseline in movierating.modeling.train",
)
def test_lgbm_beats_mean_baseline_on_synthetic_data(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n = 120
    runtime = rng.uniform(80, 180, size=n)
    rating = np.clip(4.0 + 0.025 * runtime + rng.normal(0, 0.1, size=n), 1.0, 10.0)
    X = pd.DataFrame({"runtime_minutes": runtime})
    y = pd.Series(rating)

    model = train_lgbm_baseline(X.iloc[:90], y.iloc[:90])
    preds = np.clip(model.predict(X.iloc[90:]), 1.0, 10.0)

    mean_pred = np.full(len(y.iloc[90:]), y.iloc[:90].mean())
    mae_model = np.mean(np.abs(y.iloc[90:] - preds))
    mae_mean = np.mean(np.abs(y.iloc[90:] - mean_pred))

    assert not np.isnan(preds).any()
    assert mae_model < mae_mean

    artifact_path = tmp_path / "model.joblib"
    joblib.dump(model, artifact_path)
    loaded = joblib.load(artifact_path)
    assert np.allclose(preds, np.clip(loaded.predict(X.iloc[90:]), 1.0, 10.0))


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
