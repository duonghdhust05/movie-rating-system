"""TDD suite cho TV3 - EDA & Temporal Modeling."""

import joblib
import numpy as np
import pandas as pd
import pytest

from movierating.modeling.train import split_by_year, train_lgbm_baseline


@pytest.mark.skip(reason="TODO(TV3): go dong skip nay de bat dau chu trinh TDD Red->Green")
def test_temporal_split_strictly_ordered():
    df = pd.DataFrame(
        {
            "tconst": [f"tt{i}" for i in range(6)],
            "release_year": [2021, 2022, 2023, 2024, 2025, 2026],
            "runtime_minutes": [90, 100, 110, 120, 130, 140],
            "target_rating": [6.0, 6.5, 7.0, 7.2, 7.5, 7.8],
        }
    )
    train_df, val_df, test_df = split_by_year(df)
    assert set(train_df["tconst"]).isdisjoint(val_df["tconst"])
    assert set(val_df["tconst"]).isdisjoint(test_df["tconst"])
    assert train_df["release_year"].max() <= 2023
    assert val_df["release_year"].unique().tolist() == [2024]
    assert test_df["release_year"].unique().tolist() == [2025]


@pytest.mark.skip(reason="TODO(TV3): go dong skip nay de bat dau chu trinh TDD Red->Green")
def test_lgbm_beats_mean_baseline_on_synthetic_data(tmp_path):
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
