"""Tier 1 Unit Tests: KS-test Drift, Top-N Error Analysis va SHAP explain_single (TV4)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor

from movierating.evaluation.drift import DRIFT_FEATURES, compute_feature_drift, ks_severity
from movierating.evaluation.error_analysis import export_top_errors
from movierating.evaluation.xai import build_explainer, explain_single

pytestmark = [pytest.mark.unit, pytest.mark.tv4]


# ---------------------------------------------------------------- drift (TV4-5)
def test_drift_detects_artificial_shift() -> None:
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"runtime_minutes": rng.normal(100, 15, 2000)})
    cur = pd.DataFrame({"runtime_minutes": rng.normal(115, 15, 2000)})
    report = compute_feature_drift(ref, cur, ["runtime_minutes"])
    assert report["features"]["runtime_minutes"]["drift"] is True
    assert report["drifted_features"] == ["runtime_minutes"]


def test_drift_no_false_alarm_on_same_distribution() -> None:
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"x": rng.normal(0, 1, 2000)})
    cur = pd.DataFrame({"x": rng.normal(0, 1, 2000)})
    report = compute_feature_drift(ref, cur, ["x"])
    assert report["features"]["x"]["drift"] is False
    assert report["drifted_features"] == []


def test_drift_ignores_nan_and_flags_insufficient_data() -> None:
    ref = pd.DataFrame({"a": [1.0, 2.0, np.nan, 3.0], "b": [np.nan] * 4})
    cur = pd.DataFrame({"a": [1.0, np.nan, 2.0, 3.0], "b": [1.0, 2.0, 3.0, 4.0]})
    report = compute_feature_drift(ref, cur, ["a", "b"])
    assert report["features"]["a"]["n_reference"] == 3
    assert report["features"]["b"]["status"] == "insufficient_data"
    assert report["features"]["b"]["drift"] is False
    json.dumps(report)  # phai ghi duoc ra drift_report.json


def test_drift_fails_closed_on_missing_column() -> None:
    df = pd.DataFrame({"a": [1.0, 2.0]})
    with pytest.raises(ValueError, match="Thieu cot"):
        compute_feature_drift(df, df, ["a", "writer_age"])


def test_ks_severity_bands() -> None:
    assert [ks_severity(v) for v in (0.05, 0.1, 0.19, 0.2, 0.37)] == [
        "low",
        "moderate",
        "moderate",
        "high",
        "high",
    ]


def test_drift_feature_list_has_ten_continuous_columns() -> None:
    assert len(DRIFT_FEATURES) == 10
    assert len(set(DRIFT_FEATURES)) == 10


# ------------------------------------------------------- error analysis (TV4-4)
def test_export_top_errors_hand_computed(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "tconst": ["tt1", "tt2", "tt3", "tt4"],
            "target_rating": [7.0, 5.0, 8.0, 6.0],
            "y_hat": [6.5, 7.0, 5.0, 6.1],  # abs err: 0.5, 2.0, 3.0, 0.1
        }
    )
    out = tmp_path / "reports" / "top_errors.csv"
    top = export_top_errors(df, out, top_n=2)

    assert top["tconst"].tolist() == ["tt3", "tt2"]
    assert np.allclose(top["abs_error"], [3.0, 2.0])
    assert np.allclose(top["error"], [-3.0, 2.0])
    assert out.is_file()
    assert pd.read_csv(out)["tconst"].tolist() == ["tt3", "tt2"]


def test_export_top_errors_top_n_larger_than_data(tmp_path: Path) -> None:
    df = pd.DataFrame({"target_rating": [5.0, 6.0], "y_hat": [5.5, 6.0]})
    top = export_top_errors(df, tmp_path / "e.csv", top_n=20)
    assert len(top) == 2


def test_export_top_errors_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Thieu cot"):
        export_top_errors(pd.DataFrame({"y_hat": [1.0]}), tmp_path / "e.csv")
    with pytest.raises(ValueError, match="NaN"):
        export_top_errors(
            pd.DataFrame({"target_rating": [np.nan], "y_hat": [1.0]}), tmp_path / "e.csv"
        )


# ---------------------------------------------------------------- xai (TV4-2)
def _tiny_lgbm() -> tuple[LGBMRegressor, pd.DataFrame]:
    rng = np.random.default_rng(3)
    X = pd.DataFrame(
        {
            "runtime_minutes": rng.uniform(80, 160, 80),
            "genre_Drama": rng.integers(0, 2, 80),
            "director_prev_avg_rating": rng.uniform(5.0, 8.5, 80),
            "noise": rng.normal(0, 1, 80),
        }
    )
    y = 3.0 + 0.02 * X["runtime_minutes"] + 0.4 * X["director_prev_avg_rating"]
    model = LGBMRegressor(n_estimators=30, random_state=3, verbose=-1).fit(X, y)
    return model, X


def test_explain_single_sorted_by_abs_impact_and_top_k() -> None:
    model, X = _tiny_lgbm()
    factors = explain_single(build_explainer(model), X.iloc[[5]], top_k=2)
    assert len(factors) == 2
    impacts = [abs(f["shap_impact"]) for f in factors]
    assert impacts == sorted(impacts, reverse=True)
    assert all(isinstance(f["shap_impact"], float) for f in factors)


def test_explain_single_rejects_multi_row() -> None:
    model, X = _tiny_lgbm()
    with pytest.raises(ValueError, match="1 dong"):
        explain_single(build_explainer(model), X.iloc[:2])
