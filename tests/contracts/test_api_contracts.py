"""Tier 2 Contract Tests: FastAPI /health, /predict (200/404/422), and /predictions/history."""

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from movierating.ingestion.ondemand import MovieNotFoundError
from movierating.schemas import PredictRequest, PredictResponse
from movierating.serving import api as api_module
from movierating.serving.service import (
    IMDbRatingPredictorAdapter,
    RealPredictionService,
    ServiceNotReadyError,
)

pytestmark = pytest.mark.contract

client = TestClient(api_module.app)


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_predict_rejects_empty_payload() -> None:
    resp = client.post("/predict", json={})
    assert resp.status_code == 422


def test_predict_valid_request_matches_contract() -> None:
    resp = client.post("/predict", json={"imdb_id": "tt15398776", "title": "Oppenheimer"})
    assert resp.status_code == 200
    data = resp.json()
    assert 1.0 <= data["predicted_rating"] <= 10.0
    ci = data["confidence_interval"]
    assert 1.0 <= ci["lower"] <= data["predicted_rating"] <= ci["upper"] <= 10.0
    assert 0.0 < ci["coverage"] < 1.0
    assert isinstance(data["top_factors"], list) and len(data["top_factors"]) > 0
    assert "model_version" in data


def test_predict_accepts_custom_as_of_date_for_prospective_t7() -> None:
    resp = client.post(
        "/predict",
        json={"title": "Upcoming Movie", "release_year": 2026, "as_of_date": "2026-12-01"},
    )
    assert resp.status_code == 200
    assert resp.json()["as_of_date"] == "2026-12-01"


def test_predictions_history_endpoint() -> None:
    resp = client.get("/predictions/history")
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)


def test_predict_maps_movie_not_found_to_404(monkeypatch: pytest.MonkeyPatch) -> None:
    class _MissingMovieService:
        def predict(self, req: PredictRequest) -> PredictResponse:
            identifier = req.imdb_id or req.title
            raise MovieNotFoundError(f"Movie {identifier} not found")

        def get_history(self, limit: int = 50) -> list[dict[str, object]]:
            return []

    monkeypatch.setattr(api_module, "_service", _MissingMovieService())

    resp_by_title = client.post("/predict", json={"title": "Ghost Film 9999"})
    assert resp_by_title.status_code == 404
    assert resp_by_title.json() == {"detail": "Movie Ghost Film 9999 not found"}

    resp_by_id = client.post("/predict", json={"imdb_id": "tt99999999"})
    assert resp_by_id.status_code == 404
    assert resp_by_id.json() == {"detail": "Movie tt99999999 not found"}


def test_predictions_history_validates_limit_bounds() -> None:
    assert client.get("/predictions/history?limit=0").status_code == 422
    assert client.get("/predictions/history?limit=-5").status_code == 422
    assert client.get("/predictions/history?limit=501").status_code == 422
    assert client.get("/predictions/history?limit=10").status_code == 200


def test_predict_and_history_map_service_not_ready_to_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _UnreadyService:
        def predict(self, req: PredictRequest) -> PredictResponse:
            _ = req
            raise ServiceNotReadyError("Model not loaded yet")

        def get_history(self, limit: int = 50) -> list[dict[str, object]]:
            _ = limit
            raise ServiceNotReadyError("DB not ready")

    monkeypatch.setattr(api_module, "_service", _UnreadyService())

    resp_pred = client.post("/predict", json={"imdb_id": "tt15398776"})
    assert resp_pred.status_code == 503
    assert "Model not loaded yet" in resp_pred.json()["detail"]

    resp_hist = client.get("/predictions/history")
    assert resp_hist.status_code == 503
    assert "DB not ready" in resp_hist.json()["detail"]


def test_ui_coverage_status_and_tracking_helpers(tmp_path: Path) -> None:
    from ui.app import collect_analytics_images, coverage_status, summarize_tracking_metrics

    assert coverage_status({"actual_rating": 7.5, "ci_lower": 7.0, "ci_upper": 8.0}) == (
        "Within interval"
    )
    assert coverage_status({"actual_rating": 8.5, "ci_lower": 7.0, "ci_upper": 8.0}) == (
        "Outside interval"
    )
    assert coverage_status({"actual_rating": None, "ci_lower": 7.0, "ci_upper": 8.0}) == (
        "No actual rating yet"
    )
    assert coverage_status({"actual_rating": 7.5, "ci_lower": None, "ci_upper": 8.0}) == (
        "No prediction interval"
    )

    history = pd.DataFrame(
        [
            {"y_hat": 7.5, "ci_lower": 7.0, "ci_upper": 8.0, "actual_rating": 7.7},
            {"y_hat": 6.0, "ci_lower": 5.5, "ci_upper": 6.5, "actual_rating": 7.0},
            {"y_hat": 7.2, "ci_lower": 6.5, "ci_upper": 7.9, "actual_rating": None},
        ]
    )
    kpis = summarize_tracking_metrics(history)
    assert kpis == {"total": 3, "with_actual": 2, "coverage_pct": 50.0, "live_mae": 0.6}

    (tmp_path / "cohort_threshold_audit.png").write_bytes(b"png")
    (tmp_path / "eda_genres.png").write_bytes(b"png")
    (tmp_path / "shap_summary.png").write_bytes(b"png")
    names = [path.name for _, path in collect_analytics_images(tmp_path)]
    assert names == ["cohort_threshold_audit.png", "eda_genres.png", "shap_summary.png"]


def test_create_service_auto_attaches_handover_adapter_when_use_mock_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    handover_dir = tmp_path / "IMDb_Model_Handover"
    handover_dir.mkdir()
    (handover_dir / "E02_Jina_TabM.pt").write_bytes(b"stub")

    monkeypatch.setattr(api_module.settings, "USE_MOCK", False)
    monkeypatch.setattr(api_module.settings, "MODELS_DIR", tmp_path)

    service = api_module.create_service()
    assert isinstance(service, RealPredictionService)
    assert isinstance(service._predictor, IMDbRatingPredictorAdapter)
    assert service._predictor._experiment == "E02_Jina_TabM"
    assert service._predictor._model_dir == handover_dir


def test_ui_tracking_filters_ineligible_and_deduplicates_per_movie() -> None:
    from ui.app import coverage_status, summarize_tracking_metrics

    assert (
        coverage_status(
            {
                "actual_rating": 7.5,
                "actual_num_votes": 40,
                "prospective_eligible": False,
                "ci_lower": 7.0,
                "ci_upper": 8.0,
            }
        )
        == "Pending (< 100 votes)"
    )
    assert (
        coverage_status(
            {
                "actual_rating": 7.5,
                "actual_num_votes": 500,
                "prospective_eligible": False,
                "ci_lower": 7.0,
                "ci_upper": 8.0,
            }
        )
        == "Historical snapshot (pre-prediction)"
    )

    history = pd.DataFrame(
        [
            {
                "imdb_id": "tt_elig",
                "predicted_at": "2026-12-09T10:00:00",
                "y_hat": 5.0,
                "ci_lower": 4.0,
                "ci_upper": 6.0,
                "actual_rating": 7.8,
                "actual_num_votes": 250,
                "prospective_eligible": True,
            },
            {
                "imdb_id": "tt_elig",
                "predicted_at": "2026-12-09T12:00:00",
                "y_hat": 7.6,
                "ci_lower": 6.4,
                "ci_upper": 8.8,
                "actual_rating": 7.8,
                "actual_num_votes": 250,
                "prospective_eligible": True,
            },
            {
                "imdb_id": "tt_low",
                "predicted_at": "2026-12-09T12:05:00",
                "y_hat": 7.0,
                "ci_lower": 5.8,
                "ci_upper": 8.2,
                "actual_rating": 9.0,
                "actual_num_votes": 30,
                "prospective_eligible": False,
            },
            {
                "imdb_id": "tt_stale",
                "predicted_at": "2026-12-09T12:10:00",
                "y_hat": 8.0,
                "ci_lower": 6.8,
                "ci_upper": 9.2,
                "actual_rating": 8.3,
                "actual_num_votes": 10000,
                "prospective_eligible": False,
            },
        ]
    )
    assert summarize_tracking_metrics(history) == {
        "total": 4,
        "with_actual": 1,
        "coverage_pct": 100.0,
        "live_mae": 0.2,
    }
