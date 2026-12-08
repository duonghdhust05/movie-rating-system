"""Tier 2 Contract Tests: FastAPI /health, /predict (200/404/422), and /predictions/history."""

import pytest
from fastapi.testclient import TestClient

from movierating.ingestion.ondemand import MovieNotFoundError
from movierating.schemas import PredictRequest, PredictResponse
from movierating.serving import api as api_module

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


def test_ui_coverage_status_helper() -> None:
    from ui.app import coverage_status

    assert coverage_status({"actual_rating": 7.5, "ci_lower": 7.0, "ci_upper": 8.0}) == (
        "Trong khoảng"
    )
    assert coverage_status({"actual_rating": 8.5, "ci_lower": 7.0, "ci_upper": 8.0}) == (
        "Ngoài khoảng"
    )
    assert coverage_status({"actual_rating": None, "ci_lower": 7.0, "ci_upper": 8.0}) == (
        "Chưa có điểm thật"
    )
    assert coverage_status({"actual_rating": 7.5, "ci_lower": None, "ci_upper": 8.0}) == (
        "Chưa có khoảng dự đoán"
    )
