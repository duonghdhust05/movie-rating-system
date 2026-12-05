"""TDD suite cho TV5 - FastAPI Serving (chay xanh ngay voi USE_MOCK=true)."""

from fastapi.testclient import TestClient

from movierating.ingestion.ondemand import MovieNotFoundError
from movierating.serving import api

client = TestClient(api.app)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_predict_rejects_empty_payload():
    resp = client.post("/predict", json={})
    assert resp.status_code == 422


def test_predict_valid_request_matches_contract():
    resp = client.post("/predict", json={"imdb_id": "tt15398776", "title": "Oppenheimer"})
    assert resp.status_code == 200
    data = resp.json()
    assert 1.0 <= data["predicted_rating"] <= 10.0
    ci = data["confidence_interval"]
    assert ci["lower"] <= data["predicted_rating"] <= ci["upper"]
    assert isinstance(data["top_factors"], list) and len(data["top_factors"]) > 0
    assert "model_version" in data


def test_predict_accepts_custom_as_of_date_for_prospective_t7():
    resp = client.post(
        "/predict",
        json={"title": "Upcoming Movie", "release_year": 2026, "as_of_date": "2026-12-01"},
    )
    assert resp.status_code == 200
    assert resp.json()["as_of_date"] == "2026-12-01"


def test_predictions_history_endpoint():
    resp = client.get("/predictions/history")
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)


def test_predict_handles_movie_not_found(monkeypatch):
    detail = "Movie tt99999999 not found"

    def missing_movie(request):
        assert request.imdb_id == "tt99999999"
        raise MovieNotFoundError(detail)

    monkeypatch.setattr(api._service, "predict", missing_movie)
    resp = client.post("/predict", json={"imdb_id": "tt99999999"})

    assert resp.status_code == 404
    assert resp.json() == {"detail": detail}
