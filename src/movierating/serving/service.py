"""Service layer cho FastAPI: ho tro Mock Mode (Day 0) va Real End-to-End (Wave 2) (Owner: TV5)."""

from datetime import date
from typing import Any, Protocol

from movierating.schemas import (
    ConfidenceInterval,
    PredictRequest,
    PredictResponse,
    ShapFactor,
)


class PredictionService(Protocol):
    """Giao dien chung cho MockPredictionService va RealPredictionService."""

    def predict(self, req: PredictRequest) -> PredictResponse:
        ...

    def get_history(self, limit: int = 50) -> list[dict[str, Any]]:
        ...


class MockPredictionService:
    """Service gia lap hoat dong ngay tu Day 0 theo API Contract v0.1."""

    def __init__(self) -> None:
        self._history: list[dict[str, Any]] = [
            {
                "imdb_id": "tt15398776",
                "title": "Oppenheimer",
                "as_of_date": "2023-07-21",
                "y_hat": 8.12,
                "ci_lower": 7.42,
                "ci_upper": 8.82,
                "actual_rating": 8.30,
                "model_version": "mock-v0.1",
            }
        ]

    def predict(self, req: PredictRequest) -> PredictResponse:
        resolved_title = req.title or f"Sample Movie ({req.imdb_id})"
        resolved_id = req.imdb_id or "tt0000000"
        year = req.release_year or 2026
        resolved_as_of = req.as_of_date or date(year, 7, 15)
        response = PredictResponse(
            imdb_id=resolved_id,
            title=resolved_title,
            as_of_date=resolved_as_of,
            predicted_rating=7.45,
            confidence_interval=ConfidenceInterval(lower=6.75, upper=8.15, coverage=0.80),
            top_factors=[
                ShapFactor(feature="director_prev_avg_rating", value=7.90, shap_impact=0.45),
                ShapFactor(feature="cast_top3_prev_avg_rating", value=7.35, shap_impact=0.21),
                ShapFactor(feature="runtime_minutes", value=142, shap_impact=0.12),
                ShapFactor(feature="genre_Drama", value=1, shap_impact=0.08),
            ],
            model_version="mock-v0.1",
            data_source="mock_service",
            warnings=["Dang chay che do Mock (USE_MOCK=true) de phat trien song song."],
        )
        self._history.insert(
            0,
            {
                "imdb_id": response.imdb_id,
                "title": response.title,
                "as_of_date": response.as_of_date.isoformat(),
                "y_hat": response.predicted_rating,
                "ci_lower": response.confidence_interval.lower,
                "ci_upper": response.confidence_interval.upper,
                "actual_rating": None,
                "model_version": response.model_version,
            },
        )
        self._history = self._history[:100]
        return response

    def get_history(self, limit: int = 50) -> list[dict[str, Any]]:
        return self._history[:limit]


class RealPredictionService:
    """Service tich hop that: TV1 fetch_movie_ondemand -> TV2 FeatureTransformer -> TV4 Model/SHAP.

    Truyen req.as_of_date (neu co, vd T-7) xuong TV1/TV2 va giu nguyen data_source
    ('imdb_tsv') trong PredictResponse theo contract 33 features IMDb sach.
    """

    def predict(self, req: PredictRequest) -> PredictResponse:
        raise NotImplementedError(
            "TODO(TV5 - Wave 2): Noi TV1.fetch_movie_ondemand + TV2.FeatureTransformer "
            "+ TV4.MLflow/SHAP"
        )

    def get_history(self, limit: int = 50) -> list[dict[str, Any]]:
        raise NotImplementedError("TODO(TV5 - Wave 2): Doc lich su tu bang predictions trong DB")
