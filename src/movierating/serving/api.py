"""FastAPI application theo Prediction API Contract (Owner: TV5)."""

from typing import Any

from fastapi import FastAPI, HTTPException

from movierating.config import settings
from movierating.ingestion.ondemand import MovieNotFoundError
from movierating.schemas import PredictRequest, PredictResponse
from movierating.serving.service import (
    MockPredictionService,
    PredictionService,
    RealPredictionService,
)


def create_service() -> PredictionService:
    """Chon MockPredictionService hoac RealPredictionService dua vao settings.USE_MOCK."""
    if settings.USE_MOCK:
        return MockPredictionService()
    return RealPredictionService()


app = FastAPI(
    title="Movie Rating Prediction API",
    version="0.1.0",
    description="Pre-release IMDb rating prediction with Conformal Interval & SHAP.",
)
_service: PredictionService = create_service()


@app.get("/health")
def health() -> dict[str, str]:
    """Kiem tra trang thai song cua API."""
    mode = "mock" if settings.USE_MOCK else "production"
    return {"status": "ok", "mode": mode}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    """Du doan diem IMDb cho 1 bo phim moi kem khoang tin cay va giai thich SHAP."""
    try:
        return _service.predict(req)
    except MovieNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/predictions/history")
def predictions_history(limit: int = 50) -> list[dict[str, Any]]:
    """Tra ve lich su cac phim da du doan (phuc vu Tab Live Tracking tren UI)."""
    return _service.get_history(limit=limit)
