"""FastAPI application theo Prediction API Contract (Owner: TV5)."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query

from movierating.config import settings
from movierating.ingestion.ondemand import MovieNotFoundError
from movierating.schemas import PredictRequest, PredictResponse
from movierating.serving.service import (
    MockPredictionService,
    PredictionService,
    RealPredictionService,
    ServiceNotReadyError,
)

logger = logging.getLogger(__name__)


def create_service() -> PredictionService:
    """Chon MockPredictionService hoac RealPredictionService (tu dong gan TV3 handover neu co)."""
    if settings.USE_MOCK:
        return MockPredictionService()
    handover_dir = settings.MODELS_DIR / "IMDb_Model_Handover"
    for experiment in ("E02_Jina_TabM", "E01_TabM"):
        if (handover_dir / f"{experiment}.pt").is_file():
            return RealPredictionService(
                model_handover_dir=handover_dir,
                experiment=experiment,
            )
    return RealPredictionService()


_service: PredictionService = create_service()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Nap san model/PeopleHistoryIndex khi khoi dong va dong DB sach khi tat."""
    startup_fn = getattr(_service, "startup", None)
    if callable(startup_fn):
        try:
            startup_fn()
        except ServiceNotReadyError as exc:
            logger.warning("API started with unready service: %s", exc)
    yield
    close_fn = getattr(_service, "close", None)
    if callable(close_fn):
        close_fn()


app = FastAPI(
    title="Movie Rating Prediction API",
    version="0.2.0",
    description="Pre-release IMDb rating prediction (38 tabular + text) with TabM + Jina v5 Nano.",
    lifespan=lifespan,
)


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
    except ServiceNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/predictions/history")
def predictions_history(
    limit: int = Query(default=50, ge=1, le=500),
) -> list[dict[str, Any]]:
    """Tra ve lich su cac phim da du doan (phuc vu Tab Live Tracking tren UI)."""
    try:
        return _service.get_history(limit=limit)
    except ServiceNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
