"""Service layer cho FastAPI: Mock Mode (Wave 1) va Real End-to-End 33 Features (TV5)."""

import json
import logging
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol
from uuid import uuid4

import pandas as pd

from movierating.ingestion.ondemand import fetch_movie_ondemand
from movierating.preparation.transformer import FeatureTransformer
from movierating.schemas import (
    ConfidenceInterval,
    PredictRequest,
    PredictResponse,
    ShapFactor,
)
from movierating.storage.db import ensure_schema, get_connection

logger = logging.getLogger(__name__)


class ServiceNotReadyError(RuntimeError):
    """Nem ra khi model Production hoac ket noi DB chua san sang (HTTP 503)."""


@dataclass(frozen=True)
class ModelPredictionResult:
    """Ket qua du doan + khoang tin cay + SHAP tu adapter cua TV3/TV4."""

    y_hat: float
    ci_lower: float
    ci_upper: float
    coverage: float
    top_factors: list[ShapFactor]
    model_version: str


class ModelPredictor(Protocol):
    """Giao dien DI cho adapter MLflow + Conformal + SHAP (TV4 cam vao Wave 2/3)."""

    def predict_and_explain(self, feature_row: pd.DataFrame) -> ModelPredictionResult: ...


class UnconfiguredModelPredictor:
    """Adapter fail-closed mac dinh khi USE_MOCK=false nhung chua co model Production."""

    def predict_and_explain(self, feature_row: pd.DataFrame) -> ModelPredictionResult:
        _ = feature_row
        raise ServiceNotReadyError(
            "Production MLflow model is not configured yet (awaiting TV3/TV4 Gate 2B)."
        )


class PredictionService(Protocol):
    """Giao dien chung cho MockPredictionService va RealPredictionService."""

    def predict(self, req: PredictRequest) -> PredictResponse: ...

    def get_history(self, limit: int = 50) -> list[dict[str, Any]]: ...


def _build_feature_warnings(feature_row: pd.DataFrame) -> list[str]:
    """Sinh canh bao minh bach khi phim thieu thong tin lich su hoac thoi luong."""
    if feature_row.empty:
        return []
    row = feature_row.iloc[0]
    warnings: list[str] = []
    if int(row.get("is_debut_director", 0)) == 1:
        warnings.append(
            "Dao dien moi (chua co lich su phim truoc do trong cohort): do bat dinh co the cao hon."
        )
    if int(row.get("is_debut_cast", 0)) == 1:
        warnings.append("Dan dien vien chinh chua co lich su phim truoc do trong cohort.")
    if pd.isna(row.get("runtime_minutes")):
        warnings.append("Thieu thong tin thoi luong phim (runtime_minutes).")
    return warnings


def _clamp_prediction_bounds(
    y_hat: float,
    ci_lower: float,
    ci_upper: float,
) -> tuple[float, float, float]:
    clamped_y = max(1.0, min(10.0, float(y_hat)))
    clamped_lo = max(1.0, min(clamped_y, float(ci_lower)))
    clamped_hi = min(10.0, max(clamped_y, float(ci_upper)))
    return round(clamped_y, 3), round(clamped_lo, 3), round(clamped_hi, 3)


def _resolve_as_of_date(raw_movie: dict[str, Any], req: PredictRequest) -> date:
    if req.as_of_date is not None:
        return req.as_of_date
    raw_as_of = raw_movie.get("as_of_date")
    if isinstance(raw_as_of, date):
        return raw_as_of
    year = raw_movie.get("release_year") or req.release_year
    if isinstance(year, int) and 1888 <= year <= 2100:
        return date(year, 7, 15)
    return date.today()


class MockPredictionService:
    """Service gia lap hoat dong ngay tu Day 0 theo API Contract 33 Features."""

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

    def startup(self) -> None:
        """No-op hook tuong thich FastAPI lifespan."""

    def close(self) -> None:
        """No-op hook tuong thich FastAPI lifespan."""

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
    """Service tich hop that 5 chang: TV1 DuckDB -> TV2 33 Features -> TV4 Model/SHAP -> DB.

    Ho tro Dependency Injection cho `predictor` (MLflow + Conformal + SHAP), nap 1 lan luc
    startup FastAPI (`PeopleHistoryIndex` trong RAM) va ghi log do tre tung chang (`NFR-OB-01`).
    """

    def __init__(
        self,
        *,
        db_url: str | None = None,
        db_conn: Any = None,
        transformer: FeatureTransformer | None = None,
        predictor: ModelPredictor | None = None,
        models_dir: Path | None = None,
    ) -> None:
        self._db_url = db_url
        self._db_conn = db_conn
        self._owns_conn = db_conn is None
        self._models_dir = models_dir
        self._transformer = transformer
        self._predictor: ModelPredictor = predictor or UnconfiguredModelPredictor()
        self._started = False

    def startup(self) -> None:
        """Nap san ket noi DB, schema va PeopleHistoryIndex vao RAM 1 lan duy nhat."""
        if self._started:
            return
        try:
            if self._db_conn is None:
                self._db_conn = get_connection(self._db_url)
                self._owns_conn = True
            ensure_schema(self._db_conn)
            if self._transformer is None:
                self._transformer = FeatureTransformer(models_dir=self._models_dir).load_artifacts()
            self._started = True
        except Exception as exc:
            raise ServiceNotReadyError(f"Failed to initialize prediction service: {exc}") from exc

    def close(self) -> None:
        """Dong ket noi DB thuoc quyen so huu khi FastAPI tat."""
        if self._owns_conn and self._db_conn is not None:
            self._db_conn.close()
            self._db_conn = None
        self._started = False

    def _ensure_ready(self) -> tuple[Any, FeatureTransformer]:
        if not self._started:
            self.startup()
        if self._db_conn is None or self._transformer is None:
            raise ServiceNotReadyError("Prediction service is not initialized.")
        return self._db_conn, self._transformer

    def _persist_prediction(
        self,
        conn: Any,
        *,
        response: PredictResponse,
        predicted_at: datetime,
    ) -> str:
        prediction_id = str(uuid4())
        explanation_json = json.dumps(
            [factor.model_dump() for factor in response.top_factors],
            ensure_ascii=False,
        )
        conn.execute(
            """
            INSERT INTO predictions (
                prediction_id,
                tconst,
                query_title,
                model_version,
                predicted_at,
                as_of_date,
                y_hat,
                ci_lower,
                ci_upper,
                explanation_json,
                data_source
            )
            VALUES (?, ?, ?, ?, ?, CAST(? AS DATE), ?, ?, ?, ?, ?)
            """,
            [
                prediction_id,
                response.imdb_id,
                response.title,
                response.model_version,
                predicted_at,
                response.as_of_date.isoformat(),
                response.predicted_rating,
                response.confidence_interval.lower,
                response.confidence_interval.upper,
                explanation_json,
                response.data_source,
            ],
        )
        return prediction_id

    def predict(self, req: PredictRequest) -> PredictResponse:
        """Chay du 5 chang End-to-End co do tre chi tiet va luu bang `predictions`."""
        conn, transformer = self._ensure_ready()
        t_start = perf_counter()

        # 1. TV1: Tra cuu metadata + credits IMDb tu DuckDB
        t0 = perf_counter()
        raw_movie = fetch_movie_ondemand(
            imdb_id=req.imdb_id,
            title=req.title,
            release_year=req.release_year,
            as_of_date=req.as_of_date,
            db_conn=conn,
        )
        fetch_ms = (perf_counter() - t0) * 1000.0

        # 2. TV2: Bien doi sang dung 33 cot feature IMDb sach
        t1 = perf_counter()
        feature_row = transformer.transform_single_movie(raw_movie, db_conn=conn)
        warnings = _build_feature_warnings(feature_row)
        transform_ms = (perf_counter() - t1) * 1000.0

        # 3 & 4. TV4: Du doan + khoang tin cay Conformal + Top-5 SHAP
        t2 = perf_counter()
        pred = self._predictor.predict_and_explain(feature_row)
        infer_shap_ms = (perf_counter() - t2) * 1000.0

        y_hat, ci_lower, ci_upper = _clamp_prediction_bounds(
            pred.y_hat, pred.ci_lower, pred.ci_upper
        )
        response = PredictResponse(
            imdb_id=str(raw_movie["tconst"]),
            title=str(raw_movie["title"]),
            as_of_date=_resolve_as_of_date(raw_movie, req),
            predicted_rating=y_hat,
            confidence_interval=ConfidenceInterval(
                lower=ci_lower,
                upper=ci_upper,
                coverage=pred.coverage,
            ),
            top_factors=pred.top_factors[:5],
            model_version=pred.model_version,
            data_source=str(raw_movie.get("data_source", "imdb_tsv")),
            warnings=warnings,
        )

        # 5. Luu vet vao bang predictions
        t3 = perf_counter()
        predicted_at = datetime.now(UTC).replace(tzinfo=None)
        prediction_id = self._persist_prediction(conn, response=response, predicted_at=predicted_at)
        persist_ms = (perf_counter() - t3) * 1000.0
        total_ms = (perf_counter() - t_start) * 1000.0

        logger.info(
            "predict_completed prediction_id=%s tconst=%s fetch_ms=%.2f transform_ms=%.2f "
            "infer_shap_ms=%.2f persist_ms=%.2f total_ms=%.2f",
            prediction_id,
            response.imdb_id,
            fetch_ms,
            transform_ms,
            infer_shap_ms,
            persist_ms,
            total_ms,
        )
        return response

    def get_history(self, limit: int = 50) -> list[dict[str, Any]]:
        """Doc lich su tu bang `predictions` join `rating_snapshots` moi nhat (neu co)."""
        conn, _ = self._ensure_ready()
        rows = conn.execute(
            """
            WITH latest_ratings AS (
                SELECT
                    tconst,
                    average_rating,
                    num_votes,
                    ROW_NUMBER() OVER (PARTITION BY tconst ORDER BY snapshot_date DESC) AS rn
                FROM rating_snapshots
            )
            SELECT
                p.prediction_id,
                p.tconst,
                p.query_title,
                p.as_of_date,
                p.predicted_at,
                p.y_hat,
                p.ci_lower,
                p.ci_upper,
                r.average_rating AS actual_rating,
                r.num_votes AS actual_num_votes,
                p.model_version,
                p.data_source
            FROM predictions AS p
            LEFT JOIN latest_ratings AS r
                ON p.tconst = r.tconst AND r.rn = 1
            ORDER BY p.predicted_at DESC
            LIMIT ?
            """,
            [int(limit)],
        ).fetchall()

        history: list[dict[str, Any]] = []
        for row in rows:
            as_of_val = row[3]
            pred_at_val = row[4]
            history.append(
                {
                    "prediction_id": row[0],
                    "imdb_id": row[1],
                    "title": row[2],
                    "as_of_date": as_of_val.isoformat()
                    if hasattr(as_of_val, "isoformat")
                    else str(as_of_val),
                    "predicted_at": pred_at_val.isoformat()
                    if hasattr(pred_at_val, "isoformat")
                    else str(pred_at_val),
                    "y_hat": float(row[5]),
                    "ci_lower": float(row[6]),
                    "ci_upper": float(row[7]),
                    "actual_rating": float(row[8]) if row[8] is not None else None,
                    "actual_num_votes": int(row[9]) if row[9] is not None else None,
                    "model_version": row[10],
                    "data_source": row[11],
                }
            )
        return history
