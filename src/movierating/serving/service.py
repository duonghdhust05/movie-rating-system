"""Service layer cho FastAPI: Mock Mode (Wave 1), Real E2E & TV3 TabM+Jina Adapter (TV5)."""

import importlib.util
import json
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol
from uuid import uuid4

import numpy as np
import pandas as pd

from movierating.config import settings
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


TV3_VALID_EXPERIMENTS: frozenset[str] = frozenset({"E01_TabM", "E02_Jina_TabM"})
_DEFAULT_CONFORMAL_HALF_WIDTH = 1.35
_GAUSSIAN_80_Z = 1.2815515655446004


def _load_tv3_predictor_class(inference_path: Path) -> type[Any]:
    """Nap dong class `IMDbRatingPredictor` tu goi ban giao `inference.py` cua TV3."""
    module_name = f"movierating_tv3_handover_{abs(hash(str(inference_path.resolve())))}"
    spec = importlib.util.spec_from_file_location(module_name, inference_path)
    if spec is None or spec.loader is None:
        raise ServiceNotReadyError(f"Cannot load TV3 inference module from {inference_path}")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise ServiceNotReadyError(
            f"Failed to import TV3 inference module ({inference_path}): {exc}"
        ) from exc
    predictor_cls = getattr(module, "IMDbRatingPredictor", None)
    if predictor_cls is None or not isinstance(predictor_cls, type):
        raise ServiceNotReadyError(
            f"TV3 inference module {inference_path} is missing class 'IMDbRatingPredictor'"
        )
    return predictor_cls


def _format_factor_value(feature_name: str, feature_row: pd.DataFrame) -> Any:
    """Chuan hoa gia tri hien thi cho ShapFactor tu dong dac trung goc."""
    row = feature_row.iloc[0]
    if feature_name == "movie_text":
        text = str(row.get("movie_text", ""))
        return text if len(text) <= 120 else f"{text[:117]}..."
    if feature_name in feature_row.columns:
        val = row[feature_name]
        if pd.isna(val):
            return None
        if isinstance(val, np.integer | int):
            return int(val)
        if isinstance(val, np.floating | float):
            return round(float(val), 4)
        return val
    return None


def _compute_occlusion_factors(
    predictor: Any,
    feature_row: pd.DataFrame,
    x_tab: np.ndarray,
    x_text: np.ndarray | None,
    y_hat: float,
    *,
    top_k: int = 5,
) -> list[ShapFactor]:
    """Tinh dong gop cuc bo (leave-one-feature-out) bang 1 lan forward batch tren TabM."""
    tab_cfg = getattr(predictor, "tab_config", None)
    if tab_cfg is None or "feature_cols" not in tab_cfg:
        return []
    tab_cols = [str(col) for col in list(tab_cfg["feature_cols"])]
    if len(tab_cols) != x_tab.shape[1]:
        return []

    base_vec = np.concatenate([x_tab, x_text], axis=1) if x_text is not None else x_tab
    candidates: list[tuple[str, np.ndarray]] = []

    for idx, col_name in enumerate(tab_cols):
        if abs(float(x_tab[0, idx])) < 1e-6:
            continue
        perturbed = base_vec.copy()
        perturbed[0, idx] = 0.0
        candidates.append((col_name, perturbed[0]))

    if x_text is not None and x_text.shape[1] > 0:
        perturbed_text = base_vec.copy()
        perturbed_text[0, x_tab.shape[1] :] = 0.0
        candidates.append(("movie_text", perturbed_text[0]))

    if not candidates:
        return []

    batch = np.stack([vec for _, vec in candidates], axis=0).astype(np.float32)
    perturbed_preds = np.asarray(predictor.predict_matrix(batch), dtype=np.float64)
    if len(perturbed_preds) != len(candidates):
        return []

    factors: list[ShapFactor] = []
    for (name, _), alt_pred in zip(candidates, perturbed_preds.tolist(), strict=True):
        if not math.isfinite(alt_pred):
            continue
        factors.append(
            ShapFactor(
                feature=name,
                value=_format_factor_value(name, feature_row),
                shap_impact=round(float(y_hat - alt_pred), 4),
            )
        )
    factors.sort(key=lambda item: abs(item.shap_impact), reverse=True)
    return factors[:top_k]


class IMDbRatingPredictorAdapter:
    """Adapter noi `FeatureTransformer` (40 cot) voi goi `IMDbRatingPredictor` cua TV3.

    Ho tro ca Dependency Injection (`predictor=...`) cho kiem thu offline lan nap dong tu
    thu muc ban giao `IMDb_Model_Handover/` (`E02_Jina_TabM.pt` / `E01_TabM.pt`).
    """

    def __init__(
        self,
        *,
        model_dir: Path | str | None = None,
        experiment: str = "E02_Jina_TabM",
        device: str | None = None,
        predictor: Any | None = None,
        conformal_half_width: float | None = None,
        coverage: float = 0.80,
        model_version: str | None = None,
        explainer_fn: Callable[[pd.DataFrame, float], list[ShapFactor]] | None = None,
    ) -> None:
        if experiment not in TV3_VALID_EXPERIMENTS:
            raise ValueError(
                f"Unsupported TV3 experiment {experiment!r}; expected one of "
                f"{sorted(TV3_VALID_EXPERIMENTS)}"
            )
        if not (0.0 < coverage < 1.0):
            raise ValueError(f"coverage must be in (0, 1), got {coverage!r}")
        if conformal_half_width is not None and (
            not math.isfinite(conformal_half_width) or conformal_half_width <= 0.0
        ):
            raise ValueError(
                "conformal_half_width must be a positive finite float, "
                f"got {conformal_half_width!r}"
            )

        self._model_dir = Path(model_dir) if model_dir is not None else None
        self._experiment = experiment
        self._device = device
        self._predictor = predictor
        self._explicit_half_width = conformal_half_width
        self._half_width = (
            float(conformal_half_width)
            if conformal_half_width is not None
            else _DEFAULT_CONFORMAL_HALF_WIDTH
        )
        self._coverage = float(coverage)
        self._model_version = model_version or experiment
        self._explainer_fn = explainer_fn
        self._initialized = False

    def _validate_handover_dir(self, model_dir: Path) -> None:
        required = [f"{self._experiment}.pt", "tabular_preprocessing.npz", "inference.py"]
        if self._experiment == "E02_Jina_TabM":
            required.extend(["text_preprocessing.npz", "embedding_config.json"])
        missing = [name for name in required if not (model_dir / name).is_file()]
        if missing:
            raise ServiceNotReadyError(
                f"Missing required TV3 model artifact(s) in {model_dir}: {missing}"
            )

    def _load_calibration(self) -> None:
        if self._explicit_half_width is not None or self._model_dir is None:
            return

        calib_json = self._model_dir / "conformal_calibration.json"
        if calib_json.is_file():
            payload = json.loads(calib_json.read_text(encoding="utf-8"))
            q_hat = payload.get("q_hat")
            if isinstance(q_hat, int | float) and math.isfinite(float(q_hat)) and float(q_hat) > 0:
                self._half_width = float(q_hat)
            cov = payload.get("coverage")
            if isinstance(cov, int | float) and 0.0 < float(cov) < 1.0:
                self._coverage = float(cov)
            return

        val_csv = self._model_dir / "validation_results.csv"
        if val_csv.is_file():
            val_df = pd.read_csv(val_csv)
            if "experiment" in val_df.columns and "RMSE" in val_df.columns:
                matched = val_df.loc[val_df["experiment"] == self._experiment, "RMSE"]
                if not matched.empty and math.isfinite(float(matched.iloc[0])):
                    self._half_width = round(float(matched.iloc[0]) * _GAUSSIAN_80_Z, 4)

    def startup(self) -> None:
        """Nap 1 lan checkpoint TabM + Jina encoder + hieu chinh Conformal luc khoi dong."""
        if self._initialized and self._predictor is not None:
            return

        if self._predictor is None:
            if self._model_dir is None:
                raise ServiceNotReadyError(
                    "TV3 model artifact directory is not configured for IMDbRatingPredictorAdapter."
                )
            self._validate_handover_dir(self._model_dir)
            predictor_cls = _load_tv3_predictor_class(self._model_dir / "inference.py")
            try:
                self._predictor = predictor_cls(
                    model_dir=str(self._model_dir),
                    experiment=self._experiment,
                    device=self._device,
                )
            except Exception as exc:
                raise ServiceNotReadyError(
                    f"Failed to initialize TV3 IMDbRatingPredictor ({self._experiment}): {exc}"
                ) from exc

        if self._experiment == "E02_Jina_TabM":
            load_encoder_fn = getattr(self._predictor, "load_encoder", None)
            if callable(load_encoder_fn):
                try:
                    load_encoder_fn()
                except Exception as exc:
                    raise ServiceNotReadyError(
                        f"Failed to load Jina text encoder for {self._experiment}: {exc}"
                    ) from exc

        self._load_calibration()
        self._initialized = True

    def _ensure_predictor(self) -> Any:
        if not self._initialized or self._predictor is None:
            self.startup()
        return self._predictor

    def predict_and_explain(self, feature_row: pd.DataFrame) -> ModelPredictionResult:
        """Chay suy luan TV3 (TabM / Jina+TabM) tren 1 dong 40 cot va sinh top factors."""
        if not isinstance(feature_row, pd.DataFrame) or len(feature_row) != 1:
            raise ValueError("feature_row must be a single-row pandas DataFrame")

        predictor = self._ensure_predictor()
        if self._experiment == "E02_Jina_TabM":
            if "movie_text" not in feature_row.columns or pd.isna(
                feature_row.iloc[0]["movie_text"]
            ):
                raise ValueError("feature_row is missing required non-null 'movie_text' column")

        has_matrix_api = all(
            callable(getattr(predictor, attr, None))
            for attr in ("preprocess_tabular", "predict_matrix")
        )
        x_tab: np.ndarray | None = None
        x_text: np.ndarray | None = None

        if has_matrix_api and (
            self._experiment == "E01_TabM" or callable(getattr(predictor, "preprocess_text", None))
        ):
            x_tab = np.asarray(predictor.preprocess_tabular(feature_row), dtype=np.float32)
            if self._experiment == "E02_Jina_TabM":
                texts = [str(feature_row.iloc[0]["movie_text"])]
                x_text = np.asarray(predictor.preprocess_text(texts), dtype=np.float32)
                x_input = np.concatenate([x_tab, x_text], axis=1)
            else:
                x_input = x_tab
            preds = np.asarray(predictor.predict_matrix(x_input), dtype=np.float64)
        else:
            preds = np.asarray(predictor.predict(feature_row), dtype=np.float64)

        if preds.size != 1 or not math.isfinite(float(preds.reshape(-1)[0])):
            raise ServiceNotReadyError(
                f"TV3 predictor ({self._experiment}) returned invalid prediction: {preds!r}"
            )
        y_hat = float(preds.reshape(-1)[0])

        if self._explainer_fn is not None:
            top_factors = list(self._explainer_fn(feature_row, y_hat))[:5]
        elif x_tab is not None and callable(getattr(predictor, "predict_matrix", None)):
            top_factors = _compute_occlusion_factors(
                predictor, feature_row, x_tab, x_text, y_hat, top_k=5
            )
        else:
            top_factors = []

        return ModelPredictionResult(
            y_hat=y_hat,
            ci_lower=y_hat - self._half_width,
            ci_upper=y_hat + self._half_width,
            coverage=self._coverage,
            top_factors=top_factors,
            model_version=self._model_version,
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
            "Debut director (no prior movie history in cohort): "
            "prediction uncertainty may be higher."
        )
    if int(row.get("is_debut_cast", 0)) == 1:
        warnings.append("Lead cast has no prior movie history in cohort.")
    if pd.isna(row.get("runtime_minutes")):
        warnings.append("Missing movie runtime (runtime_minutes).")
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
                "actual_num_votes": 750000,
                "snapshot_date": "2023-08-01",
                "prospective_eligible": True,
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
            warnings=["Running in Mock mode (USE_MOCK=true) for parallel development."],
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
                "actual_num_votes": None,
                "snapshot_date": None,
                "prospective_eligible": False,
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
        model_handover_dir: Path | str | None = None,
        experiment: str = "E02_Jina_TabM",
    ) -> None:
        self._db_url = db_url
        self._db_conn = db_conn
        self._owns_conn = db_conn is None
        self._models_dir = models_dir
        self._transformer = transformer
        if predictor is not None:
            self._predictor: ModelPredictor = predictor
        elif model_handover_dir is not None:
            self._predictor = IMDbRatingPredictorAdapter(
                model_dir=model_handover_dir,
                experiment=experiment,
            )
        else:
            self._predictor = UnconfiguredModelPredictor()
        self._started = False

    def startup(self) -> None:
        """Nap san ket noi DB, schema, PeopleHistoryIndex va model TV3 vao RAM 1 lan."""
        if self._started:
            return
        try:
            if self._db_conn is None:
                self._db_conn = get_connection(self._db_url)
                self._owns_conn = True
            ensure_schema(self._db_conn)
            if self._transformer is None:
                self._transformer = FeatureTransformer(models_dir=self._models_dir).load_artifacts()
            predictor_startup = getattr(self._predictor, "startup", None)
            if callable(predictor_startup):
                predictor_startup()
            self._started = True
        except ServiceNotReadyError:
            raise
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

        # 2. TV2: Bien doi sang dung 40 cot (38 tabular + primary_title + movie_text)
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
                    snapshot_date,
                    average_rating,
                    num_votes,
                    ROW_NUMBER() OVER (PARTITION BY tconst ORDER BY snapshot_date DESC) AS rn
                FROM rating_snapshots
                WHERE average_rating IS NOT NULL AND num_votes IS NOT NULL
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
                r.snapshot_date AS actual_snapshot_date,
                COALESCE(
                    r.average_rating IS NOT NULL
                    AND r.num_votes IS NOT NULL
                    AND r.num_votes >= ?
                    AND CAST(p.predicted_at AS DATE) <= r.snapshot_date,
                    FALSE
                ) AS prospective_eligible,
                p.model_version,
                p.data_source
            FROM predictions AS p
            LEFT JOIN latest_ratings AS r
                ON p.tconst = r.tconst AND r.rn = 1
            ORDER BY p.predicted_at DESC
            LIMIT ?
            """,
            [int(settings.MIN_NUM_VOTES), int(limit)],
        ).fetchall()

        history: list[dict[str, Any]] = []
        for row in rows:
            as_of_val = row[3]
            pred_at_val = row[4]
            snap_val = row[10]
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
                    "snapshot_date": (
                        snap_val.isoformat() if hasattr(snap_val, "isoformat") else str(snap_val)
                    )
                    if snap_val is not None
                    else None,
                    "prospective_eligible": bool(row[11]),
                    "model_version": row[12],
                    "data_source": row[13],
                }
            )
        return history
