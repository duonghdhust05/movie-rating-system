"""Tier 2 Contract & E2E Integration Tests: RealPredictionService (TV1 -> TV2 -> Stub TV4 -> DB)."""

from pathlib import Path
from time import perf_counter

import pandas as pd
import pytest

from movierating.ingestion.ondemand import MovieNotFoundError
from movierating.preparation.transformer import FEATURE_COLUMNS, FeatureTransformer
from movierating.schemas import PredictRequest, ShapFactor
from movierating.serving.service import (
    ModelPredictionResult,
    RealPredictionService,
    ServiceNotReadyError,
)
from tests.conftest import seed_transformer_db

pytestmark = pytest.mark.contract


class _StubModelPredictor:
    """Stub DI thay cho adapter MLflow/Conformal/SHAP cua TV4 truoc Gate 2B."""

    def __init__(self) -> None:
        self.last_columns: list[str] = []

    def predict_and_explain(self, feature_row: pd.DataFrame) -> ModelPredictionResult:
        self.last_columns = list(feature_row.columns)
        return ModelPredictionResult(
            y_hat=7.65,
            ci_lower=6.95,
            ci_upper=8.35,
            coverage=0.80,
            top_factors=[
                ShapFactor(
                    feature="director_prev_avg_rating",
                    value=None
                    if pd.isna(feature_row.iloc[0]["director_prev_avg_rating"])
                    else float(feature_row.iloc[0]["director_prev_avg_rating"]),
                    shap_impact=0.42,
                ),
                ShapFactor(
                    feature="runtime_minutes",
                    value=None
                    if pd.isna(feature_row.iloc[0]["runtime_minutes"])
                    else float(feature_row.iloc[0]["runtime_minutes"]),
                    shap_impact=0.15,
                ),
            ],
            model_version="stub-lgbm-v0.1",
        )


def test_real_service_e2e_veteran_predict_persists_and_joins_history(tmp_path: Path) -> None:
    """[E2E-TV5-01] RealPredictionService chains TV1 DuckDB -> TV2 33 cols -> DB persist/history."""
    conn = seed_transformer_db()
    try:
        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
        )
        transformer.fit_transform_batch(conn)

        predictor = _StubModelPredictor()
        service = RealPredictionService(
            db_conn=conn,
            models_dir=tmp_path / "models",
            predictor=predictor,
        )
        service.startup()

        t0 = perf_counter()
        resp = service.predict(PredictRequest(imdb_id="tt_val_2024"))
        elapsed_ms = (perf_counter() - t0) * 1000.0

        assert predictor.last_columns == list(FEATURE_COLUMNS)
        assert len(predictor.last_columns) == 33
        assert resp.imdb_id == "tt_val_2024"
        assert resp.data_source == "imdb_tsv"
        assert resp.model_version == "stub-lgbm-v0.1"
        assert resp.warnings == []
        assert 1.0 <= resp.confidence_interval.lower <= resp.predicted_rating
        assert resp.predicted_rating <= resp.confidence_interval.upper <= 10.0
        assert elapsed_ms < 200.0

        history = service.get_history(limit=10)
        assert len(history) == 1
        assert history[0]["imdb_id"] == "tt_val_2024"
        assert history[0]["y_hat"] == pytest.approx(7.65)
        assert history[0]["actual_rating"] == pytest.approx(7.6)
        assert history[0]["actual_num_votes"] == 300
    finally:
        conn.close()


def test_real_service_emits_debut_and_missing_runtime_warnings(tmp_path: Path) -> None:
    """[E2E-TV5-02] Debut director/cast & missing runtime emit clear warnings in PredictResponse."""
    conn = seed_transformer_db()
    try:
        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
        )
        transformer.fit_transform_batch(conn)

        conn.execute(
            """
            INSERT INTO movies_raw (
                tconst, primary_title, original_title, start_year, runtime_minutes, genres
            )
            VALUES ('tt_debut_2026', 'Debut Indie 2026', 'Debut Indie 2026', 2026, NULL, 'Drama')
            """
        )

        service = RealPredictionService(
            db_conn=conn,
            models_dir=tmp_path / "models",
            predictor=_StubModelPredictor(),
        )
        resp = service.predict(PredictRequest(imdb_id="tt_debut_2026"))

        assert len(resp.warnings) == 3
        assert any("Dao dien moi" in w for w in resp.warnings)
        assert any("Dan dien vien chinh" in w for w in resp.warnings)
        assert any("runtime_minutes" in w for w in resp.warnings)
    finally:
        conn.close()


def test_real_service_not_found_and_unconfigured_predictor_fail_closed(tmp_path: Path) -> None:
    """[E2E-TV5-03] Missing movie raises MovieNotFoundError; missing model raises 503 error."""
    conn = seed_transformer_db()
    try:
        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
        )
        transformer.fit_transform_batch(conn)

        service = RealPredictionService(db_conn=conn, models_dir=tmp_path / "models")
        with pytest.raises(MovieNotFoundError):
            service.predict(PredictRequest(imdb_id="tt_does_not_exist"))

        with pytest.raises(ServiceNotReadyError, match="Production MLflow model"):
            service.predict(PredictRequest(imdb_id="tt_val_2024"))
    finally:
        conn.close()
