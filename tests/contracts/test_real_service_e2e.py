"""Tier 2 Contract & E2E Integration Tests: RealPredictionService (TV1 -> TV2 -> Stub TV4 -> DB)."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pytest

from movierating.ingestion.ondemand import MovieNotFoundError
from movierating.preparation.transformer import FEATURE_COLUMNS, TEXT_COLUMNS, FeatureTransformer
from movierating.schemas import PredictRequest, ShapFactor
from movierating.serving.service import (
    IMDbRatingPredictorAdapter,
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

        assert predictor.last_columns == list(FEATURE_COLUMNS) + list(TEXT_COLUMNS)
        assert len(predictor.last_columns) == 40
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
        assert history[0]["snapshot_date"] == "2025-01-01"
        assert history[0]["prospective_eligible"] is False
    finally:
        conn.close()


def test_real_service_history_prospective_eligibility_matches_tv4_rules(tmp_path: Path) -> None:
    """[E2E-TV5-04] get_history() flags eligible vs low-vote vs pre-prediction snapshots."""
    conn = seed_transformer_db()
    try:
        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
        )
        transformer.fit_transform_batch(conn)

        conn.executemany(
            "INSERT INTO movies_raw VALUES (?, ?, ?, ?, ?, ?)",
            [
                ("tt_elig_2026", "Eligible 2026", "Eligible 2026", 2026, 115, "Drama"),
                ("tt_low_votes_2026", "Low Votes 2026", "Low Votes 2026", 2026, 100, "Drama"),
            ],
        )
        conn.executemany(
            "INSERT INTO rating_snapshots VALUES (?, CAST(? AS DATE), ?, ?)",
            [
                ("tt_elig_2026", "2099-01-01", 7.9, 250),
                ("tt_low_votes_2026", "2099-01-01", 8.5, 45),
            ],
        )

        service = RealPredictionService(
            db_conn=conn,
            models_dir=tmp_path / "models",
            predictor=_StubModelPredictor(),
        )
        service.startup()
        service.predict(PredictRequest(imdb_id="tt_val_2024"))
        service.predict(PredictRequest(imdb_id="tt_low_votes_2026"))
        service.predict(PredictRequest(imdb_id="tt_elig_2026"))

        by_id = {row["imdb_id"]: row for row in service.get_history(limit=10)}
        assert by_id["tt_elig_2026"]["prospective_eligible"] is True
        assert by_id["tt_elig_2026"]["snapshot_date"] == "2099-01-01"
        assert by_id["tt_elig_2026"]["actual_num_votes"] == 250

        assert by_id["tt_low_votes_2026"]["prospective_eligible"] is False
        assert by_id["tt_low_votes_2026"]["actual_num_votes"] == 45

        assert by_id["tt_val_2024"]["prospective_eligible"] is False
        assert by_id["tt_val_2024"]["snapshot_date"] == "2025-01-01"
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
        assert any("Debut director" in w for w in resp.warnings)
        assert any("Lead cast" in w for w in resp.warnings)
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


class _FakeTV3Predictor:
    """Offline stand-in matching TV3 Cell 57 `IMDbRatingPredictor` interface."""

    def __init__(self, experiment: str = "E02_Jina_TabM") -> None:
        self.experiment = experiment
        self.encoder_loaded = False
        self.tab_config = {
            "selected_cols": np.array(
                [
                    "runtime_minutes",
                    "genre_Drama",
                    "director_prev_avg_rating",
                    "director_age",
                    "cast_top3_avg_age",
                ]
            ),
            "feature_cols": np.array(
                [
                    "runtime_minutes",
                    "genre_Drama",
                    "director_prev_avg_rating",
                    "director_age",
                    "cast_top3_avg_age",
                    "is_runtime_missing",
                ]
            ),
        }

    def load_encoder(self) -> None:
        self.encoder_loaded = True

    def preprocess_tabular(self, movies: pd.DataFrame) -> np.ndarray:
        row = movies.iloc[0]
        runtime_val = (
            0.0
            if pd.isna(row["runtime_minutes"])
            else (float(row["runtime_minutes"]) - 100.0) / 20.0
        )
        drama_val = float(row["genre_Drama"])
        dir_val = (
            0.0
            if pd.isna(row["director_prev_avg_rating"])
            else float(row["director_prev_avg_rating"]) - 6.0
        )
        dir_age = (
            0.0 if pd.isna(row["director_age"]) else (float(row["director_age"]) - 45.0) / 10.0
        )
        cast_age = (
            0.0
            if pd.isna(row["cast_top3_avg_age"])
            else (float(row["cast_top3_avg_age"]) - 40.0) / 10.0
        )
        is_rt_miss = 1.0 if pd.isna(row["runtime_minutes"]) else 0.0
        return np.array(
            [[runtime_val, drama_val, dir_val, dir_age, cast_age, is_rt_miss]], dtype=np.float32
        )

    def preprocess_text(self, texts: list[str]) -> np.ndarray:
        self.load_encoder()
        return np.array([[0.5 if "Horizon" in t else 0.1, 0.2] for t in texts], dtype=np.float32)

    def predict_matrix(self, x_mat: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x_mat, dtype=np.float32)
        weights = np.array([0.2, 0.3, 0.5, 0.1, 0.05, -0.4], dtype=np.float32)
        tab_part = x_arr[:, :6] @ weights
        text_part = x_arr[:, 6:].sum(axis=1) * 0.4 if x_arr.shape[1] > 6 else 0.0
        return np.clip(6.0 + tab_part + text_part, 1.0, 10.0).astype(np.float32)

    def predict(self, movies: pd.DataFrame) -> np.ndarray:
        x_tab = self.preprocess_tabular(movies)
        if self.experiment == "E01_TabM":
            return self.predict_matrix(x_tab)
        x_text = self.preprocess_text(movies["movie_text"].tolist())
        return self.predict_matrix(np.concatenate([x_tab, x_text], axis=1))


def test_tv3_adapter_e2e_with_real_service_and_occlusion_factors(tmp_path: Path) -> None:
    """[ADAPTER-01] IMDbRatingPredictorAdapter chains TV2 40-col row -> TV3 predict + factors."""
    conn = seed_transformer_db()
    try:
        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
        )
        transformer.fit_transform_batch(conn)

        fake_tv3 = _FakeTV3Predictor(experiment="E02_Jina_TabM")
        adapter = IMDbRatingPredictorAdapter(
            predictor=fake_tv3,
            experiment="E02_Jina_TabM",
            conformal_half_width=0.95,
            coverage=0.80,
        )
        service = RealPredictionService(
            db_conn=conn,
            models_dir=tmp_path / "models",
            predictor=adapter,
        )
        service.startup()
        assert fake_tv3.encoder_loaded is True

        resp = service.predict(PredictRequest(imdb_id="tt_val_2024"))

        assert resp.imdb_id == "tt_val_2024"
        assert resp.model_version == "E02_Jina_TabM"
        assert 1.0 <= resp.predicted_rating <= 10.0
        assert resp.confidence_interval.coverage == pytest.approx(0.80)
        assert resp.confidence_interval.lower == pytest.approx(
            max(1.0, round(resp.predicted_rating - 0.95, 3)), abs=1e-2
        )
        assert resp.confidence_interval.upper == pytest.approx(
            min(10.0, round(resp.predicted_rating + 0.95, 3)), abs=1e-2
        )
        assert 1 <= len(resp.top_factors) <= 5
        factor_names = {f.feature for f in resp.top_factors}
        assert "director_prev_avg_rating" in factor_names
        assert "movie_text" in factor_names
    finally:
        conn.close()


def test_tv3_adapter_loads_from_handover_dir_and_fails_closed_when_missing(
    tmp_path: Path,
) -> None:
    """[ADAPTER-02] Adapter dynamically loads `inference.py` + calibration & fails closed."""
    missing_adapter = IMDbRatingPredictorAdapter(
        model_dir=tmp_path / "missing_handover",
        experiment="E02_Jina_TabM",
    )
    with pytest.raises(ServiceNotReadyError, match="TV3 model artifact"):
        missing_adapter.startup()

    handover_dir = tmp_path / "IMDb_Model_Handover"
    handover_dir.mkdir()
    (handover_dir / "E01_TabM.pt").write_bytes(b"stub-pt")
    np.savez(
        handover_dir / "tabular_preprocessing.npz",
        selected_cols=np.array(["runtime_minutes", "genre_Drama"]),
        feature_cols=np.array(["runtime_minutes", "genre_Drama", "is_runtime_missing"]),
        indicator_names=np.array(["is_runtime_missing"]),
        indicator_sources=np.array(["runtime_minutes"]),
        median=np.array([100.0, 0.0, 0.0], dtype=np.float32),
        center=np.array([100.0, 0.0, 0.0], dtype=np.float32),
        scale=np.array([20.0, 1.0, 1.0], dtype=np.float32),
    )
    (handover_dir / "conformal_calibration.json").write_text(
        '{"q_hat": 0.72, "coverage": 0.85}',
        encoding="utf-8",
    )
    (handover_dir / "inference.py").write_text(
        "\n".join(
            [
                "import numpy as np",
                "class IMDbRatingPredictor:",
                "    def __init__(self, model_dir, experiment='E01_TabM', device=None):",
                "        self.model_dir = model_dir",
                "        self.experiment = experiment",
                "        self.device = device",
                "    def predict(self, movies):",
                "        return np.array([7.25], dtype=np.float32)",
            ]
        ),
        encoding="utf-8",
    )

    conn = seed_transformer_db()
    try:
        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
        )
        transformer.fit_transform_batch(conn)

        service = RealPredictionService(
            db_conn=conn,
            models_dir=tmp_path / "models",
            model_handover_dir=handover_dir,
            experiment="E01_TabM",
        )
        service.startup()
        resp = service.predict(PredictRequest(imdb_id="tt_val_2024"))

        assert resp.predicted_rating == pytest.approx(7.25)
        assert resp.confidence_interval.lower == pytest.approx(6.53)
        assert resp.confidence_interval.upper == pytest.approx(7.97)
        assert resp.confidence_interval.coverage == pytest.approx(0.85)
        assert resp.model_version == "E01_TabM"
    finally:
        conn.close()
