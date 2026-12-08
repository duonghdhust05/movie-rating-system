"""Tier 1 & 3 Tests for TV3 Modeling (EDA, Preprocessing, Embeddings, Baselines, TabM)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from movierating.modeling.baselines import ConstantMedianBaseline, GenreMeanBaseline
from movierating.modeling.eda import generate_eda_reports
from movierating.modeling.embeddings import (
    TextEmbeddingScaler,
    encode_movie_texts,
    fuse_tabular_and_text,
)
from movierating.modeling.inference import IMDbRatingPredictor, export_handover_package
from movierating.modeling.preprocessing import (
    DROP_REASONS,
    FINAL_FEATURE_COLS,
    SELECTED_FEATURE_COLS,
    TabularPreprocessor,
)
from movierating.modeling.train import run_experiments, split_by_year, train_tabm
from movierating.preparation.transformer import FeatureTransformer
from movierating.serving.service import IMDbRatingPredictorAdapter
from tests.conftest import seed_synthetic_signal_db

pytestmark = pytest.mark.unit


class _DeterministicOfflineEncoder:
    """Offline deterministic L2-normalized encoder matching Jina TextEncoderProtocol."""

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim
        self.call_count = 0

    def encode(
        self,
        texts: list[str],
        *,
        batch_size: int = 16,
        truncate_dim: int = 16,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        _ = (batch_size, convert_to_numpy, show_progress_bar)
        self.call_count += 1
        out = np.zeros((len(texts), truncate_dim), dtype=np.float32)
        for i, text in enumerate(texts):
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            raw = np.frombuffer(digest, dtype=np.uint8).astype(np.float32)
            vec = np.resize(raw, truncate_dim) - 127.5
            if normalize_embeddings:
                norm = float(np.linalg.norm(vec))
                if norm > 0:
                    vec = vec / norm
            out[i] = vec
        return out


def _build_tv2_feature_table(tmp_path: Path, n_rows: int = 48) -> pd.DataFrame:
    """Build a realistic 45-col TV2 processed table with train (<=2023), val (2024), test (2025)."""
    conn = seed_synthetic_signal_db(n_train=n_rows, seed=42)
    try:
        # Promote last 12 movies into val (2024) and test (2025) so all 3 splits exist.
        conn.execute(
            """
            UPDATE movies_raw
            SET start_year = 2024
            WHERE tconst IN (SELECT tconst FROM movies_raw ORDER BY tconst DESC LIMIT 12)
            """
        )
        conn.execute(
            """
            UPDATE movies_raw
            SET start_year = 2025
            WHERE tconst IN (SELECT tconst FROM movies_raw ORDER BY tconst DESC LIMIT 6)
            """
        )
        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
        )
        return transformer.fit_transform_batch(conn)
    finally:
        conn.close()


def test_ac02_tabular_preprocessor_38_to_35_and_npz_roundtrip(tmp_path: Path) -> None:
    """[AC-02][Tabular-Prep-Parity] 38 -> 32 selected + 3 indicators = 35; binary stays {0,1}."""
    assert len(DROP_REASONS) == 6
    assert len(SELECTED_FEATURE_COLS) == 32
    assert len(FINAL_FEATURE_COLS) == 35

    table = _build_tv2_feature_table(tmp_path, n_rows=48)
    train_df, val_df, _ = split_by_year(table)
    # Inject NaNs in val to verify missing indicators & median imputation
    val_dirty = val_df.copy()
    val_dirty.loc[val_dirty.index[0], "runtime_minutes"] = np.nan
    val_dirty.loc[val_dirty.index[0], "director_age"] = np.nan
    val_dirty.loc[val_dirty.index[0], "cast_top3_avg_age"] = np.nan

    prep = TabularPreprocessor().fit(train_df)
    x_train = prep.transform(train_df)
    x_val = prep.transform(val_dirty)

    assert x_train.shape == (len(train_df), 35)
    assert x_val.shape == (len(val_dirty), 35)
    assert np.isfinite(x_train).all() and np.isfinite(x_val).all()
    assert np.isin(x_train[:, prep.binary_mask], [0.0, 1.0]).all()
    assert np.isin(x_val[:, prep.binary_mask], [0.0, 1.0]).all()

    # Verify the 3 missing indicator columns fired on row 0 of val_dirty
    assert x_val[0, -3:].tolist() == [1.0, 1.0, 1.0]

    # Round-trip save/load matches bit-for-bit
    npz_path = tmp_path / "tabular_preprocessing.npz"
    prep.save_npz(npz_path)
    reloaded = TabularPreprocessor.load_npz(npz_path)
    np.testing.assert_allclose(x_val, reloaded.transform(val_dirty), atol=1e-12, rtol=1e-12)


def test_ac03_embeddings_sha256_cache_scaler_and_fusion(tmp_path: Path) -> None:
    """[AC-03][Embeddings-Fusion] Chunked memmap encoding caches by SHA-256 & fuses cleanly."""
    table = _build_tv2_feature_table(tmp_path, n_rows=36)
    train_df, val_df, _ = split_by_year(table)
    encoder = _DeterministicOfflineEncoder(dim=16)

    emb_1, cfg_1 = encode_movie_texts(
        table,
        out_dir=tmp_path / "emb",
        encoder=encoder,
        embed_dim=16,
        chunk_size=10,
    )
    assert encoder.call_count == 4  # ceil(36 / 10)
    assert emb_1.shape == (len(table), 16)
    assert np.isfinite(emb_1).all()
    assert np.allclose(np.linalg.norm(emb_1, axis=1), 1.0, atol=1e-5)

    # Second call hits SHA-256 cache -> zero additional encoder calls
    emb_2, cfg_2 = encode_movie_texts(
        table,
        out_dir=tmp_path / "emb",
        encoder=encoder,
        embed_dim=16,
        chunk_size=10,
    )
    assert encoder.call_count == 4
    assert cfg_2["input_hash"] == cfg_1["input_hash"]
    np.testing.assert_array_equal(emb_1, emb_2)

    # Train-only scaling invariance + fusion
    train_ix = table["split"].eq("train").to_numpy()
    scaler = TextEmbeddingScaler().fit(emb_1[train_ix])
    scaler.save_npz(tmp_path / "text_preprocessing.npz")
    reloaded_scaler = TextEmbeddingScaler.load_npz(tmp_path / "text_preprocessing.npz")
    x_text_scaled = reloaded_scaler.transform(emb_1)

    tab_prep = TabularPreprocessor().fit(train_df)
    x_tab = tab_prep.transform(table)
    x_fusion = fuse_tabular_and_text(x_tab, x_text_scaled)
    assert x_fusion.shape == (len(table), 35 + 16)
    assert np.isfinite(x_fusion).all()
    assert len(val_df) > 0


def test_ac04_baselines_and_eda_train_only(tmp_path: Path) -> None:
    """[AC-04][Baselines-EDA] Hand-computed baselines & train-only EDA export PNG/CSV reports."""
    df_small = pd.DataFrame(
        [
            {"genre_Drama": 1, "genre_Action": 0, "target_rating": 8.0},
            {"genre_Drama": 1, "genre_Action": 1, "target_rating": 6.0},
            {"genre_Drama": 0, "genre_Action": 1, "target_rating": 4.0},
        ]
    )
    med_base = ConstantMedianBaseline().fit(df_small)
    assert med_base.predict(df_small).tolist() == pytest.approx([6.0, 6.0, 6.0])

    genre_base = GenreMeanBaseline().fit(df_small)
    # Drama mean = (8+6)/2 = 7.0; Action mean = (6+4)/2 = 5.0; Global = 6.0
    test_rows = pd.DataFrame(
        [
            {"genre_Drama": 1, "genre_Action": 0},
            {"genre_Drama": 1, "genre_Action": 1},
            {"genre_Drama": 0, "genre_Action": 0},
        ]
    )
    assert genre_base.predict(test_rows).tolist() == pytest.approx([7.0, 6.0, 6.0])

    table = _build_tv2_feature_table(tmp_path, n_rows=48)
    eda_dir = tmp_path / "eda"
    charts = generate_eda_reports(table, eda_dir, train_only=True, compute_mi=True)
    chart_names = {p.name for p in charts}
    assert {
        "eda_target_distribution.png",
        "eda_genre_rating.png",
        "eda_correlation_heatmap.png",
        "eda_mutual_information.png",
        "eda_text_length.png",
    } <= chart_names
    assert all(p.is_file() and p.stat().st_size > 0 for p in charts)
    assert (eda_dir / "feature_quality.csv").is_file()
    assert (eda_dir / "text_coverage.csv").is_file()


def test_ac05_real_tabm_run_experiments_export_and_serving_adapter(tmp_path: Path) -> None:
    """[AC-05][TabM-E2E] Real TabM training -> export handover -> IMDbRatingPredictor & Adapter."""
    table = _build_tv2_feature_table(tmp_path, n_rows=48)
    parquet_path = tmp_path / "processed" / "imdb_processed.parquet"
    artifacts_dir = tmp_path / "tv3_run"
    encoder = _DeterministicOfflineEncoder(dim=16)

    small_model_cfg = {
        "d_out": 1,
        "arch_type": "tabm",
        "n_blocks": 1,
        "d_block": 32,
        "dropout": 0.0,
        "k": 4,
    }
    fast_train_cfg = {
        "seed": 42,
        "batch_size": 16,
        "max_epochs": 4,
        "patience": 3,
        "time_budget_seconds": 60,
        "learning_rate": 5e-3,
        "weight_decay": 1e-4,
        "min_delta": 1e-4,
        "loss": "Huber",
        "huber_delta": 1.0,
    }

    summary = run_experiments(
        parquet_path,
        artifacts_dir,
        encoder=encoder,
        embed_dim=16,
        model_config=small_model_cfg,
        train_config=fast_train_cfg,
        device="cpu",
        run_e02=True,
    )
    assert set(summary["experiment"]) == {
        "ConstantMedianBaseline",
        "GenreMeanBaseline",
        "E01_TabM",
        "E02_Jina_TabM",
    }
    assert (artifacts_dir / "models" / "E01_TabM.pt").is_file()
    assert (artifacts_dir / "models" / "E02_Jina_TabM.pt").is_file()

    # Export handover package and test canonical IMDbRatingPredictor + serving adapter
    handover_dir = export_handover_package(artifacts_dir, tmp_path / "IMDb_Model_Handover")
    predictor = IMDbRatingPredictor(
        handover_dir,
        experiment="E02_Jina_TabM",
        device="cpu",
        encoder=encoder,
    )
    sample_row = table.iloc[[0]].copy()
    pred_direct = predictor.predict(sample_row)
    assert pred_direct.shape == (1,)
    assert 1.0 <= float(pred_direct[0]) <= 10.0

    adapter = IMDbRatingPredictorAdapter(
        predictor=predictor,
        model_dir=handover_dir,
        experiment="E02_Jina_TabM",
    )
    adapter_res = adapter.predict_and_explain(sample_row)
    assert adapter_res.y_hat == pytest.approx(float(pred_direct[0]), abs=1e-5)
    assert adapter_res.model_version == "E02_Jina_TabM"
    assert len(adapter_res.top_factors) > 0


def test_train_tabm_rejects_non_finite_and_param_budget(tmp_path: Path) -> None:
    """[AC-05][FailClosed] train_tabm fails closed on NaN/Inf inputs and > max_params."""
    x_ok = np.ones((8, 4), dtype=np.float32)
    y_ok = np.full(8, 7.0, dtype=np.float32)
    x_bad = x_ok.copy()
    x_bad[0, 0] = np.nan

    with pytest.raises(ValueError, match="Non-finite"):
        train_tabm(x_bad, y_ok, x_ok, y_ok, experiment_name="bad", model_dir=tmp_path)

    with pytest.raises(ValueError, match="exceed budget"):
        train_tabm(
            x_ok,
            y_ok,
            x_ok,
            y_ok,
            experiment_name="too_big",
            model_dir=tmp_path,
            max_params=10,
            device="cpu",
        )
